// Xteink X4 Minimal E-Ink Photo Frame Firmware
//
// Cycles through pre-dithered 800x480 BMP images stored in `/processed/` on the
// microSD card every 15 minutes (configurable via `/frame.cfg`),
// spending >99.7% of its time in ESP32 deep sleep with Wi-Fi and BLE disabled.
//
// Controls:
//   * When powered OFF (0 uA): Press the side Power button to start slideshow.
//   * While running:
//       - Short tap Power button -> wake immediately & advance to next photo.
//       - Hold Power button (~1.5 s) -> cut battery latch (0 uA full power-off).

#include <Arduino.h>
#include <BatteryMonitor.h>
#include <BoardConfig.h>
#include <EInkDisplay.h>
#include <FreeInkUIDisplayTarget.h>
#include <PowerManager.h>
#include <SDCardManager.h>
#include <XteinkDetect.h>
#include <driver/gpio.h>
#include <esp_sleep.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef FIRMWARE_VERSION_RAW
#define FIRMWARE_VERSION_RAW dev
#endif
#define X4_STR_HELPER(x) #x
#define X4_STR(x) X4_STR_HELPER(x)
#ifndef FIRMWARE_VERSION
#define FIRMWARE_VERSION X4_STR(FIRMWARE_VERSION_RAW)
#endif

namespace {

constexpr const char* PROCESSED_DIR = "/processed";
constexpr const char* FRAME_CFG_PATH = "/frame.cfg";
constexpr const char* STUDIO_PREFS_PATH = "/studio_preferences.yaml";

constexpr uint32_t DEFAULT_INTERVAL_SECONDS = 15 * 60;  // 15 minutes
constexpr uint8_t DEFAULT_LOW_BATTERY_PERCENT = 20;     // <= 20% shows corner battery badge
constexpr uint16_t BATTERY_PERCENT_UNKNOWN = 0xFFFFu;
constexpr uint32_t POWER_OFF_HOLD_MS = 1400;
constexpr uint32_t VERSION_BADGE_DISPLAY_MS = 3000;
constexpr uint32_t RTC_STATE_MAGIC = 0x58345046u;  // 'X4PF'
constexpr size_t MAX_TRACKED_IMAGES = 2048;

struct RtcSlideshowState {
  uint32_t magic;
  uint32_t currentIndex;
  uint32_t accumulatedSeconds;
  uint32_t rngState;
  uint16_t lastBatteryPercent;
};

RTC_DATA_ATTR RtcSlideshowState g_rtc = {0, 0, 0, 0, BATTERY_PERCENT_UNKNOWN};

struct FrameConfig {
  uint32_t intervalSeconds = DEFAULT_INTERVAL_SECONDS;
  bool shuffle = false;
  uint32_t autoOffSeconds = 0;  // 0 = continuous 24/7
  bool disableAutoOffOnPower = true;  // true = skip auto-off while plugged into USB-C / charging
  uint8_t lowBatteryPercent = DEFAULT_LOW_BATTERY_PERCENT;  // 0 = disable low-battery badge
};

struct BatterySnapshot {
  bool valid = false;
  uint8_t percent = 0;       // 0..100
  uint16_t millivolts = 0;
  bool charging = false;
  bool externalPower = false;

  bool isPluggedOrCharging() const { return charging || externalPower; }
};

enum class BadgeMode : uint8_t {
  None,
  StartupInfo,  // Cold boot (3 s): FW version + battery icon & percentage
  LowBattery,   // Persistent when battery <= threshold: battery icon & percentage
};

// Pin arguments are legacy placeholders; FreeInkDisplay::begin() reads BoardConfig::ACTIVE.
freeink::FreeInkDisplay g_display(-1, -1, -1, -1, -1, -1);

uint32_t nextRandom() {
  uint32_t x = g_rtc.rngState;
  if (x == 0) {
    x = esp_random();
    if (x == 0) x = 0xA5A5F00Du;
  }
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  g_rtc.rngState = x;
  return x;
}

bool isPowerButtonWakeup(const esp_sleep_wakeup_cause_t cause) {
  return cause == ESP_SLEEP_WAKEUP_GPIO || cause == ESP_SLEEP_WAKEUP_EXT1 ||
         cause == ESP_SLEEP_WAKEUP_EXT0;
}

bool isPowerButtonCurrentlyPressed() {
  const int8_t pin = BoardConfig::ACTIVE.input.power;
  if (pin < 0) return false;
  const bool activeHigh = BoardConfig::ACTIVE.input.powerActiveHigh;
  pinMode(pin, activeHigh ? INPUT_PULLDOWN : INPUT_PULLUP);
  return digitalRead(pin) == (activeHigh ? HIGH : LOW);
}

// Sample battery telemetry before SD/display bring-up so ADC-based boards
// (original ESP32-C3 Xteink X4 on GPIO0) measure true rested cell voltage
// rather than sag under SD or e-ink booster load. Fuel-gauge boards (X4 Classic
// and X4 Pro with CellWise CW2017, X3 with BQ27220) report 1% SoC over I2C.
BatterySnapshot sampleBatterySnapshot() {
  BatteryMonitor monitor;
  BatteryMonitor::Status st = monitor.readStatus();

  if (!st.externalPowerKnown) {
    bool extKnown = false;
    const bool ext = monitor.isExternalPowerPresent(&extKnown);
    if (extKnown) {
      st.externalPowerKnown = true;
      st.externalPower = ext;
    }
  }

  const bool usesPlainAdc =
      (BoardConfig::ACTIVE.batteryAdc >= 0) && (BoardConfig::ACTIVE.batteryGauge.gaugeAddr == 0);
  if (usesPlainAdc && st.millivoltsKnown) {
    uint16_t a = st.millivolts;
    uint16_t b = monitor.readMillivolts();
    const uint16_t c = monitor.readMillivolts();
    if (a > b) std::swap(a, b);
    const uint16_t medianMv = (c < a) ? a : ((c > b) ? b : c);
    if (medianMv > 0) {
      st.millivolts = medianMv;
      const bool plugged = (st.chargingKnown && st.charging) ||
                           (st.externalPowerKnown && st.externalPower);
      const uint16_t history = plugged ? BATTERY_PERCENT_UNKNOWN : g_rtc.lastBatteryPercent;
      st.percentage = BatteryMonitor::percentageFromMillivolts(medianMv, history);
      st.percentageKnown = true;
    }
  }

  BatterySnapshot snap;
  snap.charging = st.chargingKnown && st.charging;
  snap.externalPower = st.externalPowerKnown && st.externalPower;
  if (st.supported && st.percentageKnown) {
    snap.valid = true;
    snap.percent = static_cast<uint8_t>(std::min<uint16_t>(100, st.percentage));
    snap.millivolts = st.millivoltsKnown ? st.millivolts : 0;
    if (!snap.isPluggedOrCharging()) {
      g_rtc.lastBatteryPercent = snap.percent;
    } else {
      g_rtc.lastBatteryPercent = BATTERY_PERCENT_UNKNOWN;
    }
  }
  return snap;
}

bool isBatteryLow(const BatterySnapshot& batt, const FrameConfig& cfg) {
  return batt.valid && !batt.isPluggedOrCharging() && cfg.lowBatteryPercent > 0 &&
         batt.percent <= cfg.lowBatteryPercent;
}

// Hold or release the board's battery MOSFET latch pins across deep sleep.
//   holdHigh = true  -> keep battery rail alive so the ESP32 RTC timer can self-wake.
//   holdHigh = false -> disconnect battery completely (~0 uA) until physical power press.
void configureBatteryLatchForSleep(const bool holdHigh) {
  const uint8_t targetLevel = holdHigh ? HIGH : LOW;
  for (const int8_t pin : {BoardConfig::ACTIVE.power.latch0, BoardConfig::ACTIVE.power.latch1}) {
    if (pin < 0 || BoardConfig::latchConflictsWithBus(pin)) continue;
    const auto g = static_cast<gpio_num_t>(pin);
    gpio_hold_dis(g);
    pinMode(pin, OUTPUT);
    digitalWrite(pin, targetLevel);
    gpio_hold_en(g);
  }
}

[[noreturn]] void enterFullPowerOff() {
  SdMan.shutdown();
  g_display.deepSleep();
  freeink::PowerManager::powerDownRailsForSleep();
  freeink::PowerManager::waitForPowerButtonRelease();

  // Clear magic so the next power-button boot starts cleanly as a fresh session.
  g_rtc.magic = 0;
  g_rtc.accumulatedSeconds = 0;
  g_rtc.lastBatteryPercent = BATTERY_PERCENT_UNKNOWN;

  configureBatteryLatchForSleep(/*holdHigh=*/false);
  // On battery, dropping latch0 cuts VBAT immediately. If USB-C is plugged in,
  // deepSleepUntilPowerButton() parks the SoC until the next button press.
  freeink::PowerManager::deepSleepUntilPowerButton();
}

[[noreturn]] void enterTimerSlideshowSleep(const uint32_t intervalSeconds) {
  SdMan.shutdown();
  g_display.deepSleep();
  freeink::PowerManager::powerDownRailsForSleep();
  freeink::PowerManager::waitForPowerButtonRelease();

  configureBatteryLatchForSleep(/*holdHigh=*/true);
  freeink::PowerManager::armPowerButtonWakeup();
  esp_sleep_enable_timer_wakeup(static_cast<uint64_t>(intervalSeconds) * 1000000ULL);
  freeink::PowerManager::deepSleep();
}

// Draws a 31x16 crisp battery glyph (28x16 body + 3x8 right terminal nub) with
// proportional charge fill and an embedded 5x8 lightning bolt when on USB/charging.
void drawBatteryGlyph(freeink::ui::DisplayTarget& ui, const int16_t x, const int16_t y,
                      const BatterySnapshot& batt) {
  const freeink::ui::Paint black = freeink::ui::Paint::solid(freeink::ui::Color::Black);
  const freeink::ui::Paint white = freeink::ui::Paint::solid(freeink::ui::Color::White);

  const freeink::ui::Rect body{x, y, 28, 16};
  ui.fill(body, white, 2);
  ui.stroke(body, black, 2, 2);
  ui.fill(freeink::ui::Rect{static_cast<int16_t>(x + 28), static_cast<int16_t>(y + 4), 3, 8},
          black);

  const freeink::ui::Rect cavity{static_cast<int16_t>(x + 3), static_cast<int16_t>(y + 3), 22, 10};
  const uint8_t pct = std::min<uint8_t>(100, batt.percent);
  int16_t fillW = static_cast<int16_t>((22 * static_cast<int32_t>(pct) + 50) / 100);
  if (pct > 0 && fillW < 3) fillW = 3;

  if (batt.isPluggedOrCharging()) {
    if (fillW < 15) fillW = 15;
    ui.fill(freeink::ui::Rect{cavity.x, cavity.y, fillW, cavity.height}, black);

    static constexpr uint8_t BOLT_5X8[] = {
        0x18,  // ...XX
        0x30,  // ..XX.
        0x60,  // .XX..
        0xF8,  // XXXXX
        0x30,  // ..XX.
        0x60,  // .XX..
        0xC0,  // XX...
        0x80,  // X....
    };
    freeink::ui::BitmapRef boltMask;
    boltMask.data = BOLT_5X8;
    boltMask.width = 5;
    boltMask.height = 8;
    boltMask.format = freeink::ui::BitmapFormat::BW1;
    ui.bitmap(freeink::ui::Rect{static_cast<int16_t>(cavity.x + (cavity.width - 5) / 2),
                                static_cast<int16_t>(cavity.y + (cavity.height - 8) / 2), 5, 8},
              boltMask, freeink::ui::BitmapMode::Center, white);
  } else if (fillW > 0) {
    ui.fill(freeink::ui::Rect{cavity.x, cavity.y, fillW, cavity.height}, black);
  }
}

void drawCornerBadgeOnBuffer(uint8_t* plane, const BadgeMode mode, const BatterySnapshot& batt,
                             const freeink::ui::Orientation orientation) {
  if (!plane || mode == BadgeMode::None) return;
  if (mode == BadgeMode::LowBattery && !batt.valid) return;

  freeink::ui::DisplayTarget ui(
      plane,
      static_cast<int16_t>(g_display.getDisplayWidth()),
      static_cast<int16_t>(g_display.getDisplayHeight()),
      static_cast<int16_t>(g_display.getDisplayWidthBytes()),
      orientation);

  freeink::ui::TextStyle leftStyle;
  leftStyle.align = freeink::ui::TextAlign::Left;
  leftStyle.color = freeink::ui::Color::Black;
  leftStyle.bold = true;
  leftStyle.maxLines = 1;

  constexpr int16_t ICON_W = 31;
  constexpr int16_t ICON_H = 16;
  constexpr int16_t ICON_TEXT_GAP = 7;
  constexpr int16_t DIVIDER_GAP = 11;
  constexpr int16_t DIVIDER_W = 2;
  constexpr int16_t DIVIDER_H = 18;
  constexpr int16_t PAD_X = 14;
  constexpr int16_t PAD_Y = 7;
  constexpr int16_t MARGIN = 16;

  const int16_t logicalW = ui.logicalWidth();
  const int16_t logicalH = ui.logicalHeight();
  const int16_t maxW = static_cast<int16_t>(logicalW - 2 * MARGIN);
  const int16_t lineH = ui.lineHeight(leftStyle.font);

  char fwLabel[48];
  snprintf(fwLabel, sizeof(fwLabel), "FW %s", FIRMWARE_VERSION);
  const freeink::ui::Size fwSize = ui.measureText(leftStyle.font, fwLabel, leftStyle);

  char pctLabel[16];
  snprintf(pctLabel, sizeof(pctLabel), "%u%%", static_cast<unsigned>(batt.percent));
  const freeink::ui::Size pctSize = ui.measureText(leftStyle.font, pctLabel, leftStyle);

  const bool includeFw = (mode == BadgeMode::StartupInfo);
  const bool includeBatt = batt.valid;

  const int16_t battClusterW =
      includeBatt ? static_cast<int16_t>(ICON_W + ICON_TEXT_GAP + pctSize.width) : 0;
  const int16_t sepTotalW =
      (includeFw && includeBatt) ? static_cast<int16_t>(2 * DIVIDER_GAP + DIVIDER_W) : 0;

  int16_t fwDrawW = 0;
  if (includeFw) {
    const int16_t availFwW = std::max<int16_t>(
        48, static_cast<int16_t>(maxW - 2 * PAD_X - sepTotalW - battClusterW));
    fwDrawW = std::min<int16_t>(fwSize.width, availFwW);
  }

  const int16_t contentW = static_cast<int16_t>(fwDrawW + sepTotalW + battClusterW);
  const int16_t boxW = std::min<int16_t>(maxW, static_cast<int16_t>(contentW + 2 * PAD_X));
  const int16_t boxH = static_cast<int16_t>(lineH + 2 * PAD_Y);
  const int16_t boxX = static_cast<int16_t>(logicalW - MARGIN - boxW);
  const int16_t boxY = static_cast<int16_t>(logicalH - MARGIN - boxH);

  const freeink::ui::Rect pill{boxX, boxY, boxW, boxH};
  ui.fill(pill, freeink::ui::Paint::solid(freeink::ui::Color::White), 8);
  ui.stroke(pill, freeink::ui::Paint::solid(freeink::ui::Color::Black), 2, 8);

  int16_t curX = static_cast<int16_t>(boxX + PAD_X);
  const int16_t textY = static_cast<int16_t>(boxY + PAD_Y);

  if (includeFw) {
    ui.text(freeink::ui::Rect{curX, textY, static_cast<int16_t>(fwDrawW + 2), lineH},
            fwLabel, leftStyle);
    curX = static_cast<int16_t>(curX + fwDrawW);
  }

  if (includeFw && includeBatt) {
    curX = static_cast<int16_t>(curX + DIVIDER_GAP);
    const int16_t divY = static_cast<int16_t>(boxY + (boxH - DIVIDER_H) / 2);
    ui.fill(freeink::ui::Rect{curX, divY, DIVIDER_W, DIVIDER_H},
            freeink::ui::Paint::solid(freeink::ui::Color::Black));
    curX = static_cast<int16_t>(curX + DIVIDER_W + DIVIDER_GAP);
  }

  if (includeBatt) {
    const int16_t iconY = static_cast<int16_t>(boxY + (boxH - ICON_H) / 2);
    drawBatteryGlyph(ui, curX, iconY, batt);
    curX = static_cast<int16_t>(curX + ICON_W + ICON_TEXT_GAP);
    ui.text(freeink::ui::Rect{curX, textY, static_cast<int16_t>(pctSize.width + 2), lineH},
            pctLabel, leftStyle);
  }
}

void drawStatusNotice(const char* title, const char* subtitle,
                      const BatterySnapshot& batt = BatterySnapshot{},
                      const freeink::ui::Orientation orientation = freeink::ui::Orientation::Portrait,
                      const char* footer = nullptr) {
  uint8_t* fb = g_display.getFrameBuffer();
  if (!fb) return;
  g_display.clearScreen(0xFF);

  freeink::ui::DisplayTarget ui(
      fb,
      static_cast<int16_t>(g_display.getDisplayWidth()),
      static_cast<int16_t>(g_display.getDisplayHeight()),
      static_cast<int16_t>(g_display.getDisplayWidthBytes()),
      orientation);

  const int16_t w = ui.logicalWidth();
  const int16_t h = ui.logicalHeight();
  const freeink::ui::Rect card{28, static_cast<int16_t>(h / 2 - 90), static_cast<int16_t>(w - 56), 180};
  ui.fill(card, freeink::ui::Paint::solid(freeink::ui::Color::White), 10);
  ui.stroke(card, freeink::ui::Paint::solid(freeink::ui::Color::Black), 2, 10);

  freeink::ui::TextStyle titleStyle;
  titleStyle.align = freeink::ui::TextAlign::Center;
  titleStyle.color = freeink::ui::Color::Black;
  titleStyle.bold = true;
  titleStyle.maxLines = 2;
  ui.text(freeink::ui::Rect{static_cast<int16_t>(card.x + 16), static_cast<int16_t>(card.y + 28),
                            static_cast<int16_t>(card.width - 32), 48},
          title, titleStyle);

  if (subtitle) {
    freeink::ui::TextStyle subStyle;
    subStyle.align = freeink::ui::TextAlign::Center;
    subStyle.color = freeink::ui::Color::Black;
    subStyle.maxLines = 3;
    ui.text(freeink::ui::Rect{static_cast<int16_t>(card.x + 16), static_cast<int16_t>(card.y + 82),
                              static_cast<int16_t>(card.width - 32), 72},
            subtitle, subStyle);
  }

  char verFooter[64];
  const char* footText = footer;
  if (!footText) {
    if (batt.valid) {
      snprintf(verFooter, sizeof(verFooter), "FW %s  |  Battery %u%%",
               FIRMWARE_VERSION, static_cast<unsigned>(batt.percent));
    } else {
      snprintf(verFooter, sizeof(verFooter), "FW %s", FIRMWARE_VERSION);
    }
    footText = verFooter;
  }
  freeink::ui::TextStyle footStyle;
  footStyle.align = freeink::ui::TextAlign::Center;
  footStyle.color = freeink::ui::Color::DarkGray;
  footStyle.maxLines = 1;
  ui.text(freeink::ui::Rect{16, static_cast<int16_t>(h - 44), static_cast<int16_t>(w - 32), 28},
          footText, footStyle);

  g_display.displayBuffer(freeink::FreeInkDisplay::HALF_REFRESH, /*turnOffScreen=*/true);
}

bool matchKeywordIgnoreCase(const char* val, const char* keyword) {
  while (*keyword != '\0') {
    if (std::tolower(static_cast<unsigned char>(*val)) !=
        std::tolower(static_cast<unsigned char>(*keyword))) {
      return false;
    }
    ++val;
    ++keyword;
  }
  while (*val == ' ' || *val == '\t') ++val;
  return *val == '\0';
}

bool parseConfigBool(const char* val, const bool fallback) {
  if (!val) return fallback;
  while (*val == ' ' || *val == '\t') ++val;
  if (*val == '\0') return fallback;
  if (matchKeywordIgnoreCase(val, "true") || matchKeywordIgnoreCase(val, "yes") ||
      matchKeywordIgnoreCase(val, "on")) {
    return true;
  }
  if (matchKeywordIgnoreCase(val, "false") || matchKeywordIgnoreCase(val, "no") ||
      matchKeywordIgnoreCase(val, "off")) {
    return false;
  }
  char* end = nullptr;
  const long parsed = strtol(val, &end, 10);
  if (end != val) {
    return parsed != 0;
  }
  return fallback;
}

FrameConfig loadFrameConfig() {
  FrameConfig cfg;
  char buf[384];
  const size_t n = SdMan.readFileToBuffer(FRAME_CFG_PATH, buf, sizeof(buf));
  if (n == 0) return cfg;

  char* line = buf;
  while (line && *line) {
    char* next = strchr(line, '\n');
    if (next) *next++ = '\0';
    char* cr = strchr(line, '\r');
    if (cr) *cr = '\0';
    char* eq = strchr(line, '=');
    if (eq) {
      *eq = '\0';
      const char* key = line;
      const char* val = eq + 1;
      if (strcmp(key, "interval_seconds") == 0) {
        const long parsed = strtol(val, nullptr, 10);
        if (parsed >= 10 && parsed <= 86400 * 7) {
          cfg.intervalSeconds = static_cast<uint32_t>(parsed);
        }
      } else if (strcmp(key, "shuffle") == 0) {
        cfg.shuffle = parseConfigBool(val, false);
      } else if (strcmp(key, "auto_off_seconds") == 0) {
        const long parsed = strtol(val, nullptr, 10);
        if (parsed >= 0) {
          cfg.autoOffSeconds = static_cast<uint32_t>(parsed);
        }
      } else if (strcmp(key, "disable_auto_off_on_power") == 0) {
        cfg.disableAutoOffOnPower = parseConfigBool(val, true);
      } else if (strcmp(key, "low_battery_percent") == 0) {
        const long parsed = strtol(val, nullptr, 10);
        if (parsed >= 0 && parsed <= 100) {
          cfg.lowBatteryPercent = static_cast<uint8_t>(parsed);
        }
      }
    }
    line = next;
  }
  return cfg;
}

// Match Studio's `mount_orientation` from `/studio_preferences.yaml` so corner
// badges and status notices always render upright in the viewer's orientation.
freeink::ui::Orientation loadUiOrientation() {
  char buf[384];
  const size_t n = SdMan.readFileToBuffer(STUDIO_PREFS_PATH, buf, sizeof(buf));
  if (n == 0) return freeink::ui::Orientation::Portrait;

  const char* pos = strstr(buf, "mount_orientation:");
  if (!pos) return freeink::ui::Orientation::Portrait;
  pos += strlen("mount_orientation:");
  while (*pos == ' ' || *pos == '\t' || *pos == '"' || *pos == '\'') ++pos;

  if (strncmp(pos, "portrait-inverted", 17) == 0) {
    return freeink::ui::Orientation::PortraitInverted;
  }
  if (strncmp(pos, "landscape-inverted", 18) == 0) {
    return freeink::ui::Orientation::LandscapeClockwise;
  }
  if (strncmp(pos, "landscape", 9) == 0) {
    return freeink::ui::Orientation::LandscapeCounterClockwise;
  }
  return freeink::ui::Orientation::Portrait;
}

bool hasBmpExtension(const char* name) {
  const size_t len = strlen(name);
  if (len < 5) return false;
  return (tolower(static_cast<unsigned char>(name[len - 4])) == '.') &&
         (tolower(static_cast<unsigned char>(name[len - 3])) == 'b') &&
         (tolower(static_cast<unsigned char>(name[len - 2])) == 'm') &&
         (tolower(static_cast<unsigned char>(name[len - 1])) == 'p');
}

std::vector<std::string> listProcessedImages() {
  std::vector<std::string> files;
  FsFile dir = SdMan.open(PROCESSED_DIR, O_RDONLY);
  if (!dir || !dir.isDirectory()) {
    if (dir) dir.close();
    return files;
  }

  char name[128];
  while (files.size() < MAX_TRACKED_IMAGES) {
    FsFile entry = dir.openNextFile();
    if (!entry) break;
    const bool isDir = entry.isDirectory();
    name[0] = '\0';
    const size_t nameLen = entry.getName(name, sizeof(name));
    entry.close();

    if (isDir || nameLen == 0 || name[0] == '\0' || name[0] == '.') continue;
    if (name[0] == '_' && name[1] == '.') continue;
    if (hasBmpExtension(name)) {
      files.emplace_back(name);
    }
  }
  dir.close();

  std::sort(files.begin(), files.end());
  return files;
}

uint16_t readLe16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t readLe32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

int32_t readLe32Signed(const uint8_t* p) { return static_cast<int32_t>(readLe32(p)); }

uint8_t paletteLuminance(const uint8_t* bgra) {
  // Rec.601 integer approximation: (77*R + 150*G + 29*B) >> 8
  return static_cast<uint8_t>((77u * bgra[2] + 150u * bgra[1] + 29u * bgra[0]) >> 8);
}

bool render1BitBmp(FsFile& file, const uint32_t dataOffset, const bool topDown,
                   const bool invertBits, const BadgeMode badgeMode,
                   const BatterySnapshot& batt, const freeink::ui::Orientation orientation) {
  uint8_t* fb = g_display.getFrameBuffer();
  if (!fb) return false;

  const uint16_t widthBytes = g_display.getDisplayWidthBytes();  // 100 bytes
  const uint16_t height = g_display.getDisplayHeight();          // 480 rows
  // BMP row stride is padded to 4-byte boundary (100 is already divisible by 4).
  const uint32_t rowStride = (widthBytes + 3u) & ~3u;

  if (!file.seekSet(dataOffset)) return false;

  constexpr uint16_t CHUNK_ROWS = 16;
  uint8_t chunk[CHUNK_ROWS * 104];  // supports up to 832px wide panels
  if (rowStride > 104) return false;

  const uint8_t xorMask = invertBits ? 0xFF : 0x00;
  uint16_t row = 0;
  while (row < height) {
    const uint16_t batch = std::min<uint16_t>(CHUNK_ROWS, height - row);
    const size_t bytesToRead = static_cast<size_t>(batch) * rowStride;
    if (file.read(chunk, bytesToRead) != static_cast<int>(bytesToRead)) return false;

    for (uint16_t i = 0; i < batch; ++i) {
      const uint16_t fileRow = row + i;
      const uint16_t panelY = topDown ? fileRow : static_cast<uint16_t>(height - 1 - fileRow);
      uint8_t* dst = fb + static_cast<uint32_t>(panelY) * widthBytes;
      const uint8_t* src = chunk + static_cast<size_t>(i) * rowStride;
      if (xorMask == 0) {
        memcpy(dst, src, widthBytes);
      } else {
        for (uint16_t b = 0; b < widthBytes; ++b) {
          dst[b] = static_cast<uint8_t>(src[b] ^ xorMask);
        }
      }
    }
    row = static_cast<uint16_t>(row + batch);
  }

  if (badgeMode != BadgeMode::None) {
    drawCornerBadgeOnBuffer(fb, badgeMode, batt, orientation);
  }

  g_display.displayBuffer(freeink::FreeInkDisplay::HALF_REFRESH, /*turnOffScreen=*/true);
  return true;
}

bool render4GrayBmp(FsFile& file, const uint32_t dataOffset, const bool topDown,
                    const uint8_t toneMap[16], const BadgeMode badgeMode,
                    const BatterySnapshot& batt, const freeink::ui::Orientation orientation) {
  uint8_t* msbPlane = g_display.getFrameBuffer();
  if (!msbPlane) return false;

  const uint16_t width = g_display.getDisplayWidth();            // 800
  const uint16_t height = g_display.getDisplayHeight();          // 480
  const uint16_t widthBytes = g_display.getDisplayWidthBytes();  // 100
  const uint32_t planeSize = g_display.getBufferSize();          // 48,000
  const uint32_t bmpRowStride = (((width + 1u) / 2u) + 3u) & ~3u;  // 400 bytes

  if (bmpRowStride > 512) return false;

  auto* lsbPlane = static_cast<uint8_t*>(malloc(planeSize));
  if (!lsbPlane) return false;

  if (!file.seekSet(dataOffset)) {
    free(lsbPlane);
    return false;
  }

  uint8_t bmpRow[512];
  for (uint16_t fileRow = 0; fileRow < height; ++fileRow) {
    if (file.read(bmpRow, bmpRowStride) != static_cast<int>(bmpRowStride)) {
      free(lsbPlane);
      return false;
    }
    const uint16_t panelY = topDown ? fileRow : static_cast<uint16_t>(height - 1 - fileRow);
    uint8_t* lsbDst = lsbPlane + static_cast<uint32_t>(panelY) * widthBytes;
    uint8_t* msbDst = msbPlane + static_cast<uint32_t>(panelY) * widthBytes;

    // 4 BMP bytes (8 pixels) -> 1 LSB byte + 1 MSB byte.
    // FreeInk Absolute encoding: black=(0,0), dark=(1,0), light=(0,1), white=(1,1)
    // i.e., for tone in 0..3: lsbBit = tone & 1, msbBit = (tone >> 1) & 1.
    for (uint16_t byteCol = 0; byteCol < widthBytes; ++byteCol) {
      const uint8_t* src4 = bmpRow + (static_cast<uint32_t>(byteCol) << 2);
      uint8_t lsbByte = 0;
      uint8_t msbByte = 0;
      for (uint8_t pair = 0; pair < 4; ++pair) {
        const uint8_t packed = src4[pair];
        const uint8_t t0 = toneMap[(packed >> 4) & 0x0F];
        const uint8_t t1 = toneMap[packed & 0x0F];
        lsbByte = static_cast<uint8_t>((lsbByte << 2) | ((t0 & 1u) << 1) | (t1 & 1u));
        msbByte =
            static_cast<uint8_t>((msbByte << 2) | (((t0 >> 1) & 1u) << 1) | ((t1 >> 1) & 1u));
      }
      lsbDst[byteCol] = lsbByte;
      msbDst[byteCol] = msbByte;
    }
  }

  if (badgeMode != BadgeMode::None) {
    // Draw identically on both planes so white=(1,1) and black=(0,0) in Absolute 4-gray mode.
    drawCornerBadgeOnBuffer(msbPlane, badgeMode, batt, orientation);
    drawCornerBadgeOnBuffer(lsbPlane, badgeMode, batt, orientation);
  }

  // `msbPlane` lives in `g_display.getFrameBuffer()`, doubling as the 1-bit B/W
  // conditioning frame on UltraChip panels or fallback panels.
  if (g_display.displayGrayscaleBase(freeink::GrayscaleMode::Absolute,
                                     freeink::FreeInkDisplay::HALF_REFRESH,
                                     /*turnOffScreen=*/false)) {
    g_display.copyGrayscaleLsbBuffers(lsbPlane);
    g_display.copyGrayscaleMsbBuffers(msbPlane);
    free(lsbPlane);
    g_display.displayGrayBuffer(/*turnOffScreen=*/true);
  } else {
    free(lsbPlane);
    g_display.displayBuffer(freeink::FreeInkDisplay::HALF_REFRESH, /*turnOffScreen=*/true);
  }
  return true;
}

bool renderBmpFromSd(const std::string& fullPath, const BadgeMode badgeMode = BadgeMode::None,
                     const BatterySnapshot& batt = BatterySnapshot{},
                     const freeink::ui::Orientation orientation = freeink::ui::Orientation::Portrait) {
  FsFile file = SdMan.open(fullPath.c_str(), O_RDONLY);
  if (!file) return false;

  uint8_t header[54];
  if (file.read(header, sizeof(header)) != static_cast<int>(sizeof(header))) {
    file.close();
    return false;
  }

  if (header[0] != 'B' || header[1] != 'M') {
    file.close();
    return false;
  }

  const uint32_t dataOffset = readLe32(header + 10);
  const uint32_t dibSize = readLe32(header + 14);
  const int32_t bmpWidth = readLe32Signed(header + 18);
  const int32_t bmpHeightSigned = readLe32Signed(header + 22);
  const uint16_t planes = readLe16(header + 26);
  const uint16_t bpp = readLe16(header + 28);
  const uint32_t compression = readLe32(header + 30);

  const bool topDown = bmpHeightSigned < 0;
  const int32_t bmpHeight = topDown ? -bmpHeightSigned : bmpHeightSigned;

  if (planes != 1 || compression != 0 ||
      bmpWidth != static_cast<int32_t>(g_display.getDisplayWidth()) ||
      bmpHeight != static_cast<int32_t>(g_display.getDisplayHeight())) {
    file.close();
    return false;
  }

  const uint32_t paletteOffset = 14u + dibSize;
  bool ok = false;

  if (bpp == 1) {
    bool invertBits = false;
    uint8_t pal[8] = {0};
    if (file.seekSet(paletteOffset) && file.read(pal, sizeof(pal)) == static_cast<int>(sizeof(pal))) {
      // FreeInk framebuffer uses 0 = black, 1 = white. Invert if BMP entry 0 is brighter.
      invertBits = paletteLuminance(pal) > paletteLuminance(pal + 4);
    }
    ok = render1BitBmp(file, dataOffset, topDown, invertBits, badgeMode, batt, orientation);
  } else if (bpp == 4) {
    uint8_t toneMap[16];
    for (uint8_t i = 0; i < 16; ++i) toneMap[i] = static_cast<uint8_t>(i < 4 ? i : 3);

    uint8_t pal[64] = {0};
    const uint32_t clrUsed = readLe32(header + 46);
    const uint32_t entries = (clrUsed > 0 && clrUsed <= 16) ? clrUsed : 16;
    if (file.seekSet(paletteOffset) &&
        file.read(pal, entries * 4u) == static_cast<int>(entries * 4u)) {
      for (uint32_t i = 0; i < entries; ++i) {
        const uint8_t lum = paletteLuminance(pal + i * 4u);
        toneMap[i] = static_cast<uint8_t>((static_cast<uint16_t>(lum) * 3u + 127u) / 255u);
      }
    }
    ok = render4GrayBmp(file, dataOffset, topDown, toneMap, badgeMode, batt, orientation);
  }

  file.close();
  return ok;
}

}  // namespace

void setup() {
  BoardConfig::holdPowerRails();

  const esp_sleep_wakeup_cause_t wakeupCause = esp_sleep_get_wakeup_cause();
  const bool warmSlideshowWake = (g_rtc.magic == RTC_STATE_MAGIC);
  const bool coldBoot = !warmSlideshowWake;

  // Detect X3 vs X4 on dual builds (no-op on single-device X4 build) and panel silicon batch.
  if (freeink::selectXteinkDevice()) {
    g_display.setDisplayX3();
  }
  freeink::applyXteinkDisplayController();

  if (!warmSlideshowWake) {
    g_rtc.magic = RTC_STATE_MAGIC;
    g_rtc.currentIndex = 0;
    g_rtc.accumulatedSeconds = 0;
    g_rtc.rngState = esp_random();
    g_rtc.lastBatteryPercent = BATTERY_PERCENT_UNKNOWN;
  }

  // Sample battery immediately while cell is rested (before SD/display load).
  const BatterySnapshot battery = sampleBatterySnapshot();

  // If the frame was already running in deep sleep and the user pressed Power:
  //   - Hold >= 1.4 s -> cut battery latch (0 uA power-off).
  //   - Short tap     -> immediately advance to next image.
  if (warmSlideshowWake && isPowerButtonWakeup(wakeupCause)) {
    const uint32_t pressStart = millis();
    while (isPowerButtonCurrentlyPressed()) {
      if (millis() - pressStart >= POWER_OFF_HOLD_MS) {
        const bool sdForPrefs = SdMan.begin();
        const freeink::ui::Orientation offOrientation =
            sdForPrefs ? loadUiOrientation() : freeink::ui::Orientation::Portrait;
        g_display.begin();
        // We don't have the previous image in DRAM after deep sleep, so draw a
        // clean minimalist sleeping card before cutting power to 0 uA.
        drawStatusNotice("Photo Frame Off", "Press power button to resume slideshow.",
                         battery, offOrientation);
        enterFullPowerOff();
      }
      delay(25);
    }
    // User tapped Power manually: reset the auto-off uptime counter.
    g_rtc.accumulatedSeconds = 0;
  }

  const bool sdReady = SdMan.begin();
  g_display.begin();

  if (!sdReady) {
    drawStatusNotice("SD Card Not Found", "Insert FAT32/exFAT microSD card and press Power.",
                     battery);
    enterFullPowerOff();
  }

  const FrameConfig cfg = loadFrameConfig();
  const freeink::ui::Orientation uiOrientation = loadUiOrientation();
  const bool lowBattery = isBatteryLow(battery, cfg);

  const bool suppressAutoOff = cfg.disableAutoOffOnPower && battery.isPluggedOrCharging();
  if (suppressAutoOff) {
    g_rtc.accumulatedSeconds = 0;
  } else if (warmSlideshowWake && wakeupCause == ESP_SLEEP_WAKEUP_TIMER) {
    g_rtc.accumulatedSeconds += cfg.intervalSeconds;
    if (cfg.autoOffSeconds > 0 && g_rtc.accumulatedSeconds >= cfg.autoOffSeconds) {
      // Leave the last displayed photo untouched on the e-ink glass and cut battery power!
      enterFullPowerOff();
    }
  }

  const std::vector<std::string> images = listProcessedImages();
  if (images.empty()) {
    drawStatusNotice("No Processed Photos",
                     "Add photos via: uv run studio/app.py <sd_path>",
                     battery, uiOrientation);
    enterFullPowerOff();
  }

  const uint32_t count = static_cast<uint32_t>(images.size());
  uint32_t chosenIndex = 0;
  if (cfg.shuffle && count > 1) {
    chosenIndex = nextRandom() % count;
    if (warmSlideshowWake && chosenIndex == (g_rtc.currentIndex % count)) {
      chosenIndex = (chosenIndex + 1) % count;
    }
    g_rtc.currentIndex = chosenIndex;
  } else {
    chosenIndex = warmSlideshowWake ? ((g_rtc.currentIndex + 1) % count) : 0;
    g_rtc.currentIndex = chosenIndex;
  }

  const BadgeMode initialBadge =
      coldBoot ? BadgeMode::StartupInfo : (lowBattery ? BadgeMode::LowBattery : BadgeMode::None);

  // Try the selected BMP (and scan forward if a corrupt/non-matching BMP is encountered).
  bool rendered = false;
  std::string renderedPath;
  for (uint32_t attempt = 0; attempt < count; ++attempt) {
    const uint32_t idx = (chosenIndex + attempt) % count;
    std::string path = std::string(PROCESSED_DIR) + "/" + images[idx];
    if (renderBmpFromSd(path, initialBadge, battery, uiOrientation)) {
      g_rtc.currentIndex = idx;
      renderedPath = path;
      rendered = true;
      break;
    }
  }

  if (!rendered) {
    drawStatusNotice("Invalid Image Format",
                     "Re-sync /processed via: uv run studio/app.py <sd_path>",
                     battery, uiOrientation);
    enterFullPowerOff();
  }

  if (coldBoot) {
    delay(VERSION_BADGE_DISPLAY_MS);
    const BadgeMode postBootBadge = lowBattery ? BadgeMode::LowBattery : BadgeMode::None;
    renderBmpFromSd(renderedPath, postBootBadge, battery, uiOrientation);
  }

  enterTimerSlideshowSleep(cfg.intervalSeconds);
}

void loop() {
  // Never reached; setup() always enters deep sleep.
}
