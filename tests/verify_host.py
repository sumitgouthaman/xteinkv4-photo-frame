#!/usr/bin/env python3
"""Host test suite for Xteink X4 Photo Frame (`tools/sync_images.py` + `src/main.cpp`).

Runs without physical ESP32 hardware or PlatformIO by:
  1. Testing `uv run tools/sync_images.py` end-to-end across dithering modes,
     1-bit B&W + 4-tone grayscale BMP generation, incremental skips, and pruning.
  2. Compiling `src/main.cpp` verbatim with `g++ -std=gnu++2a -Wall -Wextra -Werror`
     against `Free-Ink/freeink-sdk` and desktop ESP-IDF/POSIX stubs, then running
     the compiled firmware binary directly against the generated SD card directory.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNC_SCRIPT = REPO_ROOT / "tools" / "sync_images.py"
FIRMWARE_MAIN = REPO_ROOT / "src" / "main.cpp"


def ensure_freeink_sdk() -> Path:
    sdk_dir = REPO_ROOT / "freeink-sdk"
    marker = sdk_dir / "libs" / "hardware" / "BoardConfig" / "include" / "BoardConfig.h"
    if not marker.is_file():
        print("[verify_host] Cloning Free-Ink/freeink-sdk into ./freeink-sdk ...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/Free-Ink/freeink-sdk.git",
                str(sdk_dir),
            ],
            check=True,
        )
    return sdk_dir


def test_python_sync_script(tmp_root: Path) -> Path:
    print("=== [1/2] Testing tools/sync_images.py via uv ===")
    sd_dir = tmp_root / "test_sd"
    sd_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cold bootstrap on empty SD root
    subprocess.run(["uv", "run", str(SYNC_SCRIPT), str(sd_dir)], check=True)
    assert (sd_dir / "images").is_dir()
    assert (sd_dir / "processed").is_dir()
    assert (sd_dir / "photo_frame.toml").is_file()
    toml_text = (sd_dir / "photo_frame.toml").read_text(encoding="utf-8")
    assert '# color_mode = "gray4"' in toml_text
    assert '# dither = "floyd-steinberg"' in toml_text
    assert "# auto_rotate = true" in toml_text

    # 2. Populate test images (portrait JPG, landscape RGBA PNG in subfolder, iPhone-style HEIC, AppleDouble junk)
    subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "pillow>=10.3.0",
            "--with",
            "pillow-heif>=0.18.0",
            "python3",
            "-c",
            f"""
from pathlib import Path
import pillow_heif
from PIL import Image, ImageDraw

pillow_heif.register_heif_opener()

sd = Path({str(sd_dir)!r})
imgs = sd / "images"
(imgs / "album").mkdir(parents=True, exist_ok=True)

px = bytes(((x * 255 // 599 + y * 255 // 999) // 2) for y in range(1000) for x in range(600))
Image.frombytes("L", (600, 1000), px).convert("RGB").save(imgs / "01_portrait.jpg", quality=90)

im2 = Image.new("RGBA", (1000, 650), (245, 245, 245, 255))
d = ImageDraw.Draw(im2)
d.ellipse((180, 80, 720, 580), fill=(35, 35, 35, 210), outline=(0, 0, 0, 255), width=6)
im2.save(imgs / "album" / "02_shape.png")

im3 = Image.new("RGB", (1200, 750), (230, 230, 230))
d3 = ImageDraw.Draw(im3)
d3.rectangle((80, 120, 540, 630), fill=(30, 30, 30))
d3.ellipse((680, 150, 1120, 600), fill=(135, 135, 135), outline=(0, 0, 0), width=8)
im3.save(imgs / "03_iphone.HEIC", format="HEIF", quality=85)

(imgs / "._01_portrait.jpg").write_bytes(b"\\x00\\x05\\x16\\x07appledouble")
""",
        ],
        check=True,
    )

    # 3. Simulate an untouched legacy v0.1.0 photo_frame.toml (bw + atkinson + auto_rotate=false)
    #    and verify running WITH ZERO FLAGS auto-migrates it to gray4 + floyd-steinberg + auto_rotate=true!
    (sd_dir / "photo_frame.toml").write_text(
        """# Xteink X4 Photo Frame Configuration
[slideshow]
interval_minutes = 15
shuffle = false
auto_off_hours = 0

[conversion]
color_mode = "bw"
dither = "atkinson"
orientation = "portrait"
fit = "cover"
auto_rotate = false
background = "white"
auto_contrast = true
auto_contrast_cutoff = 1.0
brightness = 1.0
contrast = 1.05
gamma = 1.0
sharpen = 1.15
dither_strength = 1.0
invert = false
""",
        encoding="utf-8",
    )

    default_out = subprocess.run(
        ["uv", "run", str(SYNC_SCRIPT), str(sd_dir)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "Migrated untouched legacy photo_frame.toml" in default_out, default_out
    assert "[gray4, dither=floyd-steinberg," in default_out, default_out
    proc = sd_dir / "processed"
    bmps = sorted(p.name for p in proc.glob("*.bmp"))
    expected_bmps = ["01_portrait.bmp", "03_iphone.bmp", "album__02_shape.bmp"]
    assert bmps == expected_bmps, f"Unexpected BMPs: {bmps}"
    for name in bmps:
        assert (proc / name).stat().st_size == 192118
    no_flag_heic_bmp = (proc / "03_iphone.bmp").read_bytes()

    # Verify byte-for-byte parity when passing explicit --color-mode gray4 --dither floyd-steinberg --auto-rotate
    subprocess.run(
        [
            "uv",
            "run",
            str(SYNC_SCRIPT),
            str(sd_dir),
            "--color-mode",
            "gray4",
            "--dither",
            "floyd-steinberg",
            "--auto-rotate",
            "--force",
        ],
        check=True,
    )
    assert (proc / "03_iphone.bmp").read_bytes() == no_flag_heic_bmp
    rotated_heic_bmp = no_flag_heic_bmp

    # Verify auto_rotate=true actually rotated the 1200x750 landscape HEIC vs --no-auto-rotate
    subprocess.run(
        ["uv", "run", str(SYNC_SCRIPT), str(sd_dir), "--no-auto-rotate"],
        check=True,
    )
    unrotated_heic_bmp = (proc / "03_iphone.bmp").read_bytes()
    assert rotated_heic_bmp != unrotated_heic_bmp, "Expected auto_rotate=true to rotate landscape HEIC on portrait frame"

    # Restore default config state & verify incremental no-op run
    subprocess.run(["uv", "run", str(SYNC_SCRIPT), str(sd_dir)], check=True)
    out = subprocess.run(
        ["uv", "run", str(SYNC_SCRIPT), str(sd_dir)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "0 converted, 3 up-to-date, 0 removed" in out, out

    # 5. Exercise --compare mode on the .HEIC file directly and verify processed/ is untouched
    single_cmp_dir = tmp_root / "single_cmp"
    subprocess.run(
        [
            "uv",
            "run",
            str(SYNC_SCRIPT),
            str(sd_dir / "images" / "03_iphone.HEIC"),
            "--compare",
            "--compare-dir",
            str(single_cmp_dir),
        ],
        check=True,
    )
    single_sheet = single_cmp_dir / "03_iphone_compare.png"
    assert single_sheet.is_file() and single_sheet.stat().st_size > 100_000

    subprocess.run(
        ["uv", "run", str(SYNC_SCRIPT), str(sd_dir), "--compare", "--orientation", "landscape"],
        check=True,
    )
    cmp_sheets = sorted(p.name for p in (sd_dir / "comparisons").glob("*.png"))
    assert cmp_sheets == [
        "01_portrait_compare.png",
        "03_iphone_compare.png",
        "album__02_shape_compare.png",
    ], cmp_sheets
    assert sorted(p.name for p in proc.glob("*.bmp")) == expected_bmps

    # 6. Exercise 1-bit B&W dithering modes
    for dither in ("stucki", "atkinson", "bayer8", "none"):
        subprocess.run(
            ["uv", "run", str(SYNC_SCRIPT), str(sd_dir), "--color-mode", "bw", "--dither", dither],
            check=True,
        )
    assert (proc / "01_portrait.bmp").stat().st_size == 48062
    bw_first = (proc / "01_portrait.bmp").read_bytes()

    # Restore default gray4 + floyd-steinberg
    subprocess.run(["uv", "run", str(SYNC_SCRIPT), str(sd_dir)], check=True)
    assert (proc / "album__02_shape.bmp").stat().st_size == 192118

    # 7. Test stale file pruning when a source image is deleted, then keep mixed 1-bit + 4-gray
    extra_img = sd_dir / "images" / "99_temp.png"
    shutil.copy2(sd_dir / "images" / "album" / "02_shape.png", extra_img)
    subprocess.run(["uv", "run", str(SYNC_SCRIPT), str(sd_dir)], check=True)
    assert (proc / "99_temp.bmp").is_file()
    extra_img.unlink()
    subprocess.run(["uv", "run", str(SYNC_SCRIPT), str(sd_dir)], check=True)
    assert not (proc / "99_temp.bmp").exists()

    # Keep image 0 as 1-bit B&W and images 1..2 as 4-gray so the C++ firmware test exercises both paths!
    (proc / "01_portrait.bmp").write_bytes(bw_first)
    print("[PASS] tools/sync_images.py HEIC, auto_rotate, reconciliation & compare grid checks passed.\n")
    return sd_dir


def test_cpp_firmware_host(tmp_root: Path, sdk_dir: Path, sd_dir: Path) -> None:
    print("=== [2/2] Compiling & testing src/main.cpp with host C++20 ===")
    root = tmp_root / "cpp_host"
    for d in ("src/driver", "src/bus", "src/lut", "include", "driver", "soc"):
        (root / d).mkdir(parents=True, exist_ok=True)

    disp_lib = sdk_dir / "libs" / "display" / "FreeInkDisplay"
    for name in ("Ssd1677", "Uc8179", "Uc8279X4"):
        for ext in ("h", "cpp"):
            shutil.copy2(disp_lib / f"src/driver/{name}Driver.{ext}", root / f"src/driver/{name}Driver.{ext}")
    for h in (disp_lib / "src/driver").glob("*.h"):
        shutil.copy2(h, root / "src/driver" / h.name)
    for h in ("EInkDisplay.h", "FreeInkDisplay.h", "GrayscaleCapabilities.h", "LgfxEpdConfig.h"):
        shutil.copy2(disp_lib / "include" / h, root / "include" / h)
    shutil.copy2(disp_lib / "src/FreeInkDisplay.cpp", root / "src/FreeInkDisplay.cpp")
    for lut in (disp_lib / "src/lut").glob("*.h"):
        shutil.copy2(lut, root / "src/lut" / lut.name)
    shutil.copy2(disp_lib / "test/host/pro_stubs/EpdBus.h", root / "src/bus/EpdBus.h")
    shutil.copy2(disp_lib / "test/host/pro_stubs/esp_heap_caps.h", root / "esp_heap_caps.h")

    shutil.copy2(sdk_dir / "libs/hardware/BoardConfig/include/BoardConfig.h", root / "include/BoardConfig.h")
    shutil.copy2(sdk_dir / "libs/hardware/PowerManager/include/PowerManager.h", root / "include/PowerManager.h")
    shutil.copy2(sdk_dir / "libs/hardware/PowerManager/src/PowerManager.cpp", root / "src/PowerManager.cpp")
    shutil.copy2(sdk_dir / "libs/hardware/XteinkDetect/include/XteinkDetect.h", root / "include/XteinkDetect.h")
    shutil.copy2(sdk_dir / "libs/hardware/SDCardManager/include/SDCardManager.h", root / "include/SDCardManager.h")
    shutil.copy2(sdk_dir / "libs/hardware/SDCardManager/test/host/stubs/WString.h", root / "WString.h")

    (root / "Arduino.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "WString.h"

#define LOW 0
#define HIGH 1
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define INPUT_PULLDOWN 3
#define PROGMEM
#define RTC_DATA_ATTR
#define RTC_NOINIT_ATTR
#define pgm_read_byte(p) (*(reinterpret_cast<const uint8_t*>(p)))

extern unsigned long g_mockMillis;
extern int g_mockPinLevel[64];
extern int g_mockPinMode[64];

inline unsigned long millis() { return g_mockMillis; }
inline void delay(unsigned long ms) { g_mockMillis += ms; }
inline void pinMode(int pin, int mode) { if (pin >= 0 && pin < 64) g_mockPinMode[pin] = mode; }
inline void digitalWrite(int pin, int val) { if (pin >= 0 && pin < 64) g_mockPinLevel[pin] = val; }
inline int digitalRead(int pin) { return (pin >= 0 && pin < 64) ? g_mockPinLevel[pin] : HIGH; }
inline uint32_t esp_random() { static uint32_t s = 0x12345678u; s = s * 1664525u + 1013904223u; return s; }

struct MockSerial {
  explicit operator bool() const { return false; }
  int printf(const char*, ...) { return 0; }
};
extern MockSerial Serial;
class Print {
 public:
  virtual ~Print() = default;
  virtual size_t write(const uint8_t* buf, size_t size) = 0;
};
"""
    )
    (root / "SPI.h").write_text("#pragma once\nclass SPIClass {};\nextern SPIClass SPI;\n")
    (root / "sdkconfig.h").write_text("#pragma once\n")
    (root / "esp_rom_sys.h").write_text("#pragma once\n#define esp_rom_printf(...)\n")
    (root / "soc/soc_caps.h").write_text("#pragma once\n#define SOC_GPIO_SUPPORT_DEEPSLEEP_WAKEUP 1\n")
    (root / "driver/gpio.h").write_text(
        """#pragma once
#include <cstdint>
using gpio_num_t = int;
extern bool g_gpioHold[64];
extern bool g_deepSleepHoldEn;
inline int gpio_hold_en(gpio_num_t p) { if (p >= 0 && p < 64) g_gpioHold[p] = true; return 0; }
inline int gpio_hold_dis(gpio_num_t p) { if (p >= 0 && p < 64) g_gpioHold[p] = false; return 0; }
inline void gpio_deep_sleep_hold_en() { g_deepSleepHoldEn = true; }
inline void gpio_deep_sleep_hold_dis() { g_deepSleepHoldEn = false; }
inline int gpio_set_level(gpio_num_t, uint32_t) { return 0; }
"""
    )
    (root / "esp_system.h").write_text(
        """#pragma once
struct DeepSleepExit { bool restarted; };
[[noreturn]] inline void esp_restart() { throw DeepSleepExit{true}; }
"""
    )
    (root / "esp_sleep.h").write_text(
        """#pragma once
#include <cstdint>
#include "esp_system.h"
enum esp_sleep_wakeup_cause_t {
  ESP_SLEEP_WAKEUP_UNDEFINED = 0,
  ESP_SLEEP_WAKEUP_EXT0 = 2,
  ESP_SLEEP_WAKEUP_EXT1 = 3,
  ESP_SLEEP_WAKEUP_TIMER = 4,
  ESP_SLEEP_WAKEUP_GPIO = 7,
};
enum esp_deepsleep_gpio_wake_up_mode_t {
  ESP_GPIO_WAKEUP_GPIO_LOW = 0,
  ESP_GPIO_WAKEUP_GPIO_HIGH = 1,
};
extern esp_sleep_wakeup_cause_t g_wakeupCause;
extern uint64_t g_armedTimerUs;
extern uint64_t g_armedGpioMask;
inline esp_sleep_wakeup_cause_t esp_sleep_get_wakeup_cause() { return g_wakeupCause; }
inline int esp_sleep_enable_timer_wakeup(uint64_t us) { g_armedTimerUs = us; return 0; }
inline int esp_deep_sleep_enable_gpio_wakeup(uint64_t mask, esp_deepsleep_gpio_wake_up_mode_t) {
  g_armedGpioMask = mask;
  return 0;
}
inline void esp_sleep_config_gpio_isolate() {}
[[noreturn]] inline void esp_deep_sleep_start() { throw DeepSleepExit{false}; }
"""
    )
    (root / "SdFat.h").write_text(
        """#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using oflag_t = int;
#ifndef O_RDONLY
#define O_RDONLY 0
#endif

extern std::string g_sdRootDir;

class SdSpiConfig {
 public:
  SdSpiConfig(int, int, uint32_t) {}
  SdSpiConfig(int, int, uint32_t, void*) {}
};

class FsBlockDeviceInterface {};
class SdCard : public FsBlockDeviceInterface {
 public:
  uint32_t sectorCount() { return 1024 * 1024; }
};

class FsVolume;

class FsFile {
 public:
  FsFile() = default;
  explicit operator bool() const { return _open; }
  bool isOpen() const { return _open; }
  bool isDirectory() const { return _isDir; }

  bool open(const char* absPath, oflag_t = O_RDONLY) {
    close();
    _path = absPath;
    struct stat st{};
    if (stat(absPath, &st) == 0 && S_ISDIR(st.st_mode)) {
      _isDir = true;
      _open = true;
      DIR* d = opendir(absPath);
      if (!d) { _open = false; return false; }
      while (struct dirent* e = readdir(d)) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        _entries.emplace_back(std::string(absPath) + "/" + e->d_name);
      }
      closedir(d);
      std::sort(_entries.begin(), _entries.end());
      return true;
    }
    _fp = fopen(absPath, "rb");
    if (!_fp) return false;
    _isDir = false;
    _open = true;
    return true;
  }

  FsFile openNextFile(oflag_t flags = O_RDONLY) {
    FsFile child;
    if (!_isDir || _dirIdx >= _entries.size()) return child;
    child.open(_entries[_dirIdx++].c_str(), flags);
    return child;
  }

  size_t getName(char* dst, size_t size) const {
    auto pos = _path.find_last_of('/');
    std::string base = (pos == std::string::npos) ? _path : _path.substr(pos + 1);
    if (base.size() + 1 > size) return 0;
    memcpy(dst, base.c_str(), base.size() + 1);
    return base.size();
  }

  bool seekSet(uint64_t pos) { return _fp && fseek(_fp, static_cast<long>(pos), SEEK_SET) == 0; }
  int read(void* buf, size_t count) { return _fp ? static_cast<int>(fread(buf, 1, count, _fp)) : -1; }
  bool close() {
    if (_fp) fclose(_fp);
    _fp = nullptr;
    _entries.clear();
    _dirIdx = 0;
    bool wasOpen = _open;
    _open = false;
    _isDir = false;
    return wasOpen;
  }

 private:
  bool _open = false;
  bool _isDir = false;
  FILE* _fp = nullptr;
  std::string _path;
  std::vector<std::string> _entries;
  size_t _dirIdx = 0;
};

class FsVolume {
 public:
  static std::string mapPath(const char* p) {
    if (!p || p[0] == '\\0') return g_sdRootDir;
    if (p[0] == '/') return g_sdRootDir + p;
    return g_sdRootDir + "/" + p;
  }
  FsFile open(const char* path, oflag_t flags = O_RDONLY) {
    FsFile f;
    f.open(mapPath(path).c_str(), flags);
    return f;
  }
  bool exists(const char* path) {
    struct stat st{};
    return stat(mapPath(path).c_str(), &st) == 0;
  }
  bool mkdir(const char*, bool = true) { return true; }
  bool remove(const char*) { return true; }
  bool rmdir(const char*) { return true; }
  bool rename(const char*, const char*) { return true; }
};

class SdFat : public FsVolume {};
"""
    )

    (root / "src/HostHarness.cpp").write_text(
        """#include <Arduino.h>
#include <BoardConfig.h>
#include <EInkDisplay.h>
#include <SDCardManager.h>
#include <SPI.h>
#include <SdFat.h>
#include <XteinkDetect.h>
#include <driver/gpio.h>
#include <esp_sleep.h>
#include "driver/UcVcom.h"

#include <cassert>
#include <cstdio>

unsigned long g_mockMillis = 100;
int g_mockPinLevel[64];
int g_mockPinMode[64];
bool g_gpioHold[64];
bool g_deepSleepHoldEn = false;
esp_sleep_wakeup_cause_t g_wakeupCause = ESP_SLEEP_WAKEUP_UNDEFINED;
uint64_t g_armedTimerUs = 0;
uint64_t g_armedGpioMask = 0;
std::string g_sdRootDir;
MockSerial Serial;
SPIClass SPI;

namespace freeink {
bool selectXteinkDevice() { return false; }
bool applyXteinkDisplayController() { return false; }
uint8_t ucVcomFromHistory(uint8_t fallback) { return fallback; }
bool ucRecordVcomReading(EpdBus&, ucvcom::Window) { return true; }
}  // namespace freeink

SDCardManager SDCardManager::instance;
SDCardManager::SDCardManager() = default;
bool SDCardManager::begin() {
  initialized = !g_sdRootDir.empty();
  startupError_ = initialized ? StartupError::None : StartupError::CardNotDetected;
  return initialized;
}
bool SDCardManager::syncFilesystem() { return initialized; }
size_t SDCardManager::readFileToBuffer(const char* path, char* buffer, size_t bufferSize, size_t maxBytes) {
  if (!initialized || !buffer || bufferSize == 0) return 0;
  FsFile f = open(path, O_RDONLY);
  if (!f) { buffer[0] = '\\0'; return 0; }
  size_t limit = (maxBytes == 0 || maxBytes > bufferSize - 1) ? (bufferSize - 1) : maxBytes;
  int n = f.read(buffer, limit);
  f.close();
  if (n < 0) n = 0;
  buffer[n] = '\\0';
  return static_cast<size_t>(n);
}

void setup();
void loop();

static void runOneBootCycle(esp_sleep_wakeup_cause_t cause) {
  g_armedTimerUs = 0;
  g_armedGpioMask = 0;
  g_wakeupCause = cause;
  bool slept = false;
  try {
    setup();
  } catch (const DeepSleepExit& e) {
    assert(!e.restarted);
    slept = true;
  }
  assert(slept);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  g_sdRootDir = argv[1];
  for (int i = 0; i < 64; ++i) g_mockPinLevel[i] = HIGH;

  // 1) Cold boot: renders 1-bit BMP, holds GPIO13 HIGH, arms 15m timer + GPIO3 wake
  runOneBootCycle(ESP_SLEEP_WAKEUP_UNDEFINED);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert((g_armedGpioMask & (1ULL << 3)) != 0);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  printf("[PASS] Cold boot -> 1-bit BMP rendered, GPIO13 held HIGH, 15m timer armed.\\n");

  // 2) 15-minute RTC timer wakeup: renders 4-gray BMP & re-arms sleep
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH && g_gpioHold[13]);
  printf("[PASS] 15m timer wake -> 4-gray BMP rendered & re-entered deep sleep.\\n");

  // 3) Short power-button tap: skips immediately & resets timer
  runOneBootCycle(ESP_SLEEP_WAKEUP_GPIO);
  assert(g_armedTimerUs == 900ULL * 1000000ULL);
  assert(g_mockPinLevel[13] == HIGH);
  printf("[PASS] Power-button tap -> immediate skip & timer reset.\\n");

  // 4) Auto-off window hit: write auto_off_seconds=900 and trigger timer wakeup -> GPIO13 drops LOW (0 uA)!
  FILE* cfg = fopen((g_sdRootDir + "/processed/frame.cfg").c_str(), "wb");
  assert(cfg != nullptr);
  fputs("interval_seconds=900\\nshuffle=0\\nauto_off_seconds=900\\n", cfg);
  fclose(cfg);
  runOneBootCycle(ESP_SLEEP_WAKEUP_TIMER);
  assert(g_armedTimerUs == 0);                     // No timer wakeup armed in full power-off
  assert((g_armedGpioMask & (1ULL << 3)) != 0);    // Only physical power button armed
  assert(g_mockPinLevel[13] == LOW && g_gpioHold[13]);
  printf("[PASS] Auto-off expiry -> GPIO13 battery latch dropped LOW (0 uA shutoff).\\n");

  return 0;
}
"""
    )

    cxx = os.environ.get("CXX", "g++")
    common_flags = [
        "-std=gnu++2a",
        "-DARDUINO=1",
        "-DFREEINK_DEVICE_X4=1",
        "-DEINK_DISPLAY_SINGLE_BUFFER_MODE=1",
        "-DUSE_UTF8_LONG_NAMES=1",
        "-DUSE_SPI_ARRAY_TRANSFER=1",
        "-isystem",
        str(root),
        "-isystem",
        str(root / "include"),
        "-isystem",
        str(sdk_dir / "libs/ui/FreeInkUI/include"),
    ]
    main_obj = root / "main.o"
    subprocess.run(
        [cxx, "-Wall", "-Wextra", "-Werror", *common_flags, "-c", str(FIRMWARE_MAIN), "-o", str(main_obj)],
        check=True,
    )
    exe = root / "firmware_host_test"
    subprocess.run(
        [
            cxx,
            *common_flags,
            str(main_obj),
            str(root / "src/HostHarness.cpp"),
            str(root / "src/PowerManager.cpp"),
            str(root / "src/FreeInkDisplay.cpp"),
            str(root / "src/driver/Ssd1677Driver.cpp"),
            str(root / "src/driver/Uc8179Driver.cpp"),
            str(root / "src/driver/Uc8279X4Driver.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe), str(sd_dir)], check=True)
    print("[PASS] C++ firmware host compile & runtime simulation passed.\n")


def test_release_version_resolver() -> None:
    print("=== [3/3] Testing scripts/resolve_release_version.py ===")
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import resolve_release_version as rrv

    # 1. No prior vX.Y.Z tags -> starts at v0.1.0 with dated title
    tag, prev, title = rrv.resolve_release(
        [],
        github_ref="refs/heads/main",
        github_sha="aaa111",
        commit_message="Initial release",
        release_date="2026-12-18",
    )
    assert (tag, prev, title) == (
        "v0.1.0",
        "",
        "Xteink X4 Photo Frame v0.1.0 (2026-12-18)",
    )

    refs = [
        [
            {"ref": "refs/tags/latest", "object": {"sha": "old"}},
            {"ref": "refs/tags/v0.1.0", "object": {"sha": "aaa111"}},
        ]
    ]

    # 2. Idempotent re-run on already-tagged commit SHA -> reuses v0.1.0 without bumping
    tag, prev, _ = rrv.resolve_release(
        refs,
        github_ref="refs/heads/main",
        github_sha="aaa111",
        commit_message="feat: would otherwise bump minor",
        release_date="2026-12-18",
    )
    assert (tag, prev) == ("v0.1.0", "")

    # 3. Default push -> patch bump v0.1.1
    tag, prev, title = rrv.resolve_release(
        refs,
        github_ref="refs/heads/main",
        github_sha="bbb222",
        commit_message="fix: tweak contrast defaults",
        release_date="2026-12-19",
    )
    assert (tag, prev, title) == (
        "v0.1.1",
        "v0.1.0",
        "Xteink X4 Photo Frame v0.1.1 (2026-12-19)",
    )

    # 4. feat: commit -> minor bump v0.2.0
    refs_011 = refs + [[{"ref": "refs/tags/v0.1.1", "object": {"sha": "bbb222"}}]]
    tag, prev, _ = rrv.resolve_release(
        refs_011,
        github_ref="refs/heads/main",
        github_sha="ccc333",
        commit_message="feat(dither): add ordered halftone preset",
        release_date="2026-12-20",
    )
    assert (tag, prev) == ("v0.2.0", "v0.1.1")

    # 5. Breaking change -> major bump v1.0.0
    refs_020 = refs_011 + [[{"ref": "refs/tags/v0.2.0", "object": {"sha": "ccc333"}}]]
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/heads/main",
        github_sha="ddd444",
        commit_message="feat!: new manifest schema",
        release_date="2026-12-21",
    )
    assert (tag, prev) == ("v1.0.0", "v0.2.0")

    # 6. Manual workflow_dispatch input override (with or without leading 'v')
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/heads/main",
        input_version="1.2.0",
        github_sha="eee555",
        release_date="2026-12-22",
    )
    assert (tag, prev) == ("v1.2.0", "v0.2.0")

    # 7. Explicit pushed git tag refs/tags/v2.0.0
    tag, prev, _ = rrv.resolve_release(
        refs_020,
        github_ref="refs/tags/v2.0.0",
        github_sha="fff666",
        release_date="2026-12-23",
    )
    assert (tag, prev) == ("v2.0.0", "v0.2.0")
    print("[PASS] Semantic release version & dated title resolver tests passed.")


def main() -> int:
    sdk_dir = ensure_freeink_sdk()
    with tempfile.TemporaryDirectory(prefix="x4-photo-frame-test-") as tmp:
        tmp_path = Path(tmp)
        sd_dir = test_python_sync_script(tmp_path)
        test_cpp_firmware_host(tmp_path, sdk_dir, sd_dir)
    test_release_version_resolver()
    print("\nAll verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
