/* Xteink X4 Photo Frame Studio — Frontend Application (Vanilla JS) */

(() => {
  "use strict";

  const DITHER_MODES = [
    { id: "floyd-steinberg", label: "Floyd-Steinberg" },
    { id: "stucki", label: "Stucki" },
    { id: "jarvis", label: "Jarvis" },
    { id: "sierra", label: "Sierra" },
    { id: "sierra-lite", label: "Sierra Lite" },
    { id: "atkinson", label: "Atkinson" },
    { id: "bayer8", label: "Bayer 8×8" },
    { id: "bayer4", label: "Bayer 4×4" },
    { id: "none", label: "None" },
  ];

  const COLOR_MODES = ["gray4", "bw"];

  const appState = {
    data: null,
    selectedId: null,
    syncCount: 0,
    is1to1: false,
    gridOpen: false,
    gridZoomMode: "fit",
    gridPanX: 0.5,
    gridPanY: 0.5,
    gridRenderToken: 0,
    sourceCache: new Map(), // key: `${id}:${rotation}` -> HTMLImageElement
    pendingPatch: {},
    pendingPatchImageId: null,
    patchTimer: null,
    patchInFlight: false,
    queuedPatchById: new Map(), // imageId -> coalesced patch object
    activeDrag: null,
    gridDrag: null,
    dropDepth: 0,
  };

  // DOM helper
  const $ = (id) => document.getElementById(id);

  function setSyncStatus(mode, text) {
    const pill = $("sync-status-pill");
    const label = $("sync-status-text");
    pill.dataset.state = mode;
    label.textContent = text;
  }

  function beginSync(labelText = "Syncing to /processed…") {
    appState.syncCount += 1;
    setSyncStatus("syncing", labelText);
  }

  function endSync(errorMsg = null) {
    appState.syncCount = Math.max(0, appState.syncCount - 1);
    if (errorMsg) {
      setSyncStatus("error", "Sync error");
      showToast(errorMsg, true);
      return;
    }
    if (appState.syncCount === 0 && appState.data) {
      const n = appState.data.images.length;
      setSyncStatus("synced", `Synced · ${n} ${n === 1 ? "photo" : "photos"}`);
    }
  }

  function showToast(message, isError = false) {
    const stack = $("toast-stack");
    const el = document.createElement("div");
    el.className = isError ? "toast error" : "toast";
    el.textContent = message;
    stack.appendChild(el);
    window.setTimeout(() => {
      el.style.transition = "opacity 200ms ease";
      el.style.opacity = "0";
      window.setTimeout(() => el.remove(), 220);
    }, isError ? 4200 : 2400);
  }

  function getSelectedImage() {
    if (!appState.data || !appState.selectedId) return null;
    return appState.data.images.find((img) => img.id === appState.selectedId) || null;
  }

  function isLandscapeMount() {
    const m = appState.data?.preferences?.mount_orientation || "portrait";
    return m === "landscape" || m === "landscape-inverted";
  }

  function logicalSize() {
    return isLandscapeMount() ? { w: 800, h: 480 } : { w: 480, h: 800 };
  }

  function buildPreviewUrl(imageId, sig, overrides = null) {
    const params = new URLSearchParams();
    params.set("v", sig || String(Date.now()));
    if (overrides) {
      Object.entries(overrides).forEach(([k, v]) => {
        if (v !== undefined && v !== null) {
          params.set(k, String(v));
        }
      });
    }
    return `/api/images/${encodeURIComponent(imageId)}/preview?${params.toString()}`;
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    let payload = null;
    try {
      payload = await resp.json();
    } catch {
      payload = null;
    }
    if (!resp.ok) {
      const detail = payload?.detail || `Request failed (${resp.status})`;
      throw new Error(detail);
    }
    return payload;
  }

  function ensureSourceImage(imageId, rotation) {
    const key = `${imageId}:${rotation}`;
    if (appState.sourceCache.has(key)) {
      return Promise.resolve(appState.sourceCache.get(key));
    }
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        appState.sourceCache.set(key, img);
        // Keep cache bounded
        if (appState.sourceCache.size > 20) {
          const firstKey = appState.sourceCache.keys().next().value;
          appState.sourceCache.delete(firstKey);
        }
        resolve(img);
      };
      img.onerror = reject;
      img.src = `/api/images/${encodeURIComponent(imageId)}/source?rotation=${rotation}`;
    });
  }

  // Rendering
  function renderTopBar() {
    const data = appState.data;
    if (!data) return;
    $("sd-path-badge").textContent = data.sd_root;
    $("sd-path-badge").title = data.sd_root;

    const mount = data.preferences.mount_orientation;
    document.querySelectorAll(".mount-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mount === mount);
    });

    if (appState.syncCount === 0) {
      const n = data.images.length;
      setSyncStatus("synced", `Synced · ${n} ${n === 1 ? "photo" : "photos"}`);
    }

    $("heif-warning-banner").classList.toggle("hidden", Boolean(data.heif_available));
    $("playback-order-hint").textContent = data.slideshow.shuffle
      ? "Shuffled on device"
      : "Alphabetical order";
  }

  function renderGallery() {
    const data = appState.data;
    if (!data) return;
    const grid = $("gallery-grid");
    const empty = $("gallery-empty");
    const count = data.images.length;

    $("gallery-count").textContent = `${count} ${count === 1 ? "Photo" : "Photos"}`;
    grid.classList.toggle("mount-landscape", isLandscapeMount());

    if (count === 0) {
      grid.innerHTML = "";
      grid.classList.add("hidden");
      empty.classList.remove("hidden");
      return;
    }

    empty.classList.add("hidden");
    grid.classList.remove("hidden");

    const existingCards = new Map();
    grid.querySelectorAll(".photo-card").forEach((el) => existingCards.set(el.dataset.id, el));

    const keepIds = new Set();
    data.images.forEach((img, idx) => {
      keepIds.add(img.id);
      let card = existingCards.get(img.id);
      if (!card) {
        card = document.createElement("div");
        card.className = "photo-card";
        card.dataset.id = img.id;
        card.setAttribute("role", "listitem");
        card.innerHTML = `
          <div class="photo-thumb-wrap">
            <img alt="" loading="lazy" draggable="false" />
            <div class="card-hover-actions">
              <button type="button" class="card-icon-btn btn-card-rotate" title="Rotate 90° clockwise" aria-label="Rotate 90° clockwise">
                <svg viewBox="0 0 20 20" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M15.5 8.5A6 6 0 1 0 14.5 14" />
                  <polyline points="16 4.5 15.5 8.8 11.2 8.3" />
                </svg>
              </button>
              <button type="button" class="card-icon-btn danger btn-card-delete" title="Delete photo" aria-label="Delete photo">
                <svg viewBox="0 0 20 20" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="4 6 16 6" />
                  <path d="M6.5 6V4.5a1 1 0 0 1 1-1h5a1 1 0 0 1 1 1V6" />
                  <path d="M15 6l-.8 10a1.5 1.5 0 0 1-1.5 1.4H7.3A1.5 1.5 0 0 1 5.8 16L5 6" />
                </svg>
              </button>
            </div>
          </div>
          <div class="photo-card-body">
            <div class="photo-card-name"></div>
            <div class="photo-card-badges"></div>
          </div>
        `;
        card.addEventListener("click", (ev) => {
          if (ev.target.closest(".card-icon-btn")) return;
          selectImage(img.id);
        });
        card.querySelector(".btn-card-rotate").addEventListener("click", (ev) => {
          ev.stopPropagation();
          rotateImageBy(img.id, 90);
        });
        card.querySelector(".btn-card-delete").addEventListener("click", (ev) => {
          ev.stopPropagation();
          deleteImage(img.id);
        });
      }

      card.classList.toggle("selected", img.id === appState.selectedId);
      const s = img.settings;
      const renderKey = `${img.render_signature}|${img.filename}|${img.rel_path}|${s.color_mode}|${s.dither}|${s.rotation}`;
      if (card.dataset.renderKey !== renderKey) {
        const thumb = card.querySelector("img");
        const targetSrc = buildPreviewUrl(img.id, img.render_signature);
        if (thumb.dataset.sig !== img.render_signature) {
          thumb.src = targetSrc;
          thumb.alt = img.filename;
          thumb.dataset.sig = img.render_signature;
        }

        const nameEl = card.querySelector(".photo-card-name");
        nameEl.textContent = img.filename;
        nameEl.title = img.rel_path;

        const modeClass = s.color_mode === "bw" ? "badge-bw" : "badge-gray4";
        const rotBadge = s.rotation ? `<span class="badge badge-rot">${s.rotation}°</span>` : "";
        card.querySelector(".photo-card-badges").innerHTML =
          `<span class="badge ${modeClass}">${s.color_mode}</span>` +
          `<span class="badge">${s.dither}</span>` +
          rotBadge;

        card.dataset.renderKey = renderKey;
      }

      const atIndex = grid.children[idx];
      if (atIndex !== card) {
        grid.insertBefore(card, atIndex || null);
      }
    });

    existingCards.forEach((el, id) => {
      if (!keepIds.has(id)) el.remove();
    });
  }

  function computeFraming(srcW, srcH, targetW, targetH, zoomRaw, panXRaw, panYRaw) {
    const containScale = Math.min(targetW / srcW, targetH / srcH);
    const coverScale = Math.max(targetW / srcW, targetH / srcH);
    const zoom = Math.max(-1.0, Math.min(3.0, Number(zoomRaw) || 0.0));
    const effScale =
      zoom >= 0.0
        ? coverScale * (1.0 + zoom)
        : containScale + (1.0 + zoom) * (coverScale - containScale);

    const panX = Math.max(0.0, Math.min(1.0, panXRaw ?? 0.5));
    const panY = Math.max(0.0, Math.min(1.0, panYRaw ?? 0.5));

    let dstX, dstW, cropW, slackX, srcLeft;
    const scaledW = srcW * effScale;
    if (scaledW >= targetW - 1e-6) {
      dstX = 0;
      dstW = targetW;
      cropW = Math.min(srcW, targetW / effScale);
      slackX = Math.max(0.0, srcW - cropW);
      srcLeft = panX * slackX;
    } else {
      dstW = Math.max(1, Math.min(targetW, Math.round(scaledW)));
      dstX = Math.floor((targetW - dstW) / 2);
      cropW = srcW;
      slackX = 0.0;
      srcLeft = 0.0;
    }

    let dstY, dstH, cropH, slackY, srcTop;
    const scaledH = srcH * effScale;
    if (scaledH >= targetH - 1e-6) {
      dstY = 0;
      dstH = targetH;
      cropH = Math.min(srcH, targetH / effScale);
      slackY = Math.max(0.0, srcH - cropH);
      srcTop = panY * slackY;
    } else {
      dstH = Math.max(1, Math.min(targetH, Math.round(scaledH)));
      dstY = Math.floor((targetH - dstH) / 2);
      cropH = srcH;
      slackY = 0.0;
      srcTop = 0.0;
    }

    return { effScale, srcLeft, srcTop, cropW, cropH, dstX, dstY, dstW, dstH, slackX, slackY };
  }

  function canPanImage(img) {
    if (!img) return false;
    const s = img.settings;
    if (!img.source_width || !img.source_height) {
      return s.zoom > -0.999;
    }
    const swapped = s.rotation === 90 || s.rotation === 270;
    const srcW = swapped ? img.source_height : img.source_width;
    const srcH = swapped ? img.source_width : img.source_height;
    const { w: targetW, h: targetH } = logicalSize();
    const f = computeFraming(srcW, srcH, targetW, targetH, s.zoom, s.pan_x, s.pan_y);
    return f.slackX > 1 || f.slackY > 1;
  }

  function formatSliderValue(id, value) {
    const num = Number(value);
    if (id === "zoom") {
      if (num <= -0.995) return "-1.00 · Contain";
      if (num < -0.005) return `${num.toFixed(2)} · Letterbox`;
      if (num <= 0.005) return "0.00 · Cover";
      return `+${num.toFixed(2)}×`;
    }
    if (id === "cutoff") return `${num.toFixed(1)}%`;
    return num.toFixed(2);
  }

  function syncSliderDisplay(sliderId, valId, value, fmtKey) {
    const el = $(sliderId);
    el.value = String(value);
    $(valId).textContent = formatSliderValue(fmtKey, value);
  }

  function renderInspector() {
    const img = getSelectedImage();
    if (!img) {
      $("inspector-empty").classList.remove("hidden");
      $("inspector-content").classList.add("hidden");
      return;
    }

    $("inspector-empty").classList.add("hidden");
    $("inspector-content").classList.remove("hidden");

    const s = img.settings;
    const mount = appState.data.preferences.mount_orientation;

    $("selected-filename").textContent = img.filename;
    const kb = img.bmp_bytes ? `${Math.round(img.bmp_bytes / 1024)} KB BMP` : "BMP pending";
    const dims = img.source_width && img.source_height ? `${img.source_width}×${img.source_height}` : "";
    $("selected-meta").textContent = [dims, `→ ${img.output_bmp}`, kb].filter(Boolean).join(" · ");

    // Hardware bezel
    const bezel = $("x4-device-bezel");
    bezel.dataset.mount = mount;
    const viewport = $("preview-viewport");
    const panEnabled = canPanImage(img);
    viewport.classList.toggle("zoom-1to1", appState.is1to1);
    viewport.classList.toggle("can-pan", panEnabled);
    $("viewport-pan-hint").textContent = panEnabled ? "Drag to pan · Scroll to zoom" : "Scroll to zoom";
    $("btn-toggle-1to1").classList.toggle("active", appState.is1to1);

    const previewImg = $("preview-img");
    const targetSrc = buildPreviewUrl(img.id, img.render_signature);
    if (previewImg.dataset.imgId !== img.id || previewImg.dataset.sig !== img.render_signature) {
      previewImg.src = targetSrc;
      previewImg.dataset.imgId = img.id;
      previewImg.dataset.sig = img.render_signature;
    }

    // Preload source image silently for instant pan/zoom + Hold Original
    ensureSourceImage(img.id, s.rotation).catch(() => {});

    // Framing controls
    $("btn-zoom-contain").classList.toggle("active", Math.abs(s.zoom + 1.0) < 0.01);
    $("btn-zoom-cover").classList.toggle("active", Math.abs(s.zoom) < 0.01);
    $("contain-controls").classList.toggle("hidden", s.zoom >= -0.005);
    document.querySelectorAll("[data-bg]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.bg === s.background);
    });
    syncSliderDisplay("slider-zoom", "val-zoom", s.zoom, "zoom");

    // Color & dithering
    document.querySelectorAll("[data-color-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.colorMode === s.color_mode);
    });
    $("select-dither").value = s.dither;
    syncSliderDisplay("slider-dither-strength", "val-dither-strength", s.dither_strength, "strength");

    // Tone sliders
    $("chk-auto-contrast").checked = Boolean(s.auto_contrast);
    $("row-cutoff").classList.toggle("disabled", !s.auto_contrast);
    $("chk-invert").checked = Boolean(s.invert);
    syncSliderDisplay("slider-cutoff", "val-cutoff", s.auto_contrast_cutoff, "cutoff");
    syncSliderDisplay("slider-brightness", "val-brightness", s.brightness, "brightness");
    syncSliderDisplay("slider-contrast", "val-contrast", s.contrast, "contrast");
    syncSliderDisplay("slider-gamma", "val-gamma", s.gamma, "gamma");
    syncSliderDisplay("slider-sharpen", "val-sharpen", s.sharpen, "sharpen");
  }

  function renderAll() {
    renderTopBar();
    renderGallery();
    renderInspector();
  }

  function applyState(newState, preferredSelectedId = null) {
    // Preserve any optimistic tweaks that have not yet finished syncing to disk.
    newState.images.forEach((img) => {
      const queued = appState.queuedPatchById.get(img.id);
      if (queued) {
        Object.assign(img.settings, queued);
      }
      if (
        appState.pendingPatchImageId === img.id &&
        Object.keys(appState.pendingPatch).length > 0
      ) {
        Object.assign(img.settings, appState.pendingPatch);
      }
    });

    appState.data = newState;
    const ids = new Set(newState.images.map((i) => i.id));
    if (preferredSelectedId && ids.has(preferredSelectedId)) {
      appState.selectedId = preferredSelectedId;
    } else if (!appState.selectedId || !ids.has(appState.selectedId)) {
      appState.selectedId = newState.images.length > 0 ? newState.images[0].id : null;
    }
    renderAll();
  }

  function selectImage(imageId) {
    if (appState.patchTimer) {
      flushPendingPatch();
    }
    appState.selectedId = imageId;
    $("original-peek-img").classList.add("hidden");
    $("pan-canvas").classList.add("hidden");
    renderGallery();
    renderInspector();
  }

  // Interactive pan/zoom canvas preview (supports negative letterbox zoom too!)
  function drawPanCanvas(sourceImg, settings) {
    const canvas = $("pan-canvas");
    const { w: targetW, h: targetH } = logicalSize();
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    const f = computeFraming(
      sourceImg.naturalWidth,
      sourceImg.naturalHeight,
      targetW,
      targetH,
      settings.zoom,
      settings.pan_x,
      settings.pan_y
    );

    ctx.fillStyle = settings.background === "black" ? "#000000" : "#ffffff";
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.drawImage(sourceImg, f.srcLeft, f.srcTop, f.cropW, f.cropH, f.dstX, f.dstY, f.dstW, f.dstH);
    canvas.classList.remove("hidden");
  }

  // Mutations & immediate sync (single-flight coalescing queue)
  function enqueuePatch(imageId, patch) {
    const existing = appState.queuedPatchById.get(imageId) || {};
    appState.queuedPatchById.set(imageId, { ...existing, ...patch });
    if (!appState.patchInFlight) {
      drainPatchQueue();
    }
  }

  async function drainPatchQueue() {
    if (appState.patchInFlight || appState.queuedPatchById.size === 0) return;
    const nextEntry = appState.queuedPatchById.entries().next().value;
    if (!nextEntry) return;
    const [imageId, patch] = nextEntry;
    appState.queuedPatchById.delete(imageId);

    appState.patchInFlight = true;
    beginSync("Syncing to /processed…");
    try {
      const res = await apiJson(`/api/images/${encodeURIComponent(imageId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!appState.queuedPatchById.has(imageId)) {
        $("pan-canvas").classList.add("hidden");
      }
      applyState(res.state, appState.selectedId);
      endSync();
      if (appState.gridOpen && imageId === appState.selectedId) {
        updateGridSelectionHighlight();
      }
    } catch (err) {
      $("pan-canvas").classList.add("hidden");
      endSync(err.message);
    } finally {
      appState.patchInFlight = false;
      if (appState.queuedPatchById.size > 0) {
        drainPatchQueue();
      }
    }
  }

  function commitPatch(imageId, patch) {
    const img = appState.data?.images.find((i) => i.id === imageId);
    if (img) {
      Object.assign(img.settings, patch);
    }
    if (appState.pendingPatchImageId === imageId && Object.keys(appState.pendingPatch).length > 0) {
      patch = { ...appState.pendingPatch, ...patch };
      appState.pendingPatch = {};
      appState.pendingPatchImageId = null;
      if (appState.patchTimer) {
        window.clearTimeout(appState.patchTimer);
        appState.patchTimer = null;
      }
    }
    enqueuePatch(imageId, patch);
  }

  function queuePatch(patch, delayMs = 130) {
    const img = getSelectedImage();
    if (!img) return;
    if (appState.pendingPatchImageId && appState.pendingPatchImageId !== img.id) {
      flushPendingPatch();
    }
    // Optimistically reflect local state for smooth UI feedback
    Object.assign(img.settings, patch);
    appState.pendingPatchImageId = img.id;
    appState.pendingPatch = { ...appState.pendingPatch, ...patch };
    if (appState.patchTimer) {
      window.clearTimeout(appState.patchTimer);
    }
    appState.patchTimer = window.setTimeout(() => {
      flushPendingPatch();
    }, delayMs);
  }

  function flushPendingPatch() {
    if (appState.patchTimer) {
      window.clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
    }
    const imageId = appState.pendingPatchImageId;
    const patch = appState.pendingPatch;
    appState.pendingPatch = {};
    appState.pendingPatchImageId = null;
    if (!imageId || Object.keys(patch).length === 0) return;
    enqueuePatch(imageId, patch);
  }

  function rotateImageBy(imageId, deltaCw) {
    const img = appState.data?.images.find((i) => i.id === imageId);
    if (!img) return;
    const nextRot = (img.settings.rotation + deltaCw + 360) % 360;
    commitPatch(imageId, { rotation: nextRot });
  }

  async function deleteImage(imageId) {
    const img = appState.data?.images.find((i) => i.id === imageId);
    if (!img) return;
    const ok = window.confirm(`Delete "${img.filename}" from /images and /processed?`);
    if (!ok) return;
    beginSync("Deleting photo…");
    try {
      const res = await apiJson(`/api/images/${encodeURIComponent(imageId)}`, {
        method: "DELETE",
      });
      applyState(res.state);
      showToast(`Deleted ${img.filename}`);
      endSync();
    } catch (err) {
      endSync(err.message);
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    beginSync(`Uploading ${files.length} ${files.length === 1 ? "photo" : "photos"}…`);
    try {
      const res = await apiJson("/api/images", {
        method: "POST",
        body: form,
      });
      const firstNewId = res.added.length > 0 ? res.added[0].id : null;
      applyState(res.state, firstNewId);
      if (res.added.length > 0) {
        showToast(`Added & synced ${res.added.length} ${res.added.length === 1 ? "photo" : "photos"}`);
      }
      if (res.errors.length > 0) {
        res.errors.forEach((e) => showToast(`${e.filename}: ${e.error}`, true));
      }
      endSync();
    } catch (err) {
      endSync(err.message);
    }
  }

  async function setMountOrientation(mount) {
    if (!appState.data || appState.data.preferences.mount_orientation === mount) return;
    const n = appState.data.images.length;
    beginSync(n > 0 ? `Re-orienting ${n} BMPs in /processed…` : "Updating mount…");
    try {
      const res = await apiJson("/api/preferences", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mount_orientation: mount }),
      });
      applyState(res.state, appState.selectedId);
      showToast(`Mount set to ${mount}`);
      endSync();
      if (appState.gridOpen) {
        renderDitherGrid();
      }
    } catch (err) {
      endSync(err.message);
    }
  }

  async function resetCurrentTone() {
    const img = getSelectedImage();
    if (!img) return;
    beginSync("Resetting tone sliders…");
    try {
      const res = await apiJson(`/api/images/${encodeURIComponent(img.id)}/reset-tone`, {
        method: "POST",
      });
      applyState(res.state, img.id);
      showToast("Tone sliders reset to defaults");
      endSync();
      if (appState.gridOpen) {
        renderDitherGrid();
      }
    } catch (err) {
      endSync(err.message);
    }
  }

  // 2 × 9 Color Mode × Dithering Comparison Grid
  function openDitherGrid() {
    const img = getSelectedImage();
    if (!img) return;
    appState.gridOpen = true;
    appState.gridPanX = 0.5;
    appState.gridPanY = 0.5;
    $("dither-grid-modal").classList.remove("hidden");
    renderDitherGrid();
  }

  function closeDitherGrid() {
    appState.gridOpen = false;
    $("dither-grid-modal").classList.add("hidden");
  }

  function updateGridSelectionHighlight() {
    const img = getSelectedImage();
    if (!img) return;
    const s = img.settings;
    document.querySelectorAll(".dither-tile").forEach((tile) => {
      const match = tile.dataset.colorMode === s.color_mode && tile.dataset.dither === s.dither;
      tile.classList.toggle("selected", match);
      const tag = tile.querySelector(".dither-tile-tag");
      tag.textContent = match ? "Active" : "";
    });
  }

  function applyGridZoomPosition() {
    const body = $("grid-modal-body");
    const is1to1 = appState.gridZoomMode === "1to1";
    body.classList.toggle("zoom-1to1", is1to1);
    $("btn-grid-fit").classList.toggle("active", !is1to1);
    $("btn-grid-zoom-mode").classList.toggle("active", is1to1);
    $("grid-pan-notice").classList.toggle("hidden", !is1to1);

    const { w: imgW, h: imgH } = logicalSize();
    document.querySelectorAll(".dither-tile-media").forEach((media) => {
      const im = media.querySelector("img");
      if (!im) return;
      if (!is1to1) {
        im.style.left = "";
        im.style.top = "";
        return;
      }
      const boxW = media.clientWidth || 180;
      const boxH = media.clientHeight || 180;
      const slackX = Math.max(0, imgW - boxW);
      const slackY = Math.max(0, imgH - boxH);
      im.style.left = `${-Math.round(appState.gridPanX * slackX)}px`;
      im.style.top = `${-Math.round(appState.gridPanY * slackY)}px`;
    });
  }

  function renderDitherGrid() {
    const img = getSelectedImage();
    if (!img) return;

    const token = ++appState.gridRenderToken;
    const s = img.settings;
    const body = $("grid-modal-body");
    body.classList.toggle("mount-landscape", isLandscapeMount());

    $("grid-modal-title").textContent = `2 × 9 Comparison — ${img.filename}`;
    $("grid-modal-subtitle").textContent =
      `Current tone: brightness=${s.brightness.toFixed(2)}, contrast=${s.contrast.toFixed(2)}, gamma=${s.gamma.toFixed(2)}, sharpen=${s.sharpen.toFixed(2)}, strength=${s.dither_strength.toFixed(2)}. Click any tile to apply immediately.`;

    COLOR_MODES.forEach((colorMode) => {
      const row = $(`grid-row-${colorMode}`);
      row.innerHTML = "";
      DITHER_MODES.forEach((dither) => {
        const isCurrent = s.color_mode === colorMode && s.dither === dither.id;
        const tile = document.createElement("button");
        tile.type = "button";
        tile.className = isCurrent ? "dither-tile selected" : "dither-tile";
        tile.dataset.colorMode = colorMode;
        tile.dataset.dither = dither.id;
        tile.id = `grid-tile-${colorMode}-${dither.id}`;
        tile.innerHTML = `
          <div class="dither-tile-head">
            <span class="dither-tile-title">${dither.label}</span>
            <span class="dither-tile-tag">${isCurrent ? "Active" : ""}</span>
          </div>
          <div class="dither-tile-media">
            <img alt="${colorMode} ${dither.label}" draggable="false" />
            <div class="dither-tile-loading">Rendering…</div>
          </div>
        `;

        const tileImg = tile.querySelector("img");
        const loader = tile.querySelector(".dither-tile-loading");
        tileImg.onload = () => {
          if (token === appState.gridRenderToken) {
            loader.remove();
            if (appState.gridZoomMode === "1to1") {
              applyGridZoomPosition();
            }
          }
        };
        tileImg.onerror = () => {
          loader.textContent = "Failed";
        };
        tileImg.src = buildPreviewUrl(img.id, `${img.render_signature}-${colorMode}-${dither.id}`, {
          color_mode: colorMode,
          dither: dither.id,
        });

        const media = tile.querySelector(".dither-tile-media");
        let movedDuringDrag = false;
        media.addEventListener("pointerdown", (ev) => {
          if (appState.gridZoomMode !== "1to1") return;
          movedDuringDrag = false;
          media.setPointerCapture(ev.pointerId);
          media.classList.add("panning");
          appState.gridDrag = {
            pointerId: ev.pointerId,
            startX: ev.clientX,
            startY: ev.clientY,
            startPanX: appState.gridPanX,
            startPanY: appState.gridPanY,
            boxW: media.clientWidth || 180,
            boxH: media.clientHeight || 180,
          };
        });
        media.addEventListener("pointermove", (ev) => {
          const drag = appState.gridDrag;
          if (!drag || drag.pointerId !== ev.pointerId) return;
          const dx = ev.clientX - drag.startX;
          const dy = ev.clientY - drag.startY;
          if (Math.hypot(dx, dy) > 4) movedDuringDrag = true;
          const { w: imgW, h: imgH } = logicalSize();
          const slackX = Math.max(1, imgW - drag.boxW);
          const slackY = Math.max(1, imgH - drag.boxH);
          appState.gridPanX = Math.max(0, Math.min(1, drag.startPanX - dx / slackX));
          appState.gridPanY = Math.max(0, Math.min(1, drag.startPanY - dy / slackY));
          applyGridZoomPosition();
        });
        media.addEventListener("pointerup", (ev) => {
          if (appState.gridDrag?.pointerId === ev.pointerId) {
            media.classList.remove("panning");
            appState.gridDrag = null;
          }
        });

        tile.addEventListener("click", () => {
          if (movedDuringDrag) {
            movedDuringDrag = false;
            return;
          }
          commitPatch(img.id, { color_mode: colorMode, dither: dither.id });
          showToast(`Applied ${colorMode} · ${dither.label}`);
          closeDitherGrid();
        });

        row.appendChild(tile);
      });
    });

    applyGridZoomPosition();
  }

  // Modal helpers
  function openSlideshowModal() {
    if (!appState.data) return;
    const s = appState.data.slideshow;
    $("input-interval-minutes").value = s.interval_minutes;
    $("input-shuffle").checked = Boolean(s.shuffle);
    $("input-auto-off").value = s.auto_off_hours;
    $("input-disable-auto-off-on-power").checked =
      s.disable_auto_off_on_power !== undefined ? Boolean(s.disable_auto_off_on_power) : true;
    $("slideshow-modal").classList.remove("hidden");
  }

  function closeSlideshowModal() {
    $("slideshow-modal").classList.add("hidden");
  }

  function openDefaultsModal() {
    if (!appState.data) return;
    const d = appState.data.preferences.defaults;
    $("def-color-mode").value = d.color_mode;
    $("def-dither").value = d.dither;
    $("def-zoom").value = d.zoom;
    $("def-background").value = d.background;
    $("def-auto-contrast").checked = Boolean(d.auto_contrast);
    $("def-invert").checked = Boolean(d.invert);
    $("def-brightness").value = d.brightness;
    $("def-contrast").value = d.contrast;
    $("def-gamma").value = d.gamma;
    $("def-sharpen").value = d.sharpen;
    $("def-cutoff").value = d.auto_contrast_cutoff;
    $("def-dither-strength").value = d.dither_strength;
    $("defaults-modal").classList.remove("hidden");
  }

  function closeDefaultsModal() {
    $("defaults-modal").classList.add("hidden");
  }

  function openApplyAllModal() {
    const img = getSelectedImage();
    if (!img || !appState.data) return;
    const s = img.settings;
    $("chk-apply-include-zoom").checked = false;
    $("apply-all-summary").textContent =
      `Copies ${s.color_mode} · ${s.dither} from "${img.filename}" to all ${appState.data.images.length} photos while preserving each photo's rotation and crop.`;
    $("apply-all-modal").classList.remove("hidden");
  }

  function closeApplyAllModal() {
    $("apply-all-modal").classList.add("hidden");
  }

  // Event wiring
  function wireEvents() {
    // Mount orientation buttons
    document.querySelectorAll(".mount-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMountOrientation(btn.dataset.mount));
    });

    // Uploads
    const triggerFilePicker = () => $("file-upload-input").click();
    $("btn-add-photos").addEventListener("click", triggerFilePicker);
    $("btn-empty-upload").addEventListener("click", triggerFilePicker);
    $("file-upload-input").addEventListener("change", (ev) => {
      uploadFiles(ev.target.files);
      ev.target.value = "";
    });

    // Full-window drag & drop
    window.addEventListener("dragenter", (ev) => {
      if (!ev.dataTransfer?.types?.includes("Files")) return;
      ev.preventDefault();
      appState.dropDepth += 1;
      $("drop-overlay").classList.remove("hidden");
    });
    window.addEventListener("dragover", (ev) => {
      if (!ev.dataTransfer?.types?.includes("Files")) return;
      ev.preventDefault();
    });
    window.addEventListener("dragleave", (ev) => {
      if (!ev.dataTransfer?.types?.includes("Files")) return;
      ev.preventDefault();
      appState.dropDepth = Math.max(0, appState.dropDepth - 1);
      if (appState.dropDepth === 0) {
        $("drop-overlay").classList.add("hidden");
      }
    });
    window.addEventListener("drop", (ev) => {
      if (!ev.dataTransfer?.types?.includes("Files")) return;
      ev.preventDefault();
      appState.dropDepth = 0;
      $("drop-overlay").classList.add("hidden");
      uploadFiles(ev.dataTransfer.files);
    });

    // Bezel stage toggles
    $("btn-toggle-1to1").addEventListener("click", () => {
      appState.is1to1 = !appState.is1to1;
      renderInspector();
    });

    const peekBtn = $("btn-peek-original");
    const showOrig = async () => {
      const img = getSelectedImage();
      if (!img) return;
      try {
        const srcImg = await ensureSourceImage(img.id, img.settings.rotation);
        const peekEl = $("original-peek-img");
        peekEl.src = srcImg.src;
        peekEl.classList.remove("hidden");
      } catch {
        // ignore peek failures
      }
    };
    const hideOrig = () => $("original-peek-img").classList.add("hidden");
    peekBtn.addEventListener("pointerdown", showOrig);
    peekBtn.addEventListener("pointerup", hideOrig);
    peekBtn.addEventListener("pointerleave", hideOrig);
    peekBtn.addEventListener("pointercancel", hideOrig);

    // Interactive pan & wheel zoom on preview viewport (works in letterbox zoom too)
    const viewport = $("preview-viewport");
    viewport.addEventListener("pointerdown", async (ev) => {
      const img = getSelectedImage();
      if (!img || !canPanImage(img)) return;
      ev.preventDefault();
      viewport.setPointerCapture(ev.pointerId);
      viewport.classList.add("panning");
      let srcImg = null;
      try {
        srcImg = await ensureSourceImage(img.id, img.settings.rotation);
      } catch {
        srcImg = null;
      }
      appState.activeDrag = {
        pointerId: ev.pointerId,
        startX: ev.clientX,
        startY: ev.clientY,
        startPanX: img.settings.pan_x,
        startPanY: img.settings.pan_y,
        rectW: viewport.clientWidth || 216,
        rectH: viewport.clientHeight || 360,
        srcImg,
      };
      if (srcImg) drawPanCanvas(srcImg, img.settings);
    });
    viewport.addEventListener("pointermove", (ev) => {
      const drag = appState.activeDrag;
      const img = getSelectedImage();
      if (!drag || !img || drag.pointerId !== ev.pointerId) return;
      const { w: targetW, h: targetH } = logicalSize();
      const srcW = drag.srcImg?.naturalWidth || targetW;
      const srcH = drag.srcImg?.naturalHeight || targetH;
      const f = computeFraming(srcW, srcH, targetW, targetH, img.settings.zoom, img.settings.pan_x, img.settings.pan_y);

      const dxScreen = ev.clientX - drag.startX;
      const dyScreen = ev.clientY - drag.startY;
      const dxLogical = dxScreen * (targetW / drag.rectW);
      const dyLogical = dyScreen * (targetH / drag.rectH);

      let nextPanX = drag.startPanX;
      let nextPanY = drag.startPanY;
      if (f.slackX > 1) {
        nextPanX = Math.max(0, Math.min(1, drag.startPanX - dxLogical / (f.slackX * f.effScale)));
      }
      if (f.slackY > 1) {
        nextPanY = Math.max(0, Math.min(1, drag.startPanY - dyLogical / (f.slackY * f.effScale)));
      }

      img.settings.pan_x = nextPanX;
      img.settings.pan_y = nextPanY;
      if (drag.srcImg) drawPanCanvas(drag.srcImg, img.settings);
    });
    const finishPan = (ev) => {
      const drag = appState.activeDrag;
      const img = getSelectedImage();
      if (!drag || drag.pointerId !== ev.pointerId) return;
      viewport.classList.remove("panning");
      appState.activeDrag = null;
      if (img) {
        commitPatch(img.id, { pan_x: img.settings.pan_x, pan_y: img.settings.pan_y });
      }
    };
    viewport.addEventListener("pointerup", finishPan);
    viewport.addEventListener("pointercancel", finishPan);

    viewport.addEventListener(
      "wheel",
      async (ev) => {
        const img = getSelectedImage();
        if (!img) return;
        ev.preventDefault();
        const delta = ev.deltaY < 0 ? 0.08 : -0.08;
        let nextZoom = Math.max(-1.0, Math.min(3.0, Number((img.settings.zoom + delta).toFixed(2))));
        // Snap crisply onto exact Cover (0.0) when crossing within 0.04
        if (Math.abs(nextZoom) <= 0.04 && Math.abs(img.settings.zoom) > 0.04) {
          nextZoom = 0.0;
        }
        if (nextZoom === img.settings.zoom) return;
        img.settings.zoom = nextZoom;
        syncSliderDisplay("slider-zoom", "val-zoom", nextZoom, "zoom");
        $("btn-zoom-contain").classList.toggle("active", Math.abs(nextZoom + 1.0) < 0.01);
        $("btn-zoom-cover").classList.toggle("active", Math.abs(nextZoom) < 0.01);
        $("contain-controls").classList.toggle("hidden", nextZoom >= -0.005);
        try {
          const srcImg = await ensureSourceImage(img.id, img.settings.rotation);
          drawPanCanvas(srcImg, img.settings);
        } catch {
          // ignore
        }
        queuePatch({ zoom: nextZoom }, 150);
      },
      { passive: false }
    );

    // Quick toolbar actions
    $("btn-rot-ccw").addEventListener("click", () => {
      const img = getSelectedImage();
      if (img) rotateImageBy(img.id, -90);
    });
    $("btn-rot-cw").addEventListener("click", () => {
      const img = getSelectedImage();
      if (img) rotateImageBy(img.id, 90);
    });
    $("btn-delete-image").addEventListener("click", () => {
      const img = getSelectedImage();
      if (img) deleteImage(img.id);
    });
    $("btn-open-grid").addEventListener("click", openDitherGrid);
    $("btn-open-grid-inline").addEventListener("click", openDitherGrid);

    // Framing controls
    $("btn-zoom-contain").addEventListener("click", () => {
      const img = getSelectedImage();
      if (!img) return;
      commitPatch(img.id, { zoom: -1.0 });
    });
    $("btn-zoom-cover").addEventListener("click", () => {
      const img = getSelectedImage();
      if (!img) return;
      commitPatch(img.id, { zoom: 0.0 });
    });
    document.querySelectorAll("[data-bg]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const img = getSelectedImage();
        if (!img) return;
        commitPatch(img.id, { background: btn.dataset.bg });
      });
    });
    $("btn-reset-crop").addEventListener("click", () => {
      const img = getSelectedImage();
      if (!img) return;
      commitPatch(img.id, { zoom: 0.0, pan_x: 0.5, pan_y: 0.5 });
    });

    // Color & dithering controls
    document.querySelectorAll("[data-color-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const img = getSelectedImage();
        if (!img) return;
        commitPatch(img.id, { color_mode: btn.dataset.colorMode });
      });
    });
    $("select-dither").addEventListener("change", (ev) => {
      const img = getSelectedImage();
      if (!img) return;
      commitPatch(img.id, { dither: ev.target.value });
    });

    // Checkboxes
    $("chk-auto-contrast").addEventListener("change", (ev) => {
      const img = getSelectedImage();
      if (!img) return;
      $("row-cutoff").classList.toggle("disabled", !ev.target.checked);
      commitPatch(img.id, { auto_contrast: ev.target.checked });
    });
    $("chk-invert").addEventListener("change", (ev) => {
      const img = getSelectedImage();
      if (!img) return;
      commitPatch(img.id, { invert: ev.target.checked });
    });

    // Sliders (live numeric readout + debounced sync + double-click reset)
    const sliderSpecs = [
      { id: "slider-zoom", valId: "val-zoom", key: "zoom", fmt: "zoom", previewCanvas: true },
      { id: "slider-dither-strength", valId: "val-dither-strength", key: "dither_strength", fmt: "strength" },
      { id: "slider-cutoff", valId: "val-cutoff", key: "auto_contrast_cutoff", fmt: "cutoff" },
      { id: "slider-brightness", valId: "val-brightness", key: "brightness", fmt: "brightness" },
      { id: "slider-contrast", valId: "val-contrast", key: "contrast", fmt: "contrast" },
      { id: "slider-gamma", valId: "val-gamma", key: "gamma", fmt: "gamma" },
      { id: "slider-sharpen", valId: "val-sharpen", key: "sharpen", fmt: "sharpen" },
    ];
    sliderSpecs.forEach(({ id, valId, key, fmt, previewCanvas }) => {
      const input = $(id);
      input.addEventListener("input", () => {
        const val = parseFloat(input.value);
        $(valId).textContent = formatSliderValue(fmt, val);
        const img = getSelectedImage();
        if (previewCanvas && img) {
          img.settings.zoom = val;
          $("btn-zoom-contain").classList.toggle("active", Math.abs(val + 1.0) < 0.01);
          $("btn-zoom-cover").classList.toggle("active", Math.abs(val) < 0.01);
          $("contain-controls").classList.toggle("hidden", val >= -0.005);
          ensureSourceImage(img.id, img.settings.rotation)
            .then((srcImg) => drawPanCanvas(srcImg, img.settings))
            .catch(() => {});
        }
        queuePatch({ [key]: val }, 140);
      });
      input.addEventListener("dblclick", () => {
        const defVal = parseFloat(input.dataset.default);
        if (Number.isNaN(defVal)) return;
        syncSliderDisplay(id, valId, defVal, fmt);
        const img = getSelectedImage();
        if (img) commitPatch(img.id, { [key]: defVal });
      });
    });

    $("btn-reset-tone").addEventListener("click", resetCurrentTone);
    $("btn-grid-reset-tone").addEventListener("click", resetCurrentTone);

    // 2 × 9 Grid Modal controls
    $("btn-close-grid").addEventListener("click", closeDitherGrid);
    $("dither-grid-modal").addEventListener("click", (ev) => {
      if (ev.target === $("dither-grid-modal")) closeDitherGrid();
    });
    $("btn-grid-fit").addEventListener("click", () => {
      appState.gridZoomMode = "fit";
      applyGridZoomPosition();
    });
    $("btn-grid-zoom-mode").addEventListener("click", () => {
      appState.gridZoomMode = "1to1";
      applyGridZoomPosition();
    });

    // Slideshow modal
    $("btn-slideshow-settings").addEventListener("click", openSlideshowModal);
    $("btn-close-slideshow").addEventListener("click", closeSlideshowModal);
    $("btn-cancel-slideshow").addEventListener("click", closeSlideshowModal);
    $("slideshow-modal").addEventListener("click", (ev) => {
      if (ev.target === $("slideshow-modal")) closeSlideshowModal();
    });
    $("slideshow-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      beginSync("Saving frame.cfg…");
      try {
        const res = await apiJson("/api/slideshow", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            interval_minutes: parseFloat($("input-interval-minutes").value),
            shuffle: $("input-shuffle").checked,
            auto_off_hours: parseFloat($("input-auto-off").value),
            disable_auto_off_on_power: $("input-disable-auto-off-on-power").checked,
          }),
        });
        applyState(res.state, appState.selectedId);
        closeSlideshowModal();
        showToast("Saved /frame.cfg");
        endSync();
      } catch (err) {
        endSync(err.message);
      }
    });

    // Defaults modal
    $("btn-default-settings").addEventListener("click", openDefaultsModal);
    $("btn-close-defaults").addEventListener("click", closeDefaultsModal);
    $("btn-cancel-defaults").addEventListener("click", closeDefaultsModal);
    $("defaults-modal").addEventListener("click", (ev) => {
      if (ev.target === $("defaults-modal")) closeDefaultsModal();
    });
    $("defaults-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      beginSync("Saving defaults…");
      try {
        const res = await apiJson("/api/preferences", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            defaults: {
              color_mode: $("def-color-mode").value,
              dither: $("def-dither").value,
              zoom: parseFloat($("def-zoom").value),
              background: $("def-background").value,
              auto_contrast: $("def-auto-contrast").checked,
              invert: $("def-invert").checked,
              brightness: parseFloat($("def-brightness").value),
              contrast: parseFloat($("def-contrast").value),
              gamma: parseFloat($("def-gamma").value),
              sharpen: parseFloat($("def-sharpen").value),
              auto_contrast_cutoff: parseFloat($("def-cutoff").value),
              dither_strength: parseFloat($("def-dither-strength").value),
            },
          }),
        });
        applyState(res.state, appState.selectedId);
        closeDefaultsModal();
        showToast("Saved new-photo defaults");
        endSync();
      } catch (err) {
        endSync(err.message);
      }
    });

    // Apply style to all modal
    $("btn-apply-all").addEventListener("click", openApplyAllModal);
    $("btn-close-apply-all").addEventListener("click", closeApplyAllModal);
    $("btn-cancel-apply-all").addEventListener("click", closeApplyAllModal);
    $("apply-all-modal").addEventListener("click", (ev) => {
      if (ev.target === $("apply-all-modal")) closeApplyAllModal();
    });
    $("btn-confirm-apply-all").addEventListener("click", async () => {
      const img = getSelectedImage();
      if (!img) return;
      const includeTone = $("chk-apply-include-tone").checked;
      const includeZoom = $("chk-apply-include-zoom").checked;
      const saveAsDefault = $("chk-apply-save-default").checked;
      closeApplyAllModal();
      beginSync("Applying style to all photos…");
      try {
        const res = await apiJson("/api/images/apply-style-all", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            style: img.settings,
            include_tone: includeTone,
            include_zoom: includeZoom,
            save_as_default: saveAsDefault,
          }),
        });
        applyState(res.state, img.id);
        showToast(`Synced style across ${res.updated} ${res.updated === 1 ? "photo" : "photos"}`);
        endSync();
      } catch (err) {
        endSync(err.message);
      }
    });

    // Escape closes active modal
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeDitherGrid();
        closeSlideshowModal();
        closeDefaultsModal();
        closeApplyAllModal();
      }
    });

    // Recompute 1:1 tile positioning on resize
    window.addEventListener("resize", () => {
      if (appState.gridOpen && appState.gridZoomMode === "1to1") {
        applyGridZoomPosition();
      }
    });
  }

  async function init() {
    wireEvents();
    try {
      const state = await apiJson("/api/state");
      applyState(state);
    } catch (err) {
      setSyncStatus("error", "Cannot reach studio server");
      showToast(err.message, true);
    }
  }

  init();
})();
