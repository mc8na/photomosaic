"use strict";

const state = {
  session: null,
  root: null,
  photosAlbum: null,
  selectedFiles: [],
  selectedSource: null,
  importing: false,
  previewBuilding: false,
  poolDirty: false,
  uploadNames: new Map(),
  inventory: [],
  selectedCandidates: [],
  thumbnailUrls: new Map(),
  thumbnailRequests: new Map(),
  cropThumbnailUrl: null,
  thumbnailObserver: null,
  thumbnailGeneration: 0,
  comparison: null,
  comparisonJobId: null,
  comparisonSettings: null,
  comparisonRunning: false,
  finalTargetId: "",
  preview: null,
  previewUrl: null,
  retouchDirty: false,
  renderJobId: null,
  renderStarting: false,
  generation: 0,
  invalidateTimer: null,
  invalidatePromise: Promise.resolve(),
  noticeTimer: null,
  cropReview: [],
  cropReviewIndex: 0,
  cropReviewTotal: 0,
  cropSource: null,
  cropRect: { x: 0, y: 0, width: 1, height: 1 },
  cropDrag: null,
  matchingPresetActive: false,
  matchingPresetBackup: null,
  rankedSettingsBackup: null,
};

const byId = (id) => document.getElementById(id);
function replaceElementChildren(id, ...children) {
  const element = byId(id);
  if (element) element.replaceChildren(...children);
}
const statusTerminal = new Set(["complete", "failed", "cancelled"]);
const outputLimits = { side: 40000, pixels: 400000000, warnPixels: 200000000 };
const MAX_OKLAB_CANDIDATE_WINDOW = 256;

function showNotice(message, type = "") {
  const notice = byId("notice");
  if (state.noticeTimer !== null) clearTimeout(state.noticeTimer);
  byId("noticeMessage").textContent = message;
  notice.className = `notice ${type}`.trim();
  notice.setAttribute("role", type === "error" ? "alert" : "status");
  notice.setAttribute("aria-live", type === "error" ? "assertive" : "polite");
  notice.hidden = false;
  const duration = type === "error" ? 10000 : 4500;
  const timer = setTimeout(() => {
    if (state.noticeTimer !== timer) return;
    state.noticeTimer = null;
    notice.hidden = true;
  }, duration);
  state.noticeTimer = timer;
}

function dismissNotice() {
  if (state.noticeTimer !== null) clearTimeout(state.noticeTimer);
  state.noticeTimer = null;
  byId("notice").hidden = true;
}

function clearNotice() {
  dismissNotice();
  byId("noticeMessage").textContent = "";
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "unknown";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toLocaleString(undefined, { maximumFractionDigits: 1 })} ${units[unit]}`;
}

function setDisabled(id, disabled, reason = "") {
  const control = byId(id);
  control.disabled = disabled;
  if (disabled && reason) control.dataset.disabledReason = reason;
  else delete control.dataset.disabledReason;

  const wrapper = control.parentElement?.classList.contains("disabled-control")
    ? control.parentElement
    : null;
  if (!control.parentNode) return;
  if (disabled && reason) {
    const hint = wrapper || document.createElement("span");
    if (!wrapper) {
      hint.className = "disabled-control";
      hint.tabIndex = 0;
      hint.setAttribute("role", "group");
      hint.setAttribute("aria-label", control.textContent.trim());
      const tooltip = document.createElement("span");
      tooltip.className = "disabled-tooltip";
      tooltip.id = `disabled-reason-${id}`;
      tooltip.setAttribute("role", "tooltip");
      control.before(hint);
      hint.append(control, tooltip);
      hint.setAttribute("aria-describedby", tooltip.id);
    }
    hint.querySelector(".disabled-tooltip").textContent = reason;
  } else if (!disabled && wrapper) {
    wrapper.before(control);
    wrapper.remove();
  }
}

function selectPoolSource(source) {
  state.selectedSource = source;
  if (source) state.poolDirty = true;
  const sources = {
    folder: "folderSource",
    photos: "photosSource",
    files: "filesSource",
  };
  Object.entries(sources).forEach(([name, id]) => {
    const active = name === source;
    byId(id).classList.toggle("selected", active);
    byId(id).setAttribute("aria-current", active ? "true" : "false");
  });
  byId("browseFolder").textContent = state.root ? "Change folder" : "Choose folder";
  byId("browsePhotos").textContent = state.photosAlbum ? "Change Photos album" : "Choose Photos album";
  updateBuildPoolButton();
}

function updateBuildPoolButton() {
  const connected = Boolean(state.session);
  const busy = state.importing || state.comparisonRunning || state.previewBuilding || Boolean(state.renderJobId);
  const ready = state.selectedSource === "folder" ? Boolean(state.root)
    : state.selectedSource === "photos" ? Boolean(state.photosAlbum)
      : state.selectedSource === "files" ? state.selectedFiles.length > 0 : false;
  const tooManyFiles = state.selectedSource === "files" && state.selectedFiles.length > 1500;
  const disabled = !connected || busy || !ready || tooManyFiles;
  const reason = !connected ? "Start a private session to build a tile pool."
    : state.importing ? "Wait for the current pool build to finish."
      : state.comparisonRunning ? "Wait for the comparison to finish before rebuilding the pool."
        : state.previewBuilding ? "Wait for the preview to finish before rebuilding the pool."
          : state.renderJobId ? "Wait for the render to finish before rebuilding the pool."
            : tooManyFiles ? "Choose no more than 1,500 files."
                : "Choose a folder, Photos album, or photo files first.";
  setDisabled("buildPool", disabled, reason);
  byId("buildPool").textContent = state.inventory.length
    ? (state.poolDirty ? "Rebuild tile pool" : "Build tile pool")
    : "Build tile pool";
}

function updatePoolControls() {
  const blocked = !state.session || state.importing || state.comparisonRunning
    || state.previewBuilding || Boolean(state.renderJobId);
  setDisabled("browseFolder", blocked, !state.session
    ? "Start a private session to choose a folder."
    : "Wait for the current pool build to finish.");
  setDisabled("browsePhotos", blocked, !state.session
    ? "Start a private session to choose a Photos album."
    : "Wait for the current pool build to finish.");
  setDisabled("dropTarget", blocked, !state.session
    ? "Start a private session to choose or drop photos."
    : "Wait for the current pool build to finish.");
  byId("fileInput").disabled = blocked;
  byId("includeDuplicates").disabled = blocked;
  updateBuildPoolButton();
}

function displayName(path) {
  if (state.uploadNames.has(String(path))) return state.uploadNames.get(String(path));
  return String(path || "Unknown file").split(/[\\/]/).filter(Boolean).pop() || "Unknown file";
}

function recordName(item) {
  return item?.display_name || displayName(item?.path || item);
}

function setConnected(connected, message) {
  const indicator = byId("connectionStatus");
  indicator.textContent = message;
  indicator.className = `connection ${connected ? "online" : "offline"}`;
  updatePoolControls();
  setDisabled("endSession", false);
  byId("footerSession").textContent = connected ? "Token held in memory only" : "No active session";
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.session?.token) headers.set("Authorization", `Bearer ${state.session.token}`);
  if (options.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...options, headers, cache: "no-store", credentials: "same-origin" });
  const contentType = response.headers.get("Content-Type") || "";
  const value = contentType.includes("application/json") ? await response.json() : await response.blob();
  if (!response.ok) {
    if (response.status === 404 && path.startsWith("/api/")) throw new Error("This app server is out of date. Close the old server and relaunch Photo Mosaic.");
    throw new Error(value?.error || `Request failed (${response.status})`);
  }
  return value;
}

function post(path, value) {
  return request(path, { method: "POST", body: JSON.stringify(value) });
}

async function createSession() {
  const session = await post("/api/session", {});
  state.session = session;
  const photosAvailable = session.platform === undefined || session.platform === "darwin";
  byId("photosSource").hidden = !photosAvailable;
  byId("intakeGrid").classList.toggle("two-routes", !photosAvailable);
  byId("sourceStageCopy").textContent = photosAvailable
    ? "Choose a folder, a Photos album, or individual files."
    : "Choose a folder or individual files.";
  byId("storageNote").textContent = photosAvailable
    ? "Folder imports read photos in place. Uploads and Photos albums are copied to temporary private session storage; originals are not moved."
    : "Folder imports read photos in place. Uploads are copied to temporary private session storage; originals are not moved.";
  byId("endSession").textContent = "End private session";
  setConnected(true, "Private session ready");
}

function sendHeartbeat() {
  if (state.session) request("/api/heartbeat").catch(() => {});
}

window.addEventListener("pagehide", (event) => {
  if (event.persisted || !state.session) return;
  const body = new Blob([JSON.stringify({
    session_id: state.session.session_id,
    token: state.session.token,
  })], { type: "application/json" });
  if (!navigator.sendBeacon("/api/session/close", body)) {
    fetch("/api/session/close", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: true,
    }).catch(() => {});
  }
});

setInterval(sendHeartbeat, 30000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) sendHeartbeat();
});

function clearPreview() {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  state.preview = null;
  state.retouchDirty = false;
  byId("previewResult").hidden = true;
  byId("previewProgress").hidden = true;
  byId("previewImage").removeAttribute("src");
  byId("warningApprovalRow").hidden = true;
  byId("gridApprovalRow").hidden = true;
  byId("approveWarnings").checked = false;
  byId("approveGrid").checked = false;
  setDisabled("renderButton", true, "Build a private preview before rendering.");
  byId("renderResult").textContent = "";
  byId("renderResult").className = "render-result";
}

async function discardPreview() {
  state.generation += 1;
  const previewId = state.preview?.preview_id;
  if (previewId) {
    if (state.renderJobId) {
      await cancelJob(state.renderJobId);
      state.renderJobId = null;
      byId("renderProgress").hidden = true;
    }
    try { await post("/api/invalidate-preview", { preview_id: previewId }); }
    catch (error) { showNotice(`Could not invalidate the previous preview: ${error.message}`, "error"); }
  }
  clearPreview();
}

function updateRenderButton() {
  if (!state.preview) {
    setDisabled("renderButton", true, "Build a private preview before rendering.");
    return;
  }
  const needsWarningApproval = state.preview.warnings.length > 0;
  const needsGridApproval = state.preview.layout.mismatch_requires_approval;
  const disabled = state.previewBuilding || state.retouchDirty || state.renderStarting || Boolean(state.renderJobId)
    || !byId("destinationPath").value.trim()
    || (needsWarningApproval && !byId("approveWarnings").checked)
    || (needsGridApproval && !byId("approveGrid").checked);
  const reason = state.previewBuilding ? "Wait for the preview to finish."
    : state.retouchDirty ? "Update and review the retouch preview first."
      : state.renderStarting || state.renderJobId ? "Rendering the approved preview."
        : !byId("destinationPath").value.trim() ? "Enter a new output PNG path."
    : needsWarningApproval && !byId("approveWarnings").checked ? "Approve the preview warnings first."
      : needsGridApproval && !byId("approveGrid").checked ? "Approve the grid mismatch first." : "";
  setDisabled("renderButton", disabled, reason);
}

function clearComparison() {
  state.comparison = null;
  state.comparisonJobId = null;
  state.comparisonSettings = null;
  state.finalTargetId = "";
  byId("comparisonResults").hidden = true;
  replaceElementChildren("comparisonResults");
  byId("rmseNotice").hidden = true;
  replaceElementChildren("finalTarget", new Option("Choose after comparison", ""));
  setDisabled("finalTarget", true, "Compare targets before choosing a final target.");
  setDisabled("makePreview", true, "Choose a final target after comparison.");
  byId("proofHint").textContent = "Compare targets to choose a final target and build a preview.";
  byId("compareProgress").hidden = true;
  clearPreview();
}

function invalidateLocalState(reason) {
  state.generation += 1;
  const hasServerState = Boolean(state.comparisonJobId || state.preview || state.renderJobId);
  clearComparison();
  state.renderJobId = null;
  byId("renderProgress").hidden = true;
  if (hasServerState && state.session) {
    clearTimeout(state.invalidateTimer);
    state.invalidateTimer = setTimeout(() => {
      state.invalidatePromise = post("/api/invalidate", { reason }).catch((error) => {
        showNotice(`Changed inputs locally; server invalidation failed: ${error.message}`, "error");
      });
    }, 120);
  }
}

function recordById(id) {
  return state.inventory.find((item) => item.id === id);
}

function clearCandidateThumbnails() {
  state.thumbnailGeneration += 1;
  state.thumbnailObserver?.disconnect();
  state.thumbnailObserver = null;
  state.thumbnailRequests.clear();
  state.thumbnailUrls.forEach((url) => URL.revokeObjectURL(url));
  state.thumbnailUrls.clear();
}

function filterCandidates(candidates, query) {
  const normalized = String(query || "").trim().toLocaleLowerCase();
  return normalized
    ? candidates.filter((item) => recordName(item).toLocaleLowerCase().includes(normalized))
    : candidates;
}

function loadCandidateThumbnail(image, item) {
  const cached = state.thumbnailUrls.get(item.id);
  if (cached) {
    image.src = cached;
    return;
  }
  let pending = state.thumbnailRequests.get(item.id);
  if (!pending) {
    const generation = state.thumbnailGeneration;
    pending = request(`/api/thumbnail/${encodeURIComponent(item.id)}`, { method: "GET" })
      .then((blob) => {
        if (generation !== state.thumbnailGeneration) return null;
        const url = URL.createObjectURL(blob);
        state.thumbnailUrls.set(item.id, url);
        return url;
      })
      .catch(() => null)
      .finally(() => state.thumbnailRequests.delete(item.id));
    state.thumbnailRequests.set(item.id, pending);
  }
  pending.then((url) => {
    if (image.isConnected === false) return;
    if (url) image.src = url;
    else {
      image.classList.add("thumbnail-error");
      image.alt = "Thumbnail unavailable";
    }
  });
}

function loadVisibleCandidateThumbnails() {
  if (typeof IntersectionObserver !== "undefined") return;
  const list = byId("candidateList");
  const bounds = list.getBoundingClientRect();
  list.querySelectorAll("img[data-source-id]:not([src])").forEach((image) => {
    const imageBounds = image.getBoundingClientRect();
    if (imageBounds.bottom < bounds.top - 80 || imageBounds.top > bounds.bottom + 80) return;
    const item = recordById(image.dataset.sourceId);
    if (item) loadCandidateThumbnail(image, item);
  });
}

function effectiveTileShape() {
  const selected = byId("tileShape")?.value || "auto";
  const shapes = [
    { value: "square", aspect: 1, order: 0 },
    { value: "3:2", aspect: 1.5, order: 1 },
    { value: "2:3", aspect: 2 / 3, order: 2 },
    { value: "3:4", aspect: 3 / 4, order: 3 },
    { value: "4:3", aspect: 4 / 3, order: 4 },
  ];
  if (selected !== "auto") return selected;
  const target = selectedTargetRecord();
  const dimensions = resolveDimensions(target, paperSettings());
  if (!dimensions || !target?.size) return "auto";
  const outputAspect = byId("fitMode").value === "keep_target_shape"
    ? target.size[0] / target.size[1]
    : dimensions[0] / dimensions[1];
  const exact = shapes.find((shape) => shape.aspect === outputAspect);
  if (exact) return exact.value;
  const eligible = state.inventory.filter((item) => item.success && item.included
    && item.id && item.size?.length === 2);
  const retainedArea = (aspect) => eligible.length
    ? eligible.reduce((total, item) => {
      const sourceAspect = item.size[0] / item.size[1];
      return total + Math.min(sourceAspect / aspect, aspect / sourceAspect);
    }, 0) / eligible.length
    : 0;
  shapes.sort((left, right) => {
    const distance = Math.abs(Math.log(left.aspect / outputAspect))
      - Math.abs(Math.log(right.aspect / outputAspect));
    if (distance) return distance;
    const retained = retainedArea(right.aspect) - retainedArea(left.aspect);
    return retained || left.order - right.order;
  });
  return shapes[0].value;
}

function selectedTileAspect() {
  const aspects = { square: 1, "3:2": 1.5, "2:3": 2 / 3, "3:4": 3 / 4, "4:3": 4 / 3 };
  return aspects[effectiveTileShape()] ?? null;
}

function sourceNeedsCropReview(item) {
  if (item?.crop_orientation?.crop_mode === "fixed") return false;
  if (byId("tileFitMode")?.value === "pad") return false;
  const aspect = selectedTileAspect();
  if (!aspect || !item?.size || item.size.length !== 2) return false;
  let sourceAspect = item.size[0] / item.size[1];
  const rotation = item.crop_orientation?.rotation_mode === "explicit"
    ? item.crop_orientation.effective_rotation_quarter_turns
    : (((aspect < 1 && sourceAspect > 1) || (aspect > 1 && sourceAspect < 1)) ? 1 : 0);
  if (rotation === 1 || rotation === 3) sourceAspect = 1 / sourceAspect;
  return Math.abs(sourceAspect - aspect) > 0.02;
}

function effectiveSourceRotation(item, aspect) {
  const sourceRatio = item?.size ? item.size[0] / item.size[1] : 1;
  return item?.crop_orientation?.rotation_mode === "explicit"
    ? item.crop_orientation.effective_rotation_quarter_turns
    : (((aspect < 1 && sourceRatio > 1) || (aspect > 1 && sourceRatio < 1)) ? 1 : 0);
}

function effectiveSourceRatio(item, aspect) {
  const sourceRatio = item?.size ? item.size[0] / item.size[1] : 1;
  const rotation = effectiveSourceRotation(item, aspect);
  return rotation === 1 || rotation === 3 ? 1 / sourceRatio : sourceRatio;
}

function tileCropRect(aspect, sourceRatio, x = 0.5, y = 0.5) {
  if (!Number.isFinite(aspect) || aspect <= 0 || !Number.isFinite(sourceRatio) || sourceRatio <= 0) {
    return { x: 0, y: 0, width: 1, height: 1 };
  }
  let width = 1;
  let height = 1;
  if (sourceRatio > aspect) width = aspect / sourceRatio;
  else height = sourceRatio / aspect;
  width = Math.min(1, Math.max(0, width));
  height = Math.min(1, Math.max(0, height));
  return {
    x: Math.min(1 - width, Math.max(0, x - width / 2)),
    y: Math.min(1 - height, Math.max(0, y - height / 2)),
    width,
    height,
  };
}

function centerCropRect(aspect, sourceRatio) {
  return tileCropRect(aspect, sourceRatio, 0.5, 0.5);
}

function updateCropOverlay() {
  const rect = state.cropRect;
  const overlay = byId("cropOverlay");
  overlay.style.left = `${rect.x * 100}%`;
  overlay.style.top = `${rect.y * 100}%`;
  overlay.style.width = `${rect.width * 100}%`;
  overlay.style.height = `${rect.height * 100}%`;
}

async function loadCropThumbnail(item) {
  const generation = state.generation;
  try {
    const blob = await request(
      `/api/thumbnail/${encodeURIComponent(item.id)}?tile_shape=${encodeURIComponent(effectiveTileShape())}&tile_fit_mode=${encodeURIComponent(byId("tileFitMode").value)}`,
      { method: "GET" },
    );
    if (generation !== state.generation || state.cropSource !== item) return;

    const nextUrl = URL.createObjectURL(blob);
    const cropImage = byId("cropImage");
    const previousUrl = state.cropThumbnailUrl;

    cropImage.onload = () => {
      if (state.cropSource !== item) return;
      byId("cropViewport").style.width = "fit-content";
      if (previousUrl) URL.revokeObjectURL(previousUrl);
      state.cropThumbnailUrl = nextUrl;
    };
    cropImage.onerror = () => {
      URL.revokeObjectURL(nextUrl);
      if (generation === state.generation) showNotice(`Could not display source preview: ${recordName(item)}`, "error");
    };
    cropImage.src = nextUrl;
  } catch (error) {
    if (generation === state.generation) showNotice(`Could not load source preview: ${error.message}`, "error");
  }
}

function openCropSource(item) {
  if (!item || byId("tileFitMode")?.value === "pad") return;
  state.cropSource = item;
  const aspect = selectedTileAspect();
  const sourceRatio = item.size ? item.size[0] / item.size[1] : 1;
  const fixed = item.crop_orientation?.crop_mode === "fixed";
  if (fixed) {
    const normalizedX = Number(item.crop_orientation.crop_x) + Number(item.crop_orientation.crop_width) / 2;
    const normalizedY = Number(item.crop_orientation.crop_y) + Number(item.crop_orientation.crop_height) / 2;
    state.cropRect = tileCropRect(aspect || 1, effectiveSourceRatio(item, aspect || 1), normalizedX, normalizedY);
  } else {
    state.cropRect = centerCropRect(aspect || 1, effectiveSourceRatio(item, aspect || 1));
  }
  const position = state.cropReviewIndex + 1;
  const count = state.cropReviewTotal;
  byId("cropTitle").textContent = count > 0
    ? `Choose subject area: ${recordName(item)} (${position} of ${count})`
    : `Choose subject area: ${recordName(item)}`;
  updateCropOverlay();
  loadCropThumbnail(item);
  if (!byId("cropEditor").open) byId("cropEditor").showModal();
}

function updateCropReview() {
  if (byId("tileFitMode")?.value === "pad") {
    state.cropReview = [];
    return;
  }
  state.cropReview = state.inventory.filter((item) => item.success && item.included && item.id && sourceNeedsCropReview(item));
  if (!byId("cropEditor")?.open && !state.cropReviewIndex) {
    state.cropReviewIndex = 0;
    state.cropReviewTotal = state.cropReview.length;
  }
  byId("openCropReview").hidden = state.cropReview.length === 0;
  byId("openCropReview").textContent = `Review ${state.cropReview.length} source crop${state.cropReview.length === 1 ? "" : "s"}`;
  replaceElementChildren("cropReviewList");
  const list = byId("cropReviewList");
  if (list) list.hidden = true;
}

function renderInventory() {
  clearCandidateThumbnails();
  const inventory = byId("inventory");
  replaceElementChildren("inventory");
  const summary = byId("poolSummary");
  const successful = state.inventory.filter((item) => item.success).length;
  const included = state.inventory.filter((item) => item.success && item.included).length;
  const failures = state.inventory.length - successful;
  const duplicates = state.inventory.filter((item) => item.success && item.duplicate).length;
  replaceElementChildren("poolSummary");
  [
    [included, "eligible tiles"],
    [state.inventory.length, "files reviewed"],
    [duplicates, "exact duplicates"],
    [failures, "file failures"],
  ].forEach(([count, label]) => {
    const item = document.createElement("span");
    item.innerHTML = `<strong>${count}</strong> ${label}`;
    summary.append(item);
  });
  summary.hidden = false;
  byId("inventoryWrap").hidden = false;
  byId("settingsPanel").disabled = included === 0;
  byId("settingsHint").hidden = included > 0;

  state.inventory.forEach((item) => {
    const row = document.createElement("div");
    row.className = "inventory-row";
    row.setAttribute("role", "listitem");
    const name = document.createElement("span");
    name.className = "file-name";
    name.textContent = recordName(item);
    name.title = recordName(item);
    const size = document.createElement("span");
    size.className = "file-meta";
    size.textContent = item.size ? `${item.size[0]} x ${item.size[1]}` : "No dimensions";
    const status = document.createElement("span");
    status.className = `status-tag ${item.success ? (item.duplicate ? "duplicate" : "") : "failed"}`;
    status.textContent = item.success ? (item.duplicate ? (item.included ? "Duplicate included" : "Duplicate excluded") : "Usable") : "Failed";
    const details = document.createElement("span");
    details.className = "file-meta";
    const policy = item.policy
      ? [item.policy.color_policy, item.policy.untagged_assumption].filter(Boolean).join("; ")
      : "";
    const frame = item.frame_count > 1 ? `first displayed image (${item.selected_frame + 1} of ${item.frame_count})` : "";
    details.textContent = item.error?.message || [item.format || "Image", frame, policy].filter(Boolean).join(" / ");
    details.title = item.error?.message || details.textContent;
    row.append(name, size, status, details);
    inventory.append(row);
  });
  renderCandidatePicker();
  updateCropReview();
}

function renderCandidatePicker() {
  updateDimensionReadout();
  replaceElementChildren("candidateList");
  const list = byId("candidateList");
  state.thumbnailObserver?.disconnect();
  state.thumbnailObserver = null;
  const eligible = state.inventory.filter((item) => item.success && item.included && item.id);
  const filtered = filterCandidates(eligible, byId("candidateSearch").value);
  byId("candidateCount").textContent = `${state.selectedCandidates.length} / 3 selected`;
  replaceElementChildren("selectedCandidateTray");
  const tray = byId("selectedCandidateTray");
  state.selectedCandidates.forEach((id) => {
    const item = recordById(id);
    if (!item) return;
    const selected = document.createElement("span");
    selected.className = "selected-candidate";
    const name = document.createElement("span");
    name.textContent = recordName(item);
    name.title = recordName(item);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "candidate-remove";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove ${recordName(item)} from target candidates`);
    remove.addEventListener("click", () => {
      state.selectedCandidates = state.selectedCandidates.filter((candidateId) => candidateId !== id);
      invalidateLocalState("candidate selection changed");
      renderCandidatePicker();
      updateDimensionReadout();
    });
    selected.append(name, remove);
    tray.append(selected);
  });
  if (!list || !tray) return;
  tray.hidden = state.selectedCandidates.length === 0;
  if (!eligible.length) {
    list.innerHTML = '<p class="empty-state">Build a tile pool to choose target candidates.</p>';
    byId("candidateSearch").disabled = true;
    updateComparisonButton();
    return;
  }
  byId("candidateSearch").disabled = false;
  if (!filtered.length) {
    list.innerHTML = '<p class="empty-state">No filenames match this search.</p>';
    updateComparisonButton();
    return;
  }
  const eligibleById = new Map(eligible.map((item) => [item.id, item]));
  if (typeof IntersectionObserver !== "undefined") {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        observer.unobserve(entry.target);
        const item = eligibleById.get(entry.target.dataset.sourceId);
        if (item) loadCandidateThumbnail(entry.target, item);
      });
    }, { root: list, rootMargin: "80px 0px" });
    state.thumbnailObserver = observer;
  }
  filtered.forEach((item, index) => {
    const label = document.createElement("label");
    label.className = "candidate-row";
    label.setAttribute("role", "listitem");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = item.id;
    checkbox.checked = state.selectedCandidates.includes(item.id);
    checkbox.setAttribute("aria-label", `Select ${recordName(item)} as a target candidate`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked && state.selectedCandidates.length >= 3) {
        checkbox.checked = false;
        showNotice("A comparison accepts no more than three target candidates.", "error");
        return;
      }
      state.selectedCandidates = checkbox.checked
        ? [...state.selectedCandidates, item.id]
        : state.selectedCandidates.filter((id) => id !== item.id);
      invalidateLocalState("candidate selection changed");
      renderCandidatePicker();
      [...list.querySelectorAll("input[type=checkbox]")]
        .find((candidate) => candidate.value === item.id)?.focus();
      updateDimensionReadout();
    });
    const thumbnail = document.createElement("img");
    thumbnail.className = "candidate-thumbnail";
    thumbnail.alt = "";
    thumbnail.width = 48;
    thumbnail.height = 48;
    thumbnail.loading = "lazy";
    thumbnail.decoding = "async";
    thumbnail.dataset.sourceId = item.id;
    const name = document.createElement("span");
    name.className = "candidate-name";
    name.textContent = recordName(item);
    const dimensions = document.createElement("span");
    dimensions.className = "candidate-dimensions";
    dimensions.textContent = item.size ? `${item.size[0]} x ${item.size[1]}` : "image";
    label.append(checkbox, thumbnail, name, dimensions);
    list.append(label);
    if (state.thumbnailObserver) state.thumbnailObserver.observe(thumbnail);
    else if (index < 12) loadCandidateThumbnail(thumbnail, item);
  });
  if (!state.thumbnailObserver) loadVisibleCandidateThumbnails();
  updateComparisonButton();
}

function updateComparisonButton() {
  const hasEligible = state.inventory.some((item) => item.success && item.included && item.id);
  const disabled = state.comparisonRunning || !hasEligible || state.selectedCandidates.length < 1;
  const reason = state.comparisonRunning ? "A comparison is already running."
    : !hasEligible ? "Import usable photographs before comparing targets."
      : "Select at least one target candidate to compare.";
  setDisabled("runComparison", disabled, reason);
}

function selectedTargetRecord() {
  return recordById(state.finalTargetId || state.selectedCandidates[0]);
}

function updateCorrectionControls() {
  const grayscale = byId("imageMode").value === "grayscale";
  const method = byId("correctionMethod");
  if (grayscale && method.value === "lab_mean_shift") method.value = "linear_blend";
  method.disabled = grayscale;
}

function updateMatchingPresetControls() {
  const descriptions = {
    exact: "Finds the lowest-cost assignment; can take longer on large mosaics.",
    fast_sparse: "Fast approximate matching for iteration; settings are fixed to prioritize speed.",
    greedy_swaps: "Uses greedy matching with swaps; faster, but may miss a lower-cost assignment.",
    greedy: "Builds a quick, simple assignment; may produce a weaker match.",
    sparse: "Searches a limited set of candidates per cell; faster than Exact, with optional fallback.",
    ranked_grayscale: "Fast grayscale matching that preserves spatial structure. Uses a small rank window instead of comparing every source with every cell.",
    mean_oklab_pca: "Fast full-color matching using mean OKLab PCA rank keys. It preserves mean color and brightness but does not preserve tile structure.",
  };
  if (byId("matchingAlgorithm").value === "mean_oklab_pca" && byId("imageMode").value !== "full_color") {
    byId("matchingAlgorithm").value = "fast_sparse";
  }
  const algorithm = byId("matchingAlgorithm").value;
  const fast = algorithm === "fast_sparse";
  const ranked = algorithm === "ranked_grayscale";
  const oklab = algorithm === "mean_oklab_pca";
  const wasRanked = Boolean(state.rankedSettingsBackup);
  const fixedControls = {
    sourceReuseLimit: "one",
    sparseCandidateCount: "30",
    sparseFallback: "none",
    descriptorMode: "4x4",
    blend: "0",
  };
  if (!ranked && wasRanked) {
    Object.entries(state.rankedSettingsBackup).forEach(([id, value]) => {
      byId(id).value = value;
    });
    state.rankedSettingsBackup = null;
  }
  if (fast && !state.matchingPresetActive) {
    state.matchingPresetBackup = Object.fromEntries(
      Object.keys(fixedControls).map((id) => [id, byId(id).value]),
    );
  } else if (!fast && state.matchingPresetActive && state.matchingPresetBackup) {
    Object.entries(state.matchingPresetBackup).forEach(([id, value]) => {
      byId(id).value = value;
    });
    state.matchingPresetBackup = null;
  }
  Object.entries(fixedControls).forEach(([id, value]) => {
    const control = byId(id);
    if (fast) control.value = value;
    control.disabled = fast;
  });
  if (ranked && !wasRanked) {
    state.rankedSettingsBackup = Object.fromEntries(
      ["imageMode", "descriptorMode", "blend"].map((id) => [id, byId(id).value]),
    );
  }
  byId("matchingHelp").textContent = descriptions[algorithm] || "";
  if (ranked) {
    byId("imageMode").value = "grayscale";
    byId("descriptorMode").value = "4x4";
    byId("blend").value = "0";
  }
  byId("rankedGrayscaleOption").disabled = byId("imageMode").value !== "grayscale";
  byId("oklabOption").disabled = byId("imageMode").value !== "full_color";
  byId("oklabWindowSetting").hidden = !oklab;
  byId("oklabCandidateWindow").disabled = !oklab;
  byId("rankedAvailabilityHelp").hidden = byId("imageMode").value === "grayscale";
  byId("imageMode").disabled = ranked;
  byId("rankedCandidateWindow").disabled = !ranked;
  byId("descriptorMode").disabled = fast || ranked;
  byId("blend").disabled = fast || ranked;
  updateCorrectionControls();
  state.matchingPresetActive = fast;
  byId("blendValue").textContent = Number(byId("blend").value) === 0
    ? "Off" : `${byId("blend").value}%`;
}

function paperSettings() {
  const preset = byId("paperPreset").value;
  let width;
  let height;
  let followTarget = preset !== "custom";
  if (preset === "custom") {
    const unitFactor = byId("paperUnit").value === "cm" ? 1 / 2.54 : 1;
    width = Number(byId("paperWidth").value) * unitFactor;
    height = Number(byId("paperHeight").value) * unitFactor;
  } else {
    [width, height] = preset.split("x").map(Number);
    const target = selectedTargetRecord();
    if (target?.size && target.size[0] > target.size[1]) [width, height] = [height, width];
  }
  return {
    paper_width_inches: width,
    paper_height_inches: height,
    paper_follow_target: followTarget,
    dpi: Number(byId("dpi").value),
    fit_mode: byId("fitMode").value,
    tile_fit_mode: byId("tileFitMode").value,
  };
}

function resolveDimensions(target, paper) {
  if (!target?.size || !Number.isFinite(paper.paper_width_inches) || !Number.isFinite(paper.paper_height_inches)) return null;
  const targetWidth = Number(target.size[0]);
  const targetHeight = Number(target.size[1]);
  if (paper.fit_mode === "keep_target_shape") {
    const longEdge = Math.max(Math.round(paper.paper_width_inches * paper.dpi), Math.round(paper.paper_height_inches * paper.dpi));
    if (targetWidth >= targetHeight) return [longEdge, Math.max(1, Math.round(longEdge * targetHeight / targetWidth))];
    return [Math.max(1, Math.round(longEdge * targetWidth / targetHeight)), longEdge];
  }
  const outputWidth = Math.round(paper.paper_width_inches * paper.dpi);
  const outputHeight = Math.round(paper.paper_height_inches * paper.dpi);
  return [outputWidth, outputHeight];
}

function updateDimensionReadout() {
  const target = selectedTargetRecord();
  const paper = paperSettings();
  updatePaperFitWarning(paper);
  const dimensions = resolveDimensions(target, paper);
  const box = byId("dimensionReadout");
  if (!dimensions || !dimensions.every(Number.isFinite)) {
    box.textContent = "Select a target and valid paper dimensions to estimate the output.";
    return;
  }
  const [width, height] = dimensions;
  const pixels = width * height;
  let message = `For ${recordName(target)}: ${width.toLocaleString()} x ${height.toLocaleString()} px at ${paper.dpi} DPI; ${ (width / paper.dpi).toFixed(2)} x ${(height / paper.dpi).toFixed(2)} in after rounding.`;
  if (byId("paperPreset").value === "custom" && width !== height) {
    const targetLandscape = target.size[0] > target.size[1];
    if (targetLandscape !== (paper.paper_width_inches > paper.paper_height_inches)) {
      message += " Custom width/height orientation does not match this target; swap the explicit dimensions.";
    }
  }
  if (paper.paper_follow_target && target.size && target.size[0] > target.size[1]) message += " Preset orientation follows this landscape target.";
  if (width > outputLimits.side || height > outputLimits.side || pixels > outputLimits.pixels) message += " Exceeds the hard output limit.";
  else if (pixels > outputLimits.warnPixels) message += " Resource review required above 200 MP.";
  box.textContent = message;
}

function updatePaperFitWarning(paper) {
  const box = byId("paperFitWarning");
  const { paper_width_inches: width, paper_height_inches: height } = paper;
  const candidates = state.finalTargetId ? [state.finalTargetId] : state.selectedCandidates;
  const mismatches = candidates.map(recordById).filter((target) => {
    if (!target?.size || !(width > 0) || !(height > 0)) return false;
    const targetAspect = target.size[0] / target.size[1];
    if (!Number.isFinite(targetAspect) || targetAspect <= 0) return false;
    const swap = paper.paper_follow_target && ((targetAspect > 1) !== (width > height));
    const paperAspect = swap ? height / width : width / height;
    // Relative ratio deviation follows the existing 2% grid mismatch convention.
    return Math.abs(paperAspect / targetAspect - 1) > 0.02;
  });
  box.hidden = mismatches.length === 0;
  const consequence = paper.fit_mode === "keep_target_shape"
    ? "Keep target shape preserves the target ratio and may not fill the selected sheet."
    : "Fill paper crops the target to fit.";
  box.textContent = mismatches.length
    ? `Paper ratio differs from ${mismatches.map(recordName).join(", ")}. ${consequence}` : "";
}

function renderComparison(result) {
  replaceElementChildren("comparisonResults");
  const container = byId("comparisonResults");
  if (!container) return;
  const heading = document.createElement("h3");
  heading.textContent = "Comparison results";
  const grid = document.createElement("div");
  grid.className = "result-grid";
  result.results.forEach((candidate) => {
    const item = recordById(candidate.target_id);
    const card = document.createElement("article");
    card.className = "result-card";
    const title = document.createElement("h4");
    title.textContent = recordName(item || candidate.target_id);
    const dimension = document.createElement("div");
    dimension.className = "result-dim";
    dimension.textContent = `${candidate.layout.width.toLocaleString()} x ${candidate.layout.height.toLocaleString()} px / ${candidate.layout.columns} columns x ${candidate.layout.rows} rows; ${assignmentUsageText(candidate)}`;
    const metrics = document.createElement("div");
    metrics.className = "metric-pair";
    [[candidate.rmse, "RMSE"], [candidate.relative_match_score, "Relative match score / 100"]].forEach(([value, label]) => {
      const metric = document.createElement("div");
      metric.className = "metric";
      const strong = document.createElement("strong");
      strong.textContent = Number(value).toFixed(2);
      const caption = document.createElement("span");
      caption.textContent = label;
      metric.append(strong, caption);
      metrics.append(metric);
    });
    const exact = document.createElement("p");
    exact.className = "result-extra";
    const solver = candidate.solver_metadata;
    const solverText = solver ? `; ${matchingDescription(solver)}, ${solver.image_mode === "grayscale" ? "Black and White" : "Full Color"}, ${solver.descriptor_mode}, descriptor v${solver.descriptor_version}, cost v${solver.cost_version}, ${solver.correction_method}, ${solver.correction_scope}, reuse ${solver.reuse_limit}${solver.algorithm === "sparse" ? `, ${sparseMatchingDetails(solver)}, fallback ${solver.fallback_used || solver.fallback_policy}` : solver.algorithm === "ranked_grayscale" ? `, ${rankedMatchingDetails(solver)}` : solver.algorithm === "mean_oklab_pca" ? `, ${oklabMatchingDetails(solver)}` : ""}; ${optimalityDescription(solver)}` : "";
    exact.textContent = `Mean assignment error: ${Number(candidate.mean_assignment_error).toFixed(3)}. Tile pool: ${candidate.eligible_source_ids.length} eligible sources${solverText}. Nominal ${candidate.layout.tile_shape}; actual cell aspect ${candidate.layout.actual_cell_aspect.toFixed(3)}; deviation ${(candidate.layout.relative_aspect_error * 100).toFixed(2)}%. Target area retained ${(candidate.layout.target_retained_fraction * 100).toFixed(1)}%.`;
    card.append(title, dimension, metrics, exact);
    grid.append(card);
  });
  container.append(heading, grid);
  container.hidden = false;

  const finalTarget = byId("finalTarget");
  replaceElementChildren("finalTarget", new Option("Choose the final target", ""));
  result.results.forEach((candidate) => {
    const item = recordById(candidate.target_id);
    finalTarget.add(new Option(recordName(item || candidate.target_id), candidate.target_id));
  });
  setDisabled("finalTarget", false);
  byId("proofHint").textContent = "Choose a final target to enable the private preview.";
  const warning = byId("rmseNotice");
  if (result.rmse_warning_state === "unconfigured" || result.rmse_warning_threshold == null) {
    warning.textContent = "RMSE warning threshold: unconfigured. No visual-calibration threshold has been approved; compare exact RMSE values directly.";
  } else {
    const threshold = Number(result.rmse_warning_threshold);
    const boundary = result.results.some((candidate) => Number(candidate.rmse) >= threshold);
    const qualifier = result.rmse_warning_state === "provisional"
      ? "Provisional RMSE advisory"
      : "RMSE advisory";
    const validation = result.rmse_warning_state === "provisional"
      ? " This threshold is not empirically calibrated and should be updated after real-photo tests."
      : "";
    warning.textContent = boundary
      ? `${qualifier}: one or more candidates meet or exceed ${threshold.toFixed(2)}.${validation}`
      : `${qualifier}: all candidates are below ${threshold.toFixed(2)}.${validation}`;
  }
  warning.hidden = false;
}

async function pollJob(jobId, kind, generation) {
  const progress = {
    import: ["importProgress", "importProgressBar", "importProgressText", "importProgressTitle"],
    compare: ["compareProgress", "compareProgressBar", "compareProgressText", "compareProgressTitle"],
    render: ["renderProgress", "renderProgressBar", "renderProgressText", "renderProgressTitle"],
  }[kind];
  const [blockId, barId, textId, titleId] = progress;
  const progressBlock = byId(blockId);
  progressBlock.hidden = false;
  if (kind === "compare") progressBlock.scrollIntoView?.({ behavior: "smooth", block: "center" });
  while (true) {
    if (generation !== state.generation) return null;
    const job = await request(`/api/status/${encodeURIComponent(jobId)}`);
    if (generation !== state.generation) return null;
    const total = Number(job.total || 0);
    const completed = Number(job.completed || 0);
    const bar = byId(barId);
    bar.max = Math.max(total, 1);
    bar.value = Math.min(completed, Math.max(total, 1));
    byId(textId).textContent = `${completed} / ${total}${job.stage ? ` - ${job.stage}` : ""}`;
    if (job.current_target_id) byId(textId).textContent += ` - ${recordName(recordById(job.current_target_id) || job.current_target_id)}`;
    if (kind === "compare" && Number(job.target_total || 0) > 0) {
      const targetCompleted = Number(job.target_completed || 0);
      const targetTotal = Number(job.target_total || 0);
      const targetPercent = Math.round((targetCompleted / targetTotal) * 100);
      const targetStage = job.target_stage === "coarse_costs" ? "coarse costs" : "detailed costs";
      byId(textId).textContent += ` - ${targetPercent}% ${targetStage}`;
    }
    byId(titleId).textContent = kind === "render" && total ? "Rendering print PNG" : kind === "compare" ? "Comparing selected targets" : job.stage?.startsWith("copying Photos") ? "Copying Photos originals" : "Analyzing photographs";
    if (statusTerminal.has(job.status)) {
      byId(blockId).hidden = true;
      if (job.status === "failed") throw new Error(`${job.error?.code ? `${job.error.code}: ` : ""}${job.error?.message || "The job failed"}`);
      if (job.status === "cancelled") throw new Error(job.error?.message || "The job was cancelled");
      return job;
    }
    await new Promise((resolve) => setTimeout(resolve, 220));
  }
}

async function cancelJob(jobId) {
  if (!jobId || !state.session) return;
  try {
    await post(`/api/cancel/${encodeURIComponent(jobId)}`, {});
  } catch (error) {
    showNotice(`Cancellation request failed: ${error.message}`, "error");
  }
}

async function runImport(payload) {
  const generation = state.generation;
  byId("importProgress").hidden = false;
  const started = await post("/api/import", payload);
  state.importJobId = started.job_id;
  const job = await pollJob(started.job_id, "import", generation);
  state.importJobId = null;
  if (!job) return;
  state.inventory = job.result.inventory;
  state.selectedCandidates = [];
  state.poolDirty = false;
  renderInventory();
  showNotice(`${job.result.usable_count} usable photographs imported; ${state.inventory.length - job.result.usable_count} file(s) need review.`, "success");
}

async function importAuthorizedFolder() {
  if (!state.root) return;
  clearNotice();
  invalidateLocalState("pool import started");
  await state.invalidatePromise;
  await runImport({ paths: [state.root.path], include_duplicates: byId("includeDuplicates").checked });
}

async function authorizeFolderPath(folder) {
  state.root = null;
  byId("authorizedRoot").textContent = "Checking folder access...";
  selectPoolSource(null);
  const root = await post("/api/authorize-folder", { folder, recursive: true });
  state.root = root;
  byId("authorizedRoot").textContent = `Selected: ${root.path}${root.recursive ? " (including subfolders)" : " (this folder only)"}`;
  selectPoolSource("folder");
  showNotice("Folder selected for this private session. Import reads photos in place.", "success");
  return root;
}

function fileToBase64(file) {
  return file.arrayBuffer().then((buffer) => {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const chunk = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += chunk) {
      binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + chunk, bytes.length)));
    }
    return btoa(binary);
  });
}

async function uploadSelectedFiles(files) {
  const uploaded = [];
  const failures = [];
  const message = byId("uploadSelection");
  for (let index = 0; index < files.length; index += 1) {
    const file = files[index];
    message.textContent = `Uploading ${index + 1} of ${files.length}: ${file.name}`;
    if (file.size > 100 * 1024 * 1024) {
      failures.push({ path: file.name, success: false, error: { message: "File exceeds the 100 MB per-file upload limit." } });
      continue;
    }
    try {
      const data = await fileToBase64(file);
      const response = await post("/api/upload", { files: [{ name: file.name, data }] });
      const path = response.uploaded[0].path;
      state.uploadNames.set(path, file.name);
      uploaded.push(path);
    } catch (error) {
      failures.push({ path: file.name, success: false, error: { message: error.message } });
    }
  }
  return { uploaded, failures };
}

function effectiveComparisonSettings(paper) {
  const selectedAlgorithm = byId("matchingAlgorithm").value || "fast_sparse";
  const fast = selectedAlgorithm === "fast_sparse";
  const ranked = selectedAlgorithm === "ranked_grayscale";
  const oklab = selectedAlgorithm === "mean_oklab_pca";
  return {
    ...paper,
    tile_shape: byId("tileShape").value,
    correction_strength: fast ? 0 : Number(byId("blend").value) / 100,
    blend: fast ? 0 : Number(byId("blend").value) / 100,
    cell_limit: byId("cellLimit").value ? Number(byId("cellLimit").value) : null,
    matching_algorithm: fast ? "sparse" : selectedAlgorithm,
    matching_preset: fast ? "fast_sparse" : null,
    source_reuse_limit: fast ? "one" : (byId("sourceReuseLimit").value || "one"),
    swap_iteration_limit: 100,
    sparse_candidate_count: fast ? 30 : (byId("sparseCandidateCount")?.value ? Number(byId("sparseCandidateCount").value) : 20),
    ranked_candidate_window: ranked ? Number(byId("rankedCandidateWindow").value) : 32,
    oklab_candidate_window: oklab ? Number(byId("oklabCandidateWindow").value) : 32,
    sparse_fallback: fast ? "none" : (byId("sparseFallback")?.value || "greedy_swaps"),
    descriptor_mode: fast ? "4x4" : (byId("descriptorMode").value || "4x4"),
    image_mode: byId("imageMode").value || "full_color",
    correction_method: byId("correctionMethod").value || "linear_blend",
    correction_scope: byId("correctionScope").value || "matching",
  };
}

function validateComparisonSettings(settings, counts = {}) {
  const algorithms = new Set(["exact", "greedy", "greedy_swaps", "sparse", "ranked_grayscale", "mean_oklab_pca"]);
  const imageModes = new Set(["full_color", "grayscale"]);
  const reuseLimits = new Set(["one", "two", "three", "unlimited"]);
  if (!algorithms.has(settings.matching_algorithm)) return "Choose a supported matching algorithm.";
  if (!imageModes.has(settings.image_mode)) return "Choose Full Color or Black and White image mode.";
  if (!reuseLimits.has(settings.source_reuse_limit)) return "Choose a supported repeated-source limit.";
  if (!Number.isInteger(settings.ranked_candidate_window)
    || settings.ranked_candidate_window < 1 || settings.ranked_candidate_window > 256) {
    return "Ranked candidate window must be a whole number from 1 to 256.";
  }
  if (settings.matching_algorithm === "ranked_grayscale") {
    if (settings.image_mode !== "grayscale") return "Ranked Structure requires Black and White mode.";
    if (settings.descriptor_mode !== "4x4") return "Ranked Structure requires the 4 x 4 tile descriptor.";
    if (settings.correction_strength !== 0 || settings.blend !== 0) {
      return "Ranked Structure does not support correction strength.";
    }
  }
  if (settings.matching_algorithm === "mean_oklab_pca") {
    if (settings.image_mode !== "full_color") return "Fast Color Rank requires Full Color mode.";
    if (!Number.isInteger(settings.oklab_candidate_window)
      || settings.oklab_candidate_window < 1 || settings.oklab_candidate_window > MAX_OKLAB_CANDIDATE_WINDOW) {
      return `OKLab candidate window must be a whole number from 1 to ${MAX_OKLAB_CANDIDATE_WINDOW}.`;
    }
    if (settings.correction_scope === "matching" && (settings.correction_strength !== 0 || settings.blend !== 0)) {
      return "Fast Color Rank requires zero matching correction strength or Render only correction.";
    }
    const capacity = { one: 1, two: 2, three: 3, unlimited: Infinity }[settings.source_reuse_limit];
    if (Number.isInteger(counts.sources) && Number.isInteger(counts.cells)
      && counts.cells > 0 && (counts.sources <= 0 || counts.cells > counts.sources * capacity)) {
      return `Fast Color Rank cannot assign ${counts.cells} cells to ${counts.sources} sources with reuse limit '${settings.source_reuse_limit}'; increase reuse or reduce the cell limit.`;
    }
  }
  if (settings.image_mode === "grayscale" && settings.correction_method === "lab_mean_shift") {
    return "Lab mean shift correction is unavailable for Black and White mosaics.";
  }
  if (settings.cell_limit !== null
    && (!Number.isInteger(settings.cell_limit) || settings.cell_limit < 1 || settings.cell_limit > 1500)) {
    return "Cell limit must be a whole number from 1 to 1,500.";
  }
  return "";
}

function matchingDescription(solver) {
  if (solver.matching_preset === "fast_sparse") return "Fast preview (Sparse)";
  const labels = {
    exact: "Exact",
    greedy: "Greedy approximate",
    greedy_swaps: "Fast approximate",
    sparse: "Sparse approximate",
    ranked_grayscale: "Ranked Structure (Grayscale)",
    mean_oklab_pca: "Fast Color Rank (OKLab)",
  };
  const label = labels[solver.algorithm] || "Configured";
  return solver.algorithm === "sparse" && solver.fallback_used
    ? `${label} (fallback: ${labels[solver.fallback_used] || solver.fallback_used})`
    : label;
}

function sparseMatchingDetails(solver) {
  const expansion = (solver.attempted_k || []).join(" -> ");
  const expansionBudget = solver.sparse_expansion_budget_applies
    ? `${solver.expansion_time_limit_seconds}s feasibility/K checks`
    : `${solver.expansion_time_limit_seconds}s expansion budget not applied with unlimited reuse`;
  const solverBudget = solver.sparse_solver_budget_applies
    ? `${solver.solver_time_limit_seconds}s stable solve/fallback checks`
    : `${solver.solver_time_limit_seconds}s solver budget not applied with unlimited reuse`;
  return `K ${solver.candidate_count} (${expansion}), max ${solver.max_k}; ${solver.edge_count}/${solver.edge_budget} retained edges; ${expansionBudget}; ${solverBudget}; checked, not hard timeouts`;
}

function optimalityDescription(solver) {
  if (solver.optimality_scope === "retained_sparse_graph") return "approximate over retained graph";
  if (solver.optimality_scope === "global_exact_assignment") return "global Exact optimum";
  if (solver.algorithm === "ranked_grayscale") return "limited to the ranked candidate window";
  if (solver.algorithm === "mean_oklab_pca") return "heuristic assignment limited to the OKLab candidate window";
  return "heuristic assignment";
}

function rankedMatchingDetails(solver) {
  const window = solver.ranked_candidate_window;
  return `ranked candidate window ${Number.isInteger(window) ? window : "unspecified"}`;
}

function oklabMatchingDetails(solver) {
  return `OKLab candidate window ${Number.isInteger(solver.oklab_candidate_window) ? solver.oklab_candidate_window : "unspecified"}`;
}

function assignmentUsageText(usage) {
  const distinct = usage.distinct_sources_used ?? usage.used_photos ?? 0;
  const cells = usage.assigned_cells ?? distinct;
  const repeated = (usage.repeated_source_counts || []).map(([id, count]) =>
    `${recordName(recordById(id) || id)} x${count}`).join(", ");
  return `${distinct} distinct source photo(s) used across ${cells} cell occurrences${repeated ? `; repeated: ${repeated}` : ""}`;
}

async function buildPreview() {
  if (!state.comparisonJobId || !state.finalTargetId) return;
  state.previewBuilding = true;
  updatePoolControls();
  clearNotice();
  await discardPreview();
  state.retouchDirty = true;
  const generation = state.generation;
  byId("previewProgress").hidden = false;
  setDisabled("makePreview", true, "Choose a final target after comparison.");
  try {
    const preview = await post("/api/preview", {
      comparison_job_id: state.comparisonJobId,
      target_id: state.finalTargetId,
      dpi: Number(byId("dpi").value),
      ...(state.comparisonSettings || effectiveComparisonSettings(paperSettings())),
    });
    if (generation !== state.generation) {
      byId("previewProgress").hidden = true;
      return;
    }
    state.preview = preview;
    const imageResponse = await request(preview.download_url, { method: "GET" });
    if (generation !== state.generation) {
      byId("previewProgress").hidden = true;
      return;
    }
    state.previewUrl = URL.createObjectURL(imageResponse);
    byId("previewImage").src = state.previewUrl;
    byId("retouchMethod").value = preview.render_correction.correction_method;
    byId("retouchMethod").options[1].disabled = preview.settings.image_mode === "grayscale";
    byId("retouchStrength").value = String(Math.round(preview.render_correction.correction_strength * 100));
    byId("retouchStrengthValue").textContent = Number(byId("retouchStrength").value) ? `${byId("retouchStrength").value}%` : "Off";
    byId("retouchStatus").textContent = "Current preview correction";
    renderPreviewDetails(preview);
    byId("previewProgress").hidden = true;
    byId("previewResult").hidden = false;
    byId("warningApprovalRow").hidden = preview.warnings.length === 0;
    byId("gridApprovalRow").hidden = !preview.layout.mismatch_requires_approval;
    state.retouchDirty = false;
    updateRenderButton();
  } catch (error) {
    byId("previewProgress").hidden = true;
    showNotice(error.message, "error");
  } finally {
    state.previewBuilding = false;
    updatePoolControls();
    updateRenderButton();
    setDisabled("makePreview", !state.comparisonJobId || !state.finalTargetId,
      "Choose a final target after comparison.");
  }
}

function retouchChanged() {
  if (!state.preview) return;
  state.retouchDirty = true;
  byId("approveWarnings").checked = false;
  byId("approveGrid").checked = false;
  byId("retouchStrengthValue").textContent = Number(byId("retouchStrength").value) ? `${byId("retouchStrength").value}%` : "Off";
  byId("retouchStatus").textContent = "Changes not yet applied";
  updateRenderButton();
}

async function applyRetouch() {
  if (!state.preview || state.previewBuilding || state.renderStarting || state.renderJobId) return;
  const generation = state.generation;
  state.previewBuilding = true;
  retouchChanged();
  byId("retouchMethod").disabled = true;
  byId("retouchStrength").disabled = true;
  setDisabled("applyRetouch", true, "Updating the preview.");
  setDisabled("makePreview", true, "Updating the preview.");
  byId("previewProgress").hidden = false;
  byId("retouchStatus").textContent = "Updating preview...";
  updatePoolControls();
  try {
    const preview = await post("/api/preview", {
      comparison_job_id: state.comparisonJobId,
      target_id: state.finalTargetId,
      previous_preview_id: state.preview.preview_id,
      retouch: { correction_method: byId("retouchMethod").value,
        correction_strength: Number(byId("retouchStrength").value) / 100 },
    });
    if (generation !== state.generation) return;
    state.preview = preview;
    const image = await request(preview.download_url, { method: "GET" });
    if (generation !== state.generation) return;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(image);
    byId("previewImage").src = state.previewUrl;
    renderPreviewDetails(preview);
    byId("warningApprovalRow").hidden = preview.warnings.length === 0;
    byId("gridApprovalRow").hidden = !preview.layout.mismatch_requires_approval;
    state.retouchDirty = false;
    byId("retouchStatus").textContent = "Preview updated. Review before rendering.";
  } catch (error) {
    if (generation === state.generation) {
      byId("retouchStatus").textContent = `Preview update failed: ${error.message}. Retry the update.`;
      showNotice(error.message, "error");
    }
  } finally {
    state.previewBuilding = false;
    byId("previewProgress").hidden = true;
    byId("retouchMethod").disabled = false;
    byId("retouchStrength").disabled = false;
    setDisabled("applyRetouch", false);
    setDisabled("makePreview", !state.comparisonJobId || !state.finalTargetId,
      "Choose a final target after comparison.");
    updatePoolControls();
    updateRenderButton();
  }
}

const warningText = {
  grid_aspect_mismatch: "The selected integer grid cannot achieve the nominal tile shape exactly, or differs by more than 2%; explicit approval is required.",
  substantial_target_crop: "The target crop retains less than 75% of the original target area.",
  substantial_source_crop: "At least one selected tile retains less than 75% of its source area.",
  tile_upscaling: "One or more selected tiles are enlarged beyond their cropped source dimensions.",
  output_resource_review: "The output exceeds 200 million pixels and requires resource review.",
};

function renderPreviewDetails(preview) {
  const details = byId("previewDimensions");
  const dims = preview.dimensions;
  const layout = preview.layout;
  const targetCrop = layout.target_crop;
  const solver = preview.solver_metadata;
  const solverText = solver ? ` Matching ${matchingDescription(solver)}; ${solver.image_mode === "grayscale" ? "Black and White" : "Full Color"}; ${solver.descriptor_mode}, descriptor v${solver.descriptor_version}, cost v${solver.cost_version}; ${solver.correction_method}; ${solver.correction_scope}; reuse ${solver.reuse_limit}${solver.algorithm === "sparse" ? `; ${sparseMatchingDetails(solver)}, fallback ${solver.fallback_used || solver.fallback_policy}` : solver.algorithm === "ranked_grayscale" ? `; ${rankedMatchingDetails(solver)}` : solver.algorithm === "mean_oklab_pca" ? `; ${oklabMatchingDetails(solver)}` : ""}; ${optimalityDescription(solver)}.` : "";
  details.textContent = `${dims.width.toLocaleString()} x ${dims.height.toLocaleString()} px at ${dims.dpi} DPI; ${dims.physical_width_inches.toFixed(2)} x ${(dims.physical_height_inches).toFixed(2)} in after rounding. Selected grid ${layout.columns} x ${layout.rows}; ${assignmentUsageText(preview)}. ${layout.tile_shape} nominal / actual cell aspect ${layout.actual_cell_aspect.toFixed(3)} (${(layout.relative_aspect_error * 100).toFixed(2)}% deviation); tile fit ${layout.tile_fit_mode === "pad" ? "rotate and pad" : "rotate and crop"}. Target retained ${(layout.target_retained_fraction * 100).toFixed(1)}% (crop ${targetCrop.bounds.x0},${targetCrop.bounds.y0} to ${targetCrop.bounds.x1},${targetCrop.bounds.y1}); tiles average ${(preview.crop_summary.mean_retained_fraction * 100).toFixed(1)}%, worst ${(preview.crop_summary.worst_retained_fraction * 100).toFixed(1)}%. Preview correction: ${preview.render_correction.correction_method}, ${(preview.blend_strength * 100).toFixed(0)}%. Original match correction: ${preview.settings.correction_method}, ${(preview.settings.correction_strength * 100).toFixed(0)}%, ${preview.settings.correction_scope}.${solverText}`;
  replaceElementChildren("previewWarnings");
  const warnings = byId("previewWarnings");
  if (!warnings) return;
  if (preview.warnings.length) {
    preview.warnings.forEach((code) => {
      const item = document.createElement("div");
      item.className = "warning-item";
      item.textContent = warningText[code] || code;
      warnings.append(item);
    });
  } else {
    const item = document.createElement("div");
    item.className = "warning-item ok";
    item.textContent = "No crop, upscaling, grid, or large-output warnings were reported.";
    warnings.append(item);
  }
  const heavilyCropped = preview.cells.filter((cell) => cell.retained_fraction < 0.75);
  if (heavilyCropped.length) {
    const cropDetails = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Heavily cropped tiles (${heavilyCropped.length})`;
    const list = document.createElement("ul");
    heavilyCropped.forEach((cell) => {
      const line = document.createElement("li");
      line.textContent = `${recordName(recordById(cell.source_id) || cell.source_id)}: ${(cell.retained_fraction * 100).toFixed(1)}% retained`;
      list.append(line);
    });
    cropDetails.append(summary, list);
    warnings.append(cropDetails);
  }
  const resources = preview.resources;
  const minimum = Math.max(1024 * 1024, resources.estimated_png_bytes * 0.5);
  const maximum = resources.estimated_png_bytes * 2;
  const memory = resources.strip_rgb_bytes * 5 + 64 * 1024 * 1024;
  const resourceBox = byId("resourceSummary");
  resourceBox.textContent = `Resource estimate: working strip ${formatBytes(resources.strip_rgb_bytes)}; estimated render memory about ${formatBytes(memory)}; PNG size roughly ${formatBytes(minimum)} to ${formatBytes(maximum)} (content-dependent, not a promise). Output filesystems are checked at render time.`;
}

async function startComparison() {
  clearNotice();
  if (state.selectedCandidates.length < 1 || state.selectedCandidates.length > 3) {
    showNotice("Choose one to three target candidates.", "error");
    return;
  }
  state.comparisonRunning = true;
  updateComparisonButton();
  updatePoolControls();
  try {
    const generation = state.generation;
    clearComparison();
    state.generation = generation;
    await state.invalidatePromise;
    if (generation !== state.generation) return;
    const paper = paperSettings();
    if (!(paper.paper_width_inches > 0) || !(paper.paper_height_inches > 0)) {
      showNotice("Enter valid positive paper dimensions.", "error");
      return;
    }
    if (byId("paperPreset").value === "custom" && paper.paper_width_inches !== paper.paper_height_inches) {
      const mismatch = state.selectedCandidates.some((id) => {
        const target = recordById(id);
        return target?.size && (target.size[0] > target.size[1]) !==
          (paper.paper_width_inches > paper.paper_height_inches);
      });
      if (mismatch) {
        showNotice("Custom width and height must match every selected target's orientation. Swap the explicit dimensions or compare candidates with matching orientations.", "error");
        return;
      }
    }
    const selectedIds = [...state.selectedCandidates];
    const settings = {
      candidate_ids: selectedIds,
      ...effectiveComparisonSettings(paper),
    };
    const validationError = validateComparisonSettings(settings, {
      sources: state.inventory.filter((item) => item.success && item.included && item.id).length,
    });
    if (validationError) {
      showNotice(validationError, "error");
      return;
    }
    const started = await post("/api/compare", settings);
    state.comparisonJobId = started.job_id;
    if (generation !== state.generation) {
      await cancelJob(started.job_id);
      await post("/api/invalidate", { reason: "settings changed during comparison startup" });
      return;
    }
    const job = await pollJob(started.job_id, "compare", generation);
    if (!job) return;
    if (job.result.candidate_count > 3 || job.result.completed_candidates !== selectedIds.length) {
      throw new Error("Comparison result did not match the selected candidate count.");
    }
    const candidateSet = new Set(job.result.pool_source_ids);
    if (!selectedIds.every((id) => candidateSet.has(id))) {
      throw new Error("The shared eligible tile pool does not include every selected target.");
    }
    if (job.result.results.some((candidate) => candidate.eligible_source_ids.length !== candidateSet.size
      || candidate.eligible_source_ids.some((id) => !candidateSet.has(id)))) {
      throw new Error("Candidates were not fitted against an identical frozen tile pool.");
    }
    state.comparison = job.result;
    const { candidate_ids: _candidateIds, ...frozenSettings } = settings;
    state.comparisonSettings = frozenSettings;
    renderComparison(job.result);
    showNotice(`Compared ${job.result.completed_candidates} explicit target candidate(s) against one shared pool of ${candidateSet.size} eligible photos.`, "success");
  } catch (error) {
    state.comparisonJobId = null;
    byId("compareProgress").hidden = true;
    showNotice(error.message, "error");
  } finally {
    state.comparisonRunning = false;
    updateComparisonButton();
    updatePoolControls();
  }
}

async function renderPrint() {
  if (!state.preview || state.previewBuilding || state.retouchDirty || state.renderStarting || state.renderJobId || !byId("destinationPath").value.trim()) return;
  clearNotice();
  state.renderStarting = true;
  byId("retouchMethod").disabled = true;
  byId("retouchStrength").disabled = true;
  setDisabled("applyRetouch", true, "Rendering the approved preview.");
  setDisabled("renderButton", true, "Rendering the approved preview.");
  byId("renderResult").textContent = "";
  try {
    const destination = byId("destinationPath").value.trim();
    const started = await post("/api/render", {
      preview_id: state.preview.preview_id,
      destination,
      dpi: state.preview.dimensions.dpi,
      compression_level: Number(byId("compressionLevel").value),
      replace: false,
      approved_preview_id: state.preview.preview_id,
      approve_warnings: byId("approveWarnings").checked,
      approve_grid_mismatch: byId("approveGrid").checked,
    });
    state.renderJobId = started.job_id;
    updatePoolControls();
    const generation = state.generation;
    const job = await pollJob(started.job_id, "render", generation);
    if (!job) return;
    state.renderJobId = null;
    const rendered = job.result;
    byId("renderResult").className = "render-result success";
    byId("renderResult").textContent = `Published ${rendered.width.toLocaleString()} x ${rendered.height.toLocaleString()} px PNG at ${rendered.dpi} DPI, compression level ${rendered.compression_level} (${formatBytes(rendered.png_bytes)}) to ${rendered.destination}.`;
    showNotice("Print PNG rendered successfully. The destination was created without replacing an existing file.", "success");
  } catch (error) {
    state.renderJobId = null;
    byId("renderProgress").hidden = true;
    byId("renderResult").className = "render-result error";
    byId("renderResult").textContent = error.message;
  } finally {
    state.renderStarting = false;
    byId("retouchMethod").disabled = false;
    byId("retouchStrength").disabled = false;
    setDisabled("applyRetouch", false);
    updatePoolControls();
    updateRenderButton();
  }
}

async function applyFixedCrop() {
  const item = state.cropSource;
  if (!item) return;
  const tileAspect = selectedTileAspect();
  if (!tileAspect) return;
  try {
    const result = await post("/api/source/crop", {
      source_id: item.id,
      tile_aspect: tileAspect,
      tile_fit_mode: byId("tileFitMode").value,
      crop_x: state.cropRect.x,
      crop_y: state.cropRect.y,
      crop_width: state.cropRect.width,
      crop_height: state.cropRect.height,
    });
    item.crop_orientation = result.crop_orientation;
    invalidateLocalState("fixed crop changed");
    showNotice(`Fixed crop applied to ${recordName(item)}.`, "success");
    state.cropReview = state.cropReview.filter((reviewItem) => reviewItem.id !== item.id);
    state.cropReviewIndex += 1;
    if (state.cropReview.length) {
      openCropSource(state.cropReview[0]);
    } else {
      updateCropReview();
      byId("cropEditor").close();
    }
  } catch (error) {
    showNotice(error.message, "error");
  }
}

async function setExplicitRotation(quarterTurns) {
  const item = state.cropSource;
  if (!item) return;
  try {
    const result = await post("/api/source/rotation", {
      source_id: item.id,
      quarter_turns: quarterTurns,
    });
    item.crop_orientation = result.crop_orientation;
    const aspect = selectedTileAspect() || 1;
    state.cropRect = centerCropRect(aspect, effectiveSourceRatio(item, aspect));
    updateCropOverlay();
    invalidateLocalState("source rotation changed");
    loadCropThumbnail(item);
  } catch (error) {
    showNotice(error.message, "error");
  }
}

async function resetAutomaticCrop() {
  const item = state.cropSource;
  if (!item) return;
  try {
    const result = await post("/api/source/crop", { source_id: item.id, reset: true });
    item.crop_orientation = result.crop_orientation;
    const aspect = selectedTileAspect() || 1;
    state.cropRect = centerCropRect(aspect, effectiveSourceRatio(item, aspect));
    updateCropOverlay();
    updateCropReview();
    invalidateLocalState("crop reset to automatic");
  } catch (error) {
    showNotice(error.message, "error");
  }
}

function moveCropBy(deltaX, deltaY) {
  const rect = state.cropRect;
  rect.x = Math.min(1 - rect.width, Math.max(0, rect.x + deltaX));
  rect.y = Math.min(1 - rect.height, Math.max(0, rect.y + deltaY));
  updateCropOverlay();
}

function selectUploadFiles(files) {
  state.selectedFiles = files;
  byId("uploadSelection").textContent = files.length
    ? `${files.length} file(s) selected. Drop or choose to replace; up to 1,500 files, 100 MB each.`
    : "Up to 1,500 files; 100 MB per file; 8 GB private session storage.";
  if (files.length) selectPoolSource("files");
  else if (state.selectedSource === "files") selectPoolSource(null);
  updateBuildPoolButton();
}

async function buildSelectedPool() {
  const source = state.selectedSource;
  if (!state.session) return;
  if (source === "photos" && !state.photosAlbum) return;
  if (source === "folder" && !state.root) return;
  if (source === "files" && !state.selectedFiles.length) return;
  if (source === "files" && state.selectedFiles.length > 1500) {
    showNotice("Select no more than 1,500 files for one import.", "error");
    return;
  }
  if (!["folder", "photos", "files"].includes(source) || state.importing) return;

  clearNotice();
  state.importing = true;
  updatePoolControls();
  try {
    if (source === "folder") {
      await importAuthorizedFolder();
    } else if (source === "photos") {
      invalidateLocalState("Photos album import started");
      await state.invalidatePromise;
      const generation = state.generation;
      const started = await post("/api/import-photos-album", {
        album_token: state.photosAlbum.token,
        copy_consent: true,
        include_duplicates: byId("includeDuplicates").checked,
      });
      state.inventory = [];
      state.selectedCandidates = [];
      renderInventory();
      state.importJobId = started.job_id;
      const job = await pollJob(started.job_id, "import", generation);
      if (!job) return;
      state.inventory = job.result.inventory;
      state.selectedCandidates = [];
      state.poolDirty = false;
      renderInventory();
      showNotice(`${job.result.usable_count} usable photographs imported; ${state.inventory.length - job.result.usable_count} file(s) need review.`, "success");
    } else {
      const files = [...state.selectedFiles];
      invalidateLocalState("uploaded pool changed");
      await state.invalidatePromise;
      const { uploaded, failures } = await uploadSelectedFiles(files);
      byId("uploadSelection").textContent = `${uploaded.length} file(s) uploaded; analyzing photographs${failures.length ? `; ${failures.length} upload failure(s)` : ""}.`;
      if (uploaded.length) {
        await runImport({ uploaded_paths: uploaded, include_duplicates: byId("includeDuplicates").checked });
        state.poolDirty = false;
      }
      byId("uploadSelection").textContent = `${uploaded.length} file(s) added; ${failures.length} upload failure(s).`;
      if (failures.length) {
        state.inventory = [...state.inventory, ...failures];
        renderInventory();
        showNotice(`${failures.length} upload(s) failed individually. Successful uploads were still imported.`, "error");
      }
    }
  } catch (error) {
    byId("importProgress").hidden = true;
    showNotice(error.message, "error");
  } finally {
    state.importJobId = null;
    state.importing = false;
    updatePoolControls();
  }
}

function bindEvents() {
  byId("dismissNotice").addEventListener("click", dismissNotice);
  byId("openCropReview").addEventListener("click", () => {
    if (state.cropReview.length) {
      state.cropReviewIndex = 0;
      state.cropReviewTotal = state.cropReview.length;
      openCropSource(state.cropReview[0]);
    }
  });
  byId("applyFixedCrop").addEventListener("click", applyFixedCrop);
  byId("fixedCenterCrop").addEventListener("click", () => {
    const item = state.cropSource;
    if (!item) return;
    const aspect = selectedTileAspect() || 1;
    state.cropRect = centerCropRect(aspect, effectiveSourceRatio(item, aspect));
    updateCropOverlay();
  });
  byId("rotateSource90").addEventListener("click", () => {
    const item = state.cropSource;
    if (!item) return;
    const current = effectiveSourceRotation(item, selectedTileAspect() || 1);
    return setExplicitRotation((current + 1) % 4);
  });
  byId("cropViewport").addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 0.05 : 0.01;
    const movement = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (!movement[event.key]) return;
    event.preventDefault();
    moveCropBy(...movement[event.key]);
  });
  byId("cropOverlay").addEventListener("pointerdown", (event) => {
    if (!state.cropSource) return;
    const rect = byId("cropViewport").getBoundingRect?.() || byId("cropViewport").getBoundingClientRect();
    state.cropDrag = { x: event.clientX, y: event.clientY, rect, crop: { ...state.cropRect } };
    byId("cropOverlay").setPointerCapture(event.pointerId);
  });
  byId("cropOverlay").addEventListener("pointermove", (event) => {
    if (!state.cropDrag) return;
    const drag = state.cropDrag;
    const rect = drag.rect;
    moveCropBy((event.clientX - drag.x) / rect.width, (event.clientY - drag.y) / rect.height);
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  byId("cropOverlay").addEventListener("pointerup", (event) => {
    state.cropDrag = null;
    if (byId("cropOverlay").hasPointerCapture(event.pointerId)) byId("cropOverlay").releasePointerCapture(event.pointerId);
  });
  byId("candidateSearch").addEventListener("input", renderCandidatePicker);
  byId("candidateList").addEventListener("scroll", loadVisibleCandidateThumbnails, { passive: true });
  byId("browsePhotos").addEventListener("click", async () => {
    const session = state.session;
    if (!session) return;
    setDisabled("browsePhotos", true, "Opening the Photos album picker.");
    try {
      const result = await post("/api/choose-photos-album", {});
      if (state.session !== session || !result.album) return;
      state.photosAlbum = result.album;
      byId("photosSelection").textContent = `Selected: ${result.album.name}. Limit: ${result.max_items} album items.`;
      selectPoolSource("photos");
      clearNotice();
    } catch (error) {
      if (state.session === session) showNotice(error.message, "error");
    } finally {
      updatePoolControls();
    }
  });
  byId("browseFolder").addEventListener("click", async () => {
    const session = state.session;
    if (!session) return;
    setDisabled("browseFolder", true, "Opening the folder picker.");
    try {
      const result = await post("/api/choose-folder", {});
      if (state.session !== session) return;
      if (result.path !== null) await authorizeFolderPath(result.path);
    } catch (error) {
      if (state.session === session) showNotice(error.message, "error");
    } finally {
      updatePoolControls();
    }
  });
  byId("fileInput").addEventListener("change", () => {
    selectUploadFiles([...byId("fileInput").files]);
  });
  const dropTarget = byId("dropTarget");
  dropTarget.addEventListener("click", () => byId("fileInput").click());
  dropTarget.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (!state.session || state.importing) return;
    event.dataTransfer.dropEffect = "copy";
    dropTarget.classList.add("drag-active");
  });
  dropTarget.addEventListener("dragleave", () => dropTarget.classList.remove("drag-active"));
  dropTarget.addEventListener("drop", (event) => {
    event.preventDefault();
    dropTarget.classList.remove("drag-active");
    if (!state.session || state.importing) return;
    const items = [...event.dataTransfer.items];
    if (!items.length || items.some((item) => item.kind !== "file" || typeof item.webkitGetAsEntry !== "function")) {
      showNotice("Cannot verify dropped items in this browser. Use the file picker for individual photos.", "error");
      return;
    }
    const entries = items.map((item) => item.webkitGetAsEntry());
    if (entries.some((entry) => !entry || !entry.isFile)) {
      showNotice("Folders cannot be added by dropping. Choose a folder with the folder picker instead.", "error");
      return;
    }
    const files = items.map((item) => item.getAsFile());
    if (files.some((file) => !file)) {
      showNotice("Could not read the dropped files. Try the file picker.", "error");
      return;
    }
    byId("fileInput").value = "";
    selectUploadFiles(files);
    clearNotice();
  });
  byId("buildPool").addEventListener("click", buildSelectedPool);
  byId("includeDuplicates").addEventListener("change", () => {
    state.poolDirty = state.inventory.length > 0;
    updateBuildPoolButton();
    if (state.inventory.length) showNotice("This setting applies to the next tile-pool build.");
  });

  byId("cancelImport").addEventListener("click", () => cancelJob(state.importJobId));
  byId("runComparison").addEventListener("click", startComparison);
  byId("cancelCompare").addEventListener("click", () => cancelJob(state.comparisonJobId));
  byId("finalTarget").addEventListener("change", async () => {
    state.finalTargetId = byId("finalTarget").value;
    updateDimensionReadout();
    await discardPreview();
    setDisabled("makePreview", !state.finalTargetId, "Choose a final target to build a preview.");
    byId("proofHint").textContent = state.finalTargetId
      ? "Build a private preview to review this mosaic before rendering."
      : "Choose a final target to enable the private preview.";
  });
  byId("makePreview").addEventListener("click", buildPreview);
  byId("retouchMethod").addEventListener("change", retouchChanged);
  byId("retouchStrength").addEventListener("input", retouchChanged);
  byId("applyRetouch").addEventListener("click", applyRetouch);
  byId("downloadPreview").addEventListener("click", () => {
    if (!state.previewUrl) return;
    const anchor = document.createElement("a");
    anchor.href = state.previewUrl;
    anchor.download = "photomosaic-preview.png";
    anchor.click();
  });
  byId("renderButton").addEventListener("click", renderPrint);
  byId("cancelRender").addEventListener("click", () => cancelJob(state.renderJobId));
  byId("destinationPath").addEventListener("input", () => {
    updateRenderButton();
  });
  byId("approveWarnings").addEventListener("change", () => {
    updateRenderButton();
  });
  byId("approveGrid").addEventListener("change", () => {
    updateRenderButton();
  });

  byId("paperPreset").addEventListener("change", () => {
    byId("customPaper").hidden = byId("paperPreset").value !== "custom";
    invalidateLocalState("paper settings changed");
    updateDimensionReadout();
  });
  byId("paperUnit").addEventListener("change", () => { invalidateLocalState("paper units changed"); updateDimensionReadout(); });
  const resetCropSettings = async () => {
    const fixedItems = state.inventory.filter((item) => item.crop_orientation?.crop_mode === "fixed");
    await Promise.allSettled(fixedItems.map((item) => post("/api/source/crop", { source_id: item.id, reset: true })));
    fixedItems.forEach((item) => { item.crop_orientation = { ...(item.crop_orientation || {}), crop_mode: "automatic", tile_aspect: null, crop_x: null, crop_y: null, crop_width: null, crop_height: null }; });
    invalidateLocalState("tile shape or fit changed");
    updateCropReview();
  };
  byId("tileShape").addEventListener("change", resetCropSettings);
  byId("tileFitMode").addEventListener("change", resetCropSettings);
  ["paperWidth", "paperHeight", "fitMode", "tileFitMode", "dpi", "tileShape", "cellLimit", "blend", "matchingAlgorithm", "sourceReuseLimit", "sparseCandidateCount", "rankedCandidateWindow", "oklabCandidateWindow", "sparseFallback", "imageMode", "descriptorMode", "correctionMethod", "correctionScope"].forEach((id) => {
    byId(id).addEventListener("input", () => {
      if (id === "blend") byId("blendValue").textContent = Number(byId("blend").value) === 0 ? "Off" : `${byId("blend").value}%`;
      if (id === "imageMode") updateMatchingPresetControls();
      if (id === "matchingAlgorithm") updateMatchingPresetControls();
      invalidateLocalState("mosaic settings changed");
      updateDimensionReadout();
    });
    byId(id).addEventListener("change", () => {
      if (id === "blend") byId("blendValue").textContent = Number(byId("blend").value) === 0 ? "Off" : `${byId("blend").value}%`;
      if (id === "imageMode") updateMatchingPresetControls();
      if (id === "matchingAlgorithm") updateMatchingPresetControls();
      updateDimensionReadout();
    });
  });
  updateMatchingPresetControls();
  updateCorrectionControls();
  byId("endSession").addEventListener("click", async () => {
    if (!state.session) {
      try { await createSession(); } catch (error) { showNotice(error.message, "error"); }
      return;
    }
    try {
      await request(`/api/session/${encodeURIComponent(state.session.session_id)}`, { method: "DELETE" });
      state.session = null;
      state.root = null;
      state.photosAlbum = null;
      state.selectedSource = null;
      state.importing = false;
      byId("photosSelection").textContent = "No Photos album selected.";
      selectUploadFiles([]);
      byId("fileInput").value = "";
      state.uploadNames.clear();
      state.inventory = [];
      state.selectedCandidates = [];
      clearComparison();
      renderInventory();
      byId("authorizedRoot").textContent = "No folder selected.";
      selectPoolSource(null);
      byId("endSession").textContent = "Start a private session";
      setConnected(false, "Session ended");
      showNotice("Session files and private analysis data were deleted.", "success");
    } catch (error) { showNotice(error.message, "error"); }
  });
}

bindEvents();
byId("customPaper").hidden = true;
createSession().catch((error) => {
  setConnected(false, "Cannot connect");
  showNotice(error.message, "error");
});