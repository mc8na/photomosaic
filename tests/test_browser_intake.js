"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class Element {
  constructor() {
    this.handlers = {};
    this.children = [];
    this.open = false;
    this.files = [];
    this.style = {};
    this.value = "";
    this.textContent = "";
    this.disabled = false;
    this.hidden = false;
    this.checked = false;
    this.dataset = {};
    this.attributes = {};
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  replaceChildren(...children) { this.children = children; }
  append(...children) { this.children.push(...children); }
  add(...children) { this.children.push(...children); }
  addEventListener(type, handler) { (this.handlers[type] ||= []).push(handler); }
  async emit(type, extra = {}) {
    for (const handler of this.handlers[type] || []) {
      await handler({ preventDefault() {}, ...extra });
    }
  }
  dispatchEvent(event) { for (const handler of this.handlers[event.type] || []) handler(event); }
  showModal() { this.open = true; }
  close() { this.open = false; }
  click() { this.clicked = true; }
}

function setup() {
  const elements = new Map();
  const timers = new Map();
  let nextTimerId = 1;
  const setTimer = (callback, delay) => {
    const timerId = nextTimerId++;
    timers.set(timerId, { callback, delay });
    return timerId;
  };
  const windowHandlers = {};
  const document = { getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }, addEventListener(type, handler) { (this.handlers[type] ||= []).push(handler); },
  handlers: {} };
  const window = { addEventListener(type, handler) { (windowHandlers[type] ||= []).push(handler); } };
  const context = vm.createContext({ document, window, navigator: { sendBeacon: () => true }, Blob,
    setInterval: () => 0, Event: class { constructor(type) { this.type = type; } },
    Option: class { constructor(text, value) { this.textContent = text; this.value = value; } },
    Map, Set, Promise, Uint8Array, Number, String, Math, setTimeout: setTimer,
    clearTimeout: (timerId) => timers.delete(timerId),
    URL,
    IntersectionObserver: class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } });
  document.createElement = () => new Element();
  const source = fs.readFileSync(path.join(__dirname, "../photomosaic/static/app.js"), "utf8");
  vm.runInContext(source.split("\nbindEvents();")[0], context);
  vm.runInContext(`
    state.session = { token: "token" };
    post = (...args) => globalPost(...args);
    runImport = async (payload) => { importPayload = payload; };
    renderInventory = () => {};
    fileToBase64 = async (file) => file.name;
    bindEvents();
    updatePoolControls();
  `, context);
  context.globalPost = async () => ({});
  return { elements, context, element: (id) => document.getElementById(id),
    windowHandlers,
    evaluate: (code) => vm.runInContext(code, context),
    timer: (timerId) => timers.get(timerId),
    fireTimer: (timerId) => {
      const timer = timers.get(timerId);
      timers.delete(timerId);
      timer?.callback();
    } };
}

test("Fast preview is the browser default and supported shapes are explicit", () => {
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, /value="fast_sparse" selected>Fast preview \(Sparse\)/);
  assert.match(html, /value="exact">Exact/);
  assert.match(html, /value="3:4">3:4 portrait/);
  assert.match(html, /value="4:3">4:3 landscape/);
});

test("Fast Color Rank controls follow image mode and preserve independent windows", async () => {
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, /value="mean_oklab_pca">Fast Color Rank \(OKLab\)/);
  assert.match(html, /id="oklabCandidateWindow"[^>]*min="1" max="256" value="32"/);
  const app = setup();
  app.element("imageMode").value = "full_color";
  app.element("matchingAlgorithm").value = "mean_oklab_pca";
  app.element("oklabCandidateWindow").value = "17";
  app.element("sparseCandidateCount").value = "9";
  await app.element("matchingAlgorithm").emit("change");
  assert.equal(app.element("oklabWindowSetting").hidden, false);
  assert.equal(app.element("oklabCandidateWindow").disabled, false);
  assert.equal(app.element("matchingHelp").textContent, "Fast full-color matching using mean OKLab PCA rank keys. It preserves mean color and brightness but does not preserve tile structure.");
  assert.equal(app.evaluate("effectiveComparisonSettings({}).oklab_candidate_window"), 17);
  assert.equal(app.evaluate("effectiveComparisonSettings({}).sparse_candidate_count"), 9);
  app.element("imageMode").value = "grayscale";
  await app.element("imageMode").emit("input");
  assert.equal(app.element("matchingAlgorithm").value, "fast_sparse");
  assert.equal(app.element("oklabOption").disabled, true);
  assert.equal(app.element("oklabWindowSetting").hidden, true);
  assert.equal(app.element("oklabCandidateWindow").disabled, true);
  assert.match(app.element("matchingHelp").textContent, /Fast approximate matching/);
  app.element("matchingAlgorithm").value = "mean_oklab_pca";
  await app.element("matchingAlgorithm").emit("change");
  assert.equal(app.element("matchingAlgorithm").value, "fast_sparse");
  app.element("imageMode").value = "full_color";
  await app.element("imageMode").emit("change");
  app.element("matchingAlgorithm").value = "mean_oklab_pca";
  await app.element("matchingAlgorithm").emit("change");
  assert.equal(app.element("oklabOption").disabled, false);
  assert.equal(app.element("oklabCandidateWindow").value, "17");
  assert.equal(app.element("sparseCandidateCount").value, "9");
});

test("Fast Color Rank validates mode, window, correction, and known capacity", () => {
  const app = setup();
  app.evaluate(`settings = { matching_algorithm: "mean_oklab_pca", image_mode: "full_color",
    source_reuse_limit: "one", ranked_candidate_window: 32, oklab_candidate_window: 32,
    correction_scope: "matching", correction_strength: 0, blend: 0, cell_limit: null }`);
  assert.equal(app.evaluate("validateComparisonSettings(settings, { sources: 2, cells: 2 })"), "");
  assert.match(app.evaluate("validateComparisonSettings(settings, { sources: 2, cells: 3 })"), /cannot assign 3 cells/);
  assert.equal(app.evaluate('settings.source_reuse_limit = "two"; validateComparisonSettings(settings, { sources: 2, cells: 4 })'), "");
  assert.match(app.evaluate("validateComparisonSettings(settings, { sources: 2, cells: 5 })"), /cannot assign/);
  assert.equal(app.evaluate('settings.source_reuse_limit = "unlimited"; validateComparisonSettings(settings, { sources: 2, cells: 100 })'), "");
  assert.match(app.evaluate('settings.source_reuse_limit = "invalid"; validateComparisonSettings(settings)'), /repeated-source/);
  app.evaluate('settings.source_reuse_limit = "one"');
  for (const value of ["0", "257", "1.5", "NaN"]) {
    assert.match(app.evaluate(`settings.oklab_candidate_window = ${value}; validateComparisonSettings(settings)`), /candidate window/);
  }
  assert.equal(app.evaluate("settings.oklab_candidate_window = 256; validateComparisonSettings(settings)"), "");
  assert.match(app.evaluate('settings.image_mode = "grayscale"; validateComparisonSettings(settings)'), /Full Color/);
  assert.match(app.evaluate('settings.image_mode = "full_color"; settings.blend = .5; settings.correction_strength = .5; validateComparisonSettings(settings)'), /Render only/);
  assert.equal(app.evaluate('settings.correction_scope = "render_only"; validateComparisonSettings(settings)'), "");
});

test("comparison refuses an invalid Fast Color Rank payload before submitting", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (...args) => { calls.push(args); return {}; };
  app.evaluate(`
    state.inventory = [{ id: "p", success: true, included: true }];
    state.selectedCandidates = ["p"];
    paperSettings = () => ({ paper_width_inches: 12, paper_height_inches: 18 });
  `);
  app.element("matchingAlgorithm").value = "mean_oklab_pca";
  app.element("imageMode").value = "grayscale";
  app.element("oklabCandidateWindow").value = "32";
  await app.evaluate("startComparison()");
  assert.equal(calls.length, 0);
  assert.match(app.element("noticeMessage").textContent, /requires Full Color/);
  app.element("imageMode").value = "full_color";
  app.element("oklabCandidateWindow").value = "257";
  await app.evaluate("startComparison()");
  assert.equal(calls.length, 0);
  assert.match(app.element("noticeMessage").textContent, /candidate window/);
});

test("Fast Color Rank freezes the comparison payload for preview and reports heuristic metadata", async () => {
  const app = setup();
  const calls = [];
  app.context.URL = { createObjectURL: () => "blob:preview", revokeObjectURL() {} };
  app.element("retouchMethod").options = [{ disabled: false }, { disabled: false }];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/compare") return { job_id: "comparison" };
    if (url === "/api/preview") return { preview_id: "preview", download_url: "/preview",
      render_correction: { correction_method: "linear_blend", correction_strength: 0 },
      settings: { image_mode: "full_color" }, warnings: [], layout: { mismatch_requires_approval: false } };
    return {};
  };
  app.evaluate(`
    state.inventory = [{ id: "p", success: true, included: true }];
    state.selectedCandidates = ["p"];
    paperSettings = () => ({ paper_width_inches: 12, paper_height_inches: 18, dpi: 300 });
    pollJob = async () => ({ result: { candidate_count: 1, completed_candidates: 1,
      pool_source_ids: ["p"], results: [{ eligible_source_ids: ["p"] }] } });
    renderComparison = () => {};
    request = async () => new Blob();
    renderPreviewDetails = () => {};
  `);
  for (const [id, value] of Object.entries({ matchingAlgorithm: "mean_oklab_pca",
    imageMode: "full_color", oklabCandidateWindow: "7", blend: "0", correctionScope: "matching" })) {
    app.element(id).value = value;
  }
  await app.evaluate("startComparison()");
  const comparison = calls.find((call) => call.url === "/api/compare").payload;
  assert.equal(comparison.matching_algorithm, "mean_oklab_pca");
  assert.equal(comparison.oklab_candidate_window, 7);
  app.evaluate('state.finalTargetId = "p"');
  app.element("oklabCandidateWindow").value = "99";
  await app.evaluate("buildPreview()");
  const preview = calls.find((call) => call.url === "/api/preview").payload;
  assert.equal(preview.matching_algorithm, "mean_oklab_pca");
  assert.equal(preview.oklab_candidate_window, 7);
  assert.match(app.evaluate('matchingDescription({ algorithm: "mean_oklab_pca" })'), /Fast Color Rank/);
  assert.match(app.evaluate('optimalityDescription({ algorithm: "mean_oklab_pca" })'), /heuristic/);
  assert.match(app.evaluate('oklabMatchingDetails({ oklab_candidate_window: 7 })'), /window 7/);
});

test("retouch changes reset approvals and block rendering until the preview is updated", async () => {
  const app = setup();
  const calls = [];
  let finish;
  app.context.URL = { createObjectURL: () => "blob:new", revokeObjectURL() {} };
  app.context.globalPost = (endpoint, payload) => {
    calls.push({ endpoint, payload });
    return new Promise((resolve) => { finish = resolve; });
  };
  app.evaluate(`
    state.comparisonJobId = "compare"; state.finalTargetId = "target";
    state.preview = { preview_id: "old", warnings: ["tile_upscaling"],
      layout: { mismatch_requires_approval: true }, dimensions: { dpi: 300 } };
    state.previewUrl = "blob:old";
    request = async () => new Blob();
    renderPreviewDetails = () => {};
  `);
  app.element("destinationPath").value = "/tmp/out.png";
  app.element("retouchMethod").value = "lab_mean_shift";
  app.element("retouchStrength").value = "60";
  app.element("approveWarnings").checked = true;
  app.element("approveGrid").checked = true;
  await app.element("retouchStrength").emit("input");
  assert.equal(app.element("approveWarnings").checked, false);
  assert.equal(app.element("approveGrid").checked, false);
  assert.equal(app.element("renderButton").disabled, true);
  await app.evaluate("renderPrint()");
  assert.equal(calls.length, 0);
  const updating = app.evaluate("applyRetouch()");
  assert.equal(app.element("retouchMethod").disabled, true);
  assert.equal(calls[0].payload.previous_preview_id, "old");
  assert.equal(calls[0].payload.retouch.correction_method, "lab_mean_shift");
  assert.equal(calls[0].payload.retouch.correction_strength, 0.6);
  await app.evaluate("renderPrint()");
  assert.equal(calls.length, 1);
  finish({ preview_id: "new", download_url: "/new", warnings: ["tile_upscaling"],
    layout: { mismatch_requires_approval: true }, dimensions: { dpi: 300 } });
  await updating;
  assert.equal(app.evaluate("state.preview.preview_id"), "new");
  assert.equal(app.evaluate("state.retouchDirty"), false);
  assert.equal(app.element("renderButton").disabled, true);
  app.element("approveWarnings").checked = true;
  app.element("approveGrid").checked = true;
  await app.element("approveGrid").emit("change");
  assert.equal(app.element("renderButton").disabled, false);
  assert.equal(app.evaluate("state.comparisonJobId"), "compare");
});

test("initial preview initializes retouch controls from effective render correction", async () => {
  const app = setup();
  app.context.URL = { createObjectURL: () => "blob:preview", revokeObjectURL() {} };
  app.element("retouchMethod").options = [{ disabled: false }, { disabled: false }];
  app.evaluate(`
    state.comparisonJobId = "compare"; state.finalTargetId = "target";
    paperSettings = () => ({});
    effectiveComparisonSettings = () => ({});
    request = async () => new Blob();
    renderPreviewDetails = () => {};
  `);
  app.context.globalPost = async () => ({ preview_id: "initial", download_url: "/initial",
    render_correction: { correction_method: "linear_blend", correction_strength: 0.35 },
    settings: { image_mode: "grayscale" }, warnings: [], layout: { mismatch_requires_approval: false } });
  await app.evaluate("buildPreview()");
  assert.equal(app.element("retouchMethod").value, "linear_blend");
  assert.equal(app.element("retouchMethod").options[1].disabled, true);
  assert.equal(app.element("retouchStrength").value, "35");
  assert.equal(app.element("retouchStrengthValue").textContent, "35%");
  assert.equal(app.evaluate("state.retouchDirty"), false);
});

test("failed and stale retouch responses cannot enable rendering", async () => {
  const app = setup();
  let finish;
  app.evaluate(`
    state.comparisonJobId = "compare"; state.finalTargetId = "target";
    state.preview = { preview_id: "old", warnings: [], layout: { mismatch_requires_approval: false } };
  `);
  app.element("retouchMethod").value = "linear_blend";
  app.element("retouchStrength").value = "50";
  app.element("destinationPath").value = "/tmp/out.png";
  app.context.globalPost = async () => { throw new Error("offline"); };
  await app.evaluate("applyRetouch()");
  assert.match(app.element("retouchStatus").textContent, /failed.*Retry/);
  assert.equal(app.element("renderButton").disabled, true);
  assert.equal(app.evaluate("state.preview.preview_id"), "old");
  app.context.globalPost = () => new Promise((resolve) => { finish = resolve; });
  const updating = app.evaluate("applyRetouch()");
  app.evaluate("state.generation += 1; state.preview = null");
  finish({ preview_id: "stale" });
  await updating;
  assert.equal(app.evaluate("state.preview"), null);
  assert.equal(app.element("renderButton").disabled, true);
});

test("Automatic tile shape follows paper output for Fill and target aspect for Keep", () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "target", success: true, included: true, size: [240, 320] }];
    state.selectedCandidates = ["target"];
    paperSettings = () => ({ paper_width_inches: 12, paper_height_inches: 18,
      dpi: 300, fit_mode: "fill_paper" });
  `);
  assert.equal(app.evaluate("effectiveTileShape()"), "2:3");
  app.element("fitMode").value = "keep_target_shape";
  app.evaluate('paperSettings = () => ({ paper_width_inches: 12, paper_height_inches: 18, dpi: 300, fit_mode: "keep_target_shape" })');
  assert.equal(app.evaluate("effectiveTileShape()"), "3:4");

  app.element("fitMode").value = "fill_paper";
  app.evaluate('paperSettings = () => ({ paper_width_inches: 12, paper_height_inches: 9, dpi: 300, fit_mode: "fill_paper" })');
  assert.equal(app.evaluate("effectiveTileShape()"), "4:3");
  app.evaluate('paperSettings = () => ({ paper_width_inches: 13.2, paper_height_inches: 10, dpi: 300, fit_mode: "fill_paper" })');
  assert.equal(app.evaluate("effectiveTileShape()"), "4:3");
});

test("Manual 4:3 remains an override and updates crop review geometry", () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "square", success: true, included: true, size: [100, 100] }];
    state.selectedCandidates = ["square"];
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 10,
      dpi: 300, fit_mode: "fill_paper" });
  `);
  assert.equal(app.evaluate("effectiveTileShape()"), "square");
  app.element("tileShape").value = "4:3";
  assert.equal(app.evaluate("effectiveTileShape()"), "4:3");
  assert.equal(app.evaluate("selectedTileAspect()"), 4 / 3);
  assert.equal(app.evaluate("sourceNeedsCropReview(state.inventory[0])"), true);
  assert.deepEqual(JSON.parse(JSON.stringify(app.evaluate("centerCropRect(4 / 3, 1)"))),
    { x: 0, y: 0.125, width: 1, height: 0.75 });
});

test("3:5 portrait image gets a 3:4 crop box inside the source image", () => {
  const app = setup();
  app.evaluate(`
    byId("tileShape").value = "3:4";
    state.inventory = [{ id: "portrait", success: true, included: true,
      size: [3, 5], crop_orientation: { rotation_mode: "automatic",
      effective_rotation_quarter_turns: 0 } }];
  `);
  assert.equal(app.evaluate("effectiveSourceRatio(state.inventory[0], 3 / 4)"), 3 / 5);
  const rect = app.evaluate("centerCropRect(3 / 4, 3 / 5)");
  assert.equal(rect.x, 0);
  assert.equal(rect.width, 1);
  assert.ok(Math.abs(rect.y - 0.1) < 1e-12);
  assert.ok(Math.abs(rect.height - 0.8) < 1e-12);

  const fixed = app.evaluate(`tileCropRect(3 / 4, 3 / 5, 0.1, 0.9)`);
  assert.equal(fixed.x, 0);
  assert.ok(Math.abs(fixed.y - 0.2) < 1e-12);
  assert.equal(fixed.width, 1);
  assert.ok(Math.abs(fixed.height - 0.8) < 1e-12);

  for (const fixture of [[4 / 3, 3 / 4], [3 / 4, 4 / 3], [16 / 9, 9 / 16], [1, 2]]) {
    const rect = app.evaluate(`tileCropRect(${fixture[0]}, ${fixture[1]}, 0.5, 0.5)`);
    assert.ok(Math.abs(((rect.width / rect.height) * fixture[1]) - fixture[0]) < 1e-12);
    assert.ok(rect.x >= 0 && rect.y >= 0);
    assert.ok(rect.x + rect.width <= 1 + 1e-12);
    assert.ok(rect.y + rect.height <= 1 + 1e-12);
    assert.ok(rect.width === 1 || rect.height === 1);
  }

  const landscape = app.evaluate(`tileCropRect(3 / 4, 2, 1, 0.5)`);
  assert.ok(Math.abs(landscape.width - 3 / 8) < 1e-12);
  assert.equal(landscape.height, 1);
  assert.ok(Math.abs(landscape.x - 0.625) < 1e-12);
  assert.equal(landscape.y, 0);
});

test("crop rotation advances from the displayed automatic orientation and recenters", async () => {
  const app = setup();
  const rotations = [];
  app.evaluate(`
    byId("tileShape").value = "3:4";
    byId("tileFitMode").value = "fill";
    state.cropSource = { id: "landscape", size: [600, 300],
      crop_orientation: { rotation_mode: "automatic", effective_rotation_quarter_turns: 0 } };
    state.cropRect = tileCropRect(3 / 4, 1 / 2, 0.5, 0.9);
    invalidateLocalState = () => {};
    loadCropThumbnail = async () => {};
  `);
  app.context.globalPost = async (endpoint, payload) => {
    assert.equal(endpoint, "/api/source/rotation");
    rotations.push(payload.quarter_turns);
    return { crop_orientation: { rotation_mode: "explicit",
      effective_rotation_quarter_turns: payload.quarter_turns } };
  };
  await app.element("fixedCenterCrop").emit("click");
  assert.ok(Math.abs(app.evaluate("state.cropRect.y") - 1 / 6) < 1e-12);
  assert.equal(rotations.length, 0);
  app.evaluate("moveCropBy(0, 0.1)");
  for (const rotation of [2, 3, 0, 1]) {
    await app.element("rotateSource90").emit("click");
    assert.equal(rotations.at(-1), rotation);
    assert.equal(app.evaluate("state.cropSource.crop_orientation.effective_rotation_quarter_turns"), rotation);
    const expected = app.evaluate("centerCropRect(3 / 4, effectiveSourceRatio(state.cropSource, 3 / 4))");
    assert.deepEqual(JSON.parse(JSON.stringify(app.evaluate("state.cropRect"))),
      JSON.parse(JSON.stringify(expected)));
  }
});

test("reset helpers tolerate missing DOM elements", () => {
  const app = setup();
  assert.doesNotThrow(() => app.evaluate(`replaceElementChildren("missingResetElement", new Option("test", ""))`));
  assert.doesNotThrow(() => app.evaluate(`clearComparison()`));
});

test("crop review uses only Apply, Center, and repeated 90-degree rotation", () => {
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, />Apply<\/button>/);
  assert.match(html, />Center<\/button>/);
  assert.match(html, />Rotate 90° clockwise<\/button>/);
  assert.doesNotMatch(html, /Rotate 180/);
  assert.doesNotMatch(html, /Reset rotation/);
  assert.doesNotMatch(html, /start \/ center \/ end/);
  assert.doesNotMatch(html, /Reset to automatic/);
  assert.doesNotMatch(html, /Skip<\/button>/);

  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "fixed", success: true, included: true, size: [480, 640],
      crop_orientation: { crop_mode: "fixed", effective_rotation_quarter_turns: 0 } }];
  `);
  assert.equal(app.evaluate("sourceNeedsCropReview(state.inventory[0])"), false);
});

test("crop review title keeps original 1-based total", () => {
  const app = setup();
  app.evaluate(`
    state.cropReview = [
      { id: "one", display_name: "First.jpg", success: true, included: true, size: [480, 640] },
      { id: "two", display_name: "Second.jpg", success: true, included: true, size: [480, 640] },
      { id: "three", display_name: "Third.jpg", success: true, included: true, size: [480, 640] }
    ];
    state.cropReviewIndex = 1;
    state.cropReviewTotal = 3;
  `);
  app.evaluate("openCropSource(state.cropReview[1])");
  assert.equal(app.element("cropTitle").textContent,
    "Choose subject area: Second.jpg (2 of 3)");
});

test("source crop review loads an authenticated thumbnail blob", async () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "source-1", display_name: "Photo.jpg", success: true,
      included: true, size: [480, 640] }];
    state.generation = 7;
    byId("tileShape").value = "4:3";
    byId("tileFitMode").value = "fill";
    request = async (url) => { cropThumbnailRequestUrl = url; return new Blob(["png"]); };
  `);
  await app.evaluate("openCropSource(state.inventory[0])");
  assert.equal(app.context.cropThumbnailRequestUrl,
    "/api/thumbnail/source-1?tile_shape=4%3A3&tile_fit_mode=fill");
  assert.equal(app.element("cropEditor").open, true);
  assert.equal(app.element("cropImage").src.startsWith("blob:"), true);
});

test("crop thumbnail swap keeps the existing image until the replacement loads", () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "source-1", display_name: "Photo.jpg", success: true,
      included: true, size: [480, 640] }];
    state.generation = 7;
    state.cropThumbnailUrl = "blob:previous";
    state.cropSource = state.inventory[0];
    byId("tileShape").value = "3:4";
    byId("tileFitMode").value = "fill";
  `);
  const appSource = fs.readFileSync(path.join(__dirname, "../photomosaic/static/app.js"), "utf8");
  const loader = appSource.slice(appSource.indexOf("async function loadCropThumbnail"), appSource.indexOf("function openCropSource"));
  assert.doesNotMatch(loader, /removeAttribute\("src"\)/);
  assert.doesNotMatch(loader, /revokeObjectURL\(state\.cropThumbnailUrl\)/);
});

test("paper warning follows candidates, paper dimensions, fit and final target", async () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [
      { id: "portrait", display_name: "Portrait", success: true, included: true, size: [300, 400] },
      { id: "close", display_name: "Near match", success: true, included: true, size: [301, 400] },
      { id: "paper", display_name: "Paper match", success: true, included: true, size: [200, 300] },
    ];
    state.selectedCandidates = ["portrait", "close", "paper"];
  `);
  app.element("paperPreset").value = "12x18";
  app.element("dpi").value = "300";
  app.element("fitMode").value = "fill_paper";
  await app.element("paperPreset").emit("change");
  assert.match(app.element("paperFitWarning").textContent, /Portrait, Near match/);
  assert.doesNotMatch(app.element("paperFitWarning").textContent, /Paper match/);
  assert.match(app.element("paperFitWarning").textContent, /Fill paper crops the target/);

  app.element("fitMode").value = "keep_target_shape";
  await app.element("fitMode").emit("change");
  assert.match(app.element("paperFitWarning").textContent, /preserves the target ratio and may not fill/);
  app.element("paperPreset").value = "18x24";
  await app.element("paperPreset").emit("change");
  assert.match(app.element("paperFitWarning").textContent, /Paper match/);
  assert.doesNotMatch(app.element("paperFitWarning").textContent, /Portrait|Near match/);

  app.evaluate('state.selectedCandidates = ["portrait", "close"]');
  app.evaluate("renderCandidatePicker()");
  assert.equal(app.element("paperFitWarning").hidden, true);
  app.element("paperPreset").value = "custom";
  app.element("paperWidth").value = "12";
  app.element("paperHeight").value = "18";
  app.element("paperUnit").value = "in";
  await app.element("paperPreset").emit("change");
  assert.equal(app.element("paperFitWarning").hidden, false);
  app.element("paperHeight").value = "16";
  await app.element("paperHeight").emit("input");
  assert.equal(app.element("paperFitWarning").hidden, true);

  app.evaluate('state.selectedCandidates = ["portrait", "paper"]');
  app.element("finalTarget").value = "paper";
  await app.element("finalTarget").emit("change");
  assert.match(app.element("paperFitWarning").textContent, /Paper match/);
  assert.doesNotMatch(app.element("paperFitWarning").textContent, /Portrait/);
  app.element("finalTarget").value = "portrait";
  await app.element("finalTarget").emit("change");
  assert.equal(app.element("paperFitWarning").hidden, true);
});

test("matching help updates with the selected algorithm", async () => {
  const app = setup();
  const descriptions = {
    exact: "Finds the lowest-cost assignment; can take longer on large mosaics.",
    fast_sparse: "Fast approximate matching for iteration; settings are fixed to prioritize speed.",
    greedy_swaps: "Uses greedy matching with swaps; faster, but may miss a lower-cost assignment.",
    greedy: "Builds a quick, simple assignment; may produce a weaker match.",
    sparse: "Searches a limited set of candidates per cell; faster than Exact, with optional fallback.",
  };
  for (const [value, description] of Object.entries(descriptions)) {
    app.element("matchingAlgorithm").value = value;
    await app.element("matchingAlgorithm").emit("change");
    assert.equal(app.element("matchingHelp").textContent, description);
  }
});

test("pagehide sends a close beacon for the current private session", () => {
  const app = setup();
  const calls = [];
  app.evaluate('state.session = { session_id: "session-id", token: "session-token" }');
  app.context.navigator.sendBeacon = (url, body) => { calls.push({ url, body }); return true; };
  app.windowHandlers.pagehide[0]({ persisted: false });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/session/close");
  return calls[0].body.text().then((text) => {
    assert.deepEqual(JSON.parse(text), { session_id: "session-id", token: "session-token" });
  });
});

function item(file, isFile = true) {
  return { kind: "file", webkitGetAsEntry: () => ({ isFile }), getAsFile: () => file };
}

test("Photos album selection imports only the selected token", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/choose-photos-album") return { album: { name: "Trip", token: "album-token" }, max_items: 1500 };
    if (url === "/api/import-photos-album") return { job_id: "import" };
    throw new Error("Unexpected request");
  };
  app.evaluate('pollJob = async () => ({result: {usable_count: 1, inventory: [{success: true}]}})');
  await app.element("browsePhotos").emit("click");
  assert.match(app.element("photosSelection").textContent, /Trip.*1500/);
  assert.equal(app.element("browsePhotos").textContent, "Change Photos album");
  assert.equal(app.element("buildPool").disabled, false);
  await app.element("buildPool").emit("click");
  assert.equal(calls[1].url, "/api/import-photos-album");
  assert.equal(calls[1].payload.album_token, "album-token");
  assert.equal(calls[1].payload.copy_consent, true);
  assert.match(app.element("noticeMessage").textContent, /1 usable/);
  app.context.globalPost = async () => ({ album: null });
  await app.element("browsePhotos").emit("click");
  assert.equal(app.evaluate("state.photosAlbum.name"), "Trip");
});

test("one Build action imports the folder selected through the picker", async () => {
  const app = setup();
  let chosenPath = null;
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/choose-folder") return { path: chosenPath };
    if (url === "/api/authorize-folder") return { path: payload.folder, recursive: payload.recursive };
    throw new Error("Unexpected request");
  };
  await app.element("browseFolder").emit("click");
  assert.equal(app.evaluate("state.root"), null);
  chosenPath = "/new";
  await app.element("browseFolder").emit("click");
  assert.deepEqual(calls.map((call) => call.url), ["/api/choose-folder", "/api/choose-folder", "/api/authorize-folder"]);
  assert.equal(app.evaluate("state.root.path"), "/new");
  assert.match(app.element("authorizedRoot").textContent, /Selected: \/new/);
  assert.equal(app.element("browseFolder").textContent, "Change folder");
  app.element("includeDuplicates").checked = true;
  await app.element("buildPool").emit("click");
  assert.equal(app.context.importPayload.paths[0], "/new");
  assert.equal(app.context.importPayload.include_duplicates, true);
  app.context.globalPost = async () => { throw new Error("Dialog unavailable"); };
  await app.element("browseFolder").emit("click");
  assert.match(app.element("noticeMessage").textContent, /Dialog unavailable/);
});

test("source guidance is visible and manual folder entry is removed", async () => {
  const app = setup();
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, /id="folderSource"/);
  assert.match(html, /recommendation-badge">Recommended/);
  assert.match(html, /id="photosSource"/);
  assert.doesNotMatch(html, /photosConsent|Temporarily copies album originals|macOS only/);
  assert.match(html, /id="filesSource"/);
  assert.doesNotMatch(html, /id="(?:folderSource|photosSource|filesSource)"[^>]*hidden/);
  assert.match(html, /id="buildPool"[^>]*>Build tile pool/);
  assert.doesNotMatch(html, /id="folderPath"|id="scanFolder"|id="importPhotos"|id="uploadAndImport"/);
});

test("Photos album route is hidden when the server is not on macOS", async () => {
  const app = setup();
  app.context.globalPost = async () => ({
    session_id: "session-id",
    token: "session-token",
    platform: "linux",
  });
  await app.evaluate("createSession()");
  assert.equal(app.element("photosSource").hidden, true);

  app.context.globalPost = async () => ({
    session_id: "session-id",
    token: "session-token",
    platform: "darwin",
  });
  await app.evaluate("createSession()");
  assert.equal(app.element("photosSource").hidden, false);
});

test("candidate filename search is case-insensitive and matches substrings", () => {
  const app = setup();
  const matches = app.evaluate(`filterCandidates([
    {display_name: "Beach-Day.JPG"},
    {display_name: "city-night.png"},
  ], "BEACH").map(recordName).join(",")`);
  assert.equal(matches, "Beach-Day.JPG");
});

test("candidate search stays disabled until the pool has eligible photos", () => {
  const app = setup();
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, /id="candidateSearch"[^>]*disabled/);
  app.evaluate("renderCandidatePicker()");
  assert.equal(app.element("candidateSearch").disabled, true);
  app.evaluate(`state.inventory = [{
    id: "photo-1", display_name: "photo.png", success: true, included: true, size: [32, 24]
  }]; renderCandidatePicker()`);
  assert.equal(app.element("candidateSearch").disabled, false);
});

test("drop accepts individual files and rejects directories and unverifiable items", async () => {
  const app = setup();
  const file = { name: "one.jpg", size: 3 };
  const drop = (items) => app.element("dropTarget").emit("drop", { dataTransfer: { items } });
  await drop([item(file)]);
  assert.equal(app.evaluate("state.selectedFiles[0].name"), "one.jpg");
  assert.match(app.element("uploadSelection").textContent, /Drop or choose to replace/);
  assert.equal(app.element("buildPool").disabled, false);
  await drop([item(file), item(null, false)]);
  assert.match(app.element("noticeMessage").textContent, /Folders cannot/);
  assert.equal(app.evaluate("state.selectedFiles[0].name"), "one.jpg");
  await drop([{ kind: "file" }]);
  assert.match(app.element("noticeMessage").textContent, /Cannot verify/);
  await drop([item(null)]);
  assert.match(app.element("noticeMessage").textContent, /Could not read/);
  await app.element("dropTarget").emit("click");
  assert.equal(app.element("fileInput").clicked, true);
});

test("dropped and selected files share limits, duplicate settings and per-file errors", async () => {
  const app = setup();
  const large = { name: "large.jpg", size: 100 * 1024 * 1024 + 1 };
  const good = { name: "good.jpg", size: 3 };
  const bad = { name: "bad.jpg", size: 2 };
  let uploads = [];
  app.context.globalPost = async (url, payload) => {
    assert.equal(url, "/api/upload");
    uploads.push(payload.files[0].name);
    if (payload.files[0].name === "bad.jpg") throw new Error("Upload failed");
    return { uploaded: [{ path: "/private/good.jpg" }] };
  };
  await app.element("dropTarget").emit("drop", { dataTransfer: { items: [item(good), item(bad), item(large)] } });
  app.element("includeDuplicates").checked = true;
  await app.element("buildPool").emit("click");
  assert.deepEqual(uploads, ["good.jpg", "bad.jpg"]);
  assert.equal(app.context.importPayload.include_duplicates, true);
  assert.equal(app.context.importPayload.uploaded_paths[0], "/private/good.jpg");
  assert.match(app.element("uploadSelection").textContent, /1 file\(s\) added; 2 upload failure/);
  assert.match(app.evaluate("state.inventory[0].error.message"), /Upload failed/);
  assert.match(app.evaluate("state.inventory[1].error.message"), /100 MB/);
  await app.element("dropTarget").emit("drop", { dataTransfer: { items: Array.from({ length: 1501 }, () => item(good)) } });
  uploads = [];
  await app.element("buildPool").emit("click");
  assert.equal(uploads.length, 0);
  assert.match(app.element("noticeMessage").textContent, /no more than 1,500/);
  app.element("fileInput").files = Array.from({ length: 1501 }, () => good);
  await app.element("fileInput").emit("change");
  uploads = [];
  await app.element("buildPool").emit("click");
  assert.equal(uploads.length, 0);
  assert.match(app.element("noticeMessage").textContent, /no more than 1,500/);
});

test("notices auto-dismiss by type and can be dismissed early", async () => {
  const app = setup();
  app.evaluate('showNotice("Imported", "success")');
  let timerId = app.evaluate("state.noticeTimer");
  assert.equal(app.timer(timerId).delay, 4500);
  app.fireTimer(timerId);
  assert.equal(app.element("notice").hidden, true);

  app.evaluate('showNotice("Check this setting")');
  timerId = app.evaluate("state.noticeTimer");
  assert.equal(app.timer(timerId).delay, 4500);
  app.evaluate('showNotice("Upload failed", "error")');
  const errorTimerId = app.evaluate("state.noticeTimer");
  assert.equal(app.timer(timerId), undefined);
  assert.equal(app.timer(errorTimerId).delay, 10000);
  assert.equal(app.element("notice").attributes.role, "alert");
  await app.element("dismissNotice").emit("click");
  assert.equal(app.element("notice").hidden, true);
  assert.equal(app.timer(errorTimerId), undefined);
});

test("comparison progress scrolls into view when it appears", async () => {
  const app = setup();
  let scrollOptions;
  let visibleWhenScrolled = false;
  app.element("compareProgress").scrollIntoView = (options) => {
    scrollOptions = options;
    visibleWhenScrolled = !app.element("compareProgress").hidden;
  };
  app.evaluate('request = async () => ({ status: "complete", total: 1, completed: 1 })');

  await app.evaluate('pollJob("comparison", "compare", state.generation)');

  assert.equal(scrollOptions.behavior, "smooth");
  assert.equal(scrollOptions.block, "center");
  assert.equal(visibleWhenScrolled, true);
});

test("compare button stays disabled while a comparison is pending", async () => {
  const app = setup();
  let finishComparison;
  app.context.comparisonCompletion = new Promise((resolve) => { finishComparison = resolve; });
  app.context.globalPost = async () => ({ job_id: "comparison" });
  app.evaluate(`
    state.inventory = [{ id: "photo-1", success: true, included: true }];
    state.selectedCandidates = ["photo-1"];
    clearComparison = () => {};
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 8 });
    renderComparison = () => {};
    pollJob = async () => comparisonCompletion;
    updateComparisonButton();
  `);

  const running = app.evaluate("startComparison()");
  assert.equal(app.element("runComparison").disabled, true);
  app.evaluate("renderCandidatePicker()");
  assert.equal(app.element("runComparison").disabled, true);
  finishComparison({ result: {
    candidate_count: 1,
    completed_candidates: 1,
    pool_source_ids: ["photo-1"],
    results: [{ eligible_source_ids: ["photo-1"] }],
  } });
  await running;

  assert.equal(app.element("runComparison").disabled, false);
  assert.equal(app.evaluate("state.comparisonRunning"), false);
});

test("Stage 9 UI maps Fast Approximate and sends effective settings", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/compare") return { job_id: "comparison" };
    return {};
  };
  app.evaluate(`
    state.inventory = [{ id: "photo-1", success: true, included: true }];
    state.selectedCandidates = ["photo-1"];
    clearComparison = () => {};
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 8 });
    renderComparison = () => {};
    pollJob = async () => ({ result: {
      candidate_count: 1,
      completed_candidates: 1,
      pool_source_ids: ["photo-1"],
      results: [{ eligible_source_ids: ["photo-1"], solver_metadata: { algorithm: "greedy_swaps" } }],
    } });
  `);
  app.element("tileShape").value = "square";
  app.element("blend").value = "35";
  app.element("matchingAlgorithm").value = "greedy_swaps";
  app.element("sourceReuseLimit").value = "three";
  app.element("imageMode").value = "grayscale";
  app.element("descriptorMode").value = "multiscale";
  app.element("correctionMethod").value = "linear_blend";
  app.element("correctionScope").value = "render_only";
  app.element("dpi").value = "300";
  app.element("fitMode").value = "fill_paper";
  app.element("tileFitMode").value = "fill";

  await app.evaluate("startComparison()");

  assert.equal(calls.length, 1);
  assert.equal(calls[0].payload.matching_algorithm, "greedy_swaps");
  assert.equal(calls[0].payload.source_reuse_limit, "three");
  assert.equal(calls[0].payload.image_mode, "grayscale");
  assert.equal(calls[0].payload.descriptor_mode, "multiscale");
  assert.equal(calls[0].payload.correction_method, "linear_blend");
  assert.equal(calls[0].payload.correction_scope, "render_only");
  assert.equal(calls[0].payload.correction_strength, 0.35);
  assert.equal(calls[0].payload.blend, 0.35);
});

test("Fast preview preset locks its effective Sparse settings in the existing matcher", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    return { job_id: "comparison" };
  };
  app.evaluate(`
    state.inventory = [{ id: "photo-1", success: true, included: true }];
    state.selectedCandidates = ["photo-1"];
    clearComparison = () => {};
    paperSettings = () => ({ paper_width_inches: 24, paper_height_inches: 36, dpi: 300, fit_mode: "fill_paper", tile_fit_mode: "fill" });
    renderComparison = () => {};
    pollJob = async () => ({ result: {
      candidate_count: 1, completed_candidates: 1,
      pool_source_ids: ["photo-1"],
      results: [{ eligible_source_ids: ["photo-1"] }],
    } });
  `);
  app.element("matchingAlgorithm").value = "fast_sparse";
  app.element("sourceReuseLimit").value = "three";
  app.element("sparseCandidateCount").value = "9";
  app.element("sparseFallback").value = "greedy_swaps";
  app.element("descriptorMode").value = "multiscale";
  app.element("blend").value = "45";

  app.evaluate("updateMatchingPresetControls()");
  const settings = app.evaluate(`effectiveComparisonSettings({
    paper_width_inches: 24, paper_height_inches: 36, dpi: 300,
    fit_mode: "fill_paper", tile_fit_mode: "fill",
  })`);

  assert.equal(settings.matching_preset, "fast_sparse");
  assert.equal(settings.matching_algorithm, "sparse");
  assert.equal(settings.source_reuse_limit, "one");
  assert.equal(settings.sparse_candidate_count, 30);
  assert.equal(settings.sparse_fallback, "none");
  assert.equal(settings.descriptor_mode, "4x4");
  assert.equal(settings.correction_strength, 0);
  assert.equal(settings.blend, 0);
  for (const id of ["sourceReuseLimit", "sparseCandidateCount", "sparseFallback", "descriptorMode", "blend"]) {
    assert.equal(app.element(id).disabled, true);
  }
  assert.equal(app.evaluate('matchingDescription({ algorithm: "sparse", matching_preset: "fast_sparse" })'), "Fast preview (Sparse)");
  const sparseDetails = app.evaluate(`sparseMatchingDetails({
    candidate_count: 30, attempted_k: [30], max_k: 256,
    edge_count: 300, edge_budget: 100000,
    sparse_expansion_budget_applies: true,
    expansion_time_limit_seconds: 30,
    sparse_solver_budget_applies: true,
    solver_time_limit_seconds: 30,
  })`);
  assert.match(sparseDetails, /K 30 \(30\), max 256/);
  assert.match(sparseDetails, /300\/100000 retained edges/);
  assert.doesNotMatch(sparseDetails, /not applied with unlimited reuse/);
  assert.match(sparseDetails, /not hard timeouts/);
  assert.equal(app.evaluate('optimalityDescription({ optimality_scope: "retained_sparse_graph" })'), "approximate over retained graph");
  assert.equal(app.evaluate('optimalityDescription({ optimality_scope: "global_exact_assignment" })'), "global Exact optimum");
  assert.equal(app.evaluate('optimalityDescription({ optimality_scope: "heuristic_assignment" })'), "heuristic assignment");
  await app.evaluate("startComparison()");
  const request = calls.find((call) => call.url === "/api/compare").payload;
  assert.equal(request.matching_preset, "fast_sparse");
  assert.equal(request.matching_algorithm, "sparse");
  assert.equal(request.sparse_candidate_count, 30);
  assert.equal(request.sparse_fallback, "none");
  assert.equal(request.source_reuse_limit, "one");
  assert.equal(request.descriptor_mode, "4x4");
  assert.equal(request.correction_strength, 0);

  app.element("matchingAlgorithm").value = "sparse";
  app.evaluate("updateMatchingPresetControls()");
  assert.equal(app.element("sparseCandidateCount").disabled, false);
  assert.equal(app.element("sourceReuseLimit").value, "three");
  assert.equal(app.element("sparseCandidateCount").value, "9");
  assert.equal(app.element("sparseFallback").value, "greedy_swaps");
  assert.equal(app.element("descriptorMode").value, "multiscale");
  assert.equal(app.element("blend").value, "45");
  assert.equal(app.evaluate('effectiveComparisonSettings({}).matching_preset'), null);
});

test("a matching setting change clears old comparison and preview before comparing the same pool", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/compare") return { job_id: "new-comparison" };
    if (url === "/api/invalidate") return { status: "invalidated" };
    throw new Error(`Unexpected request: ${url}`);
  };
  app.evaluate(`
    state.inventory = [
      { id: "photo-1", success: true, included: true },
      { id: "photo-2", success: true, included: true },
    ];
    state.selectedCandidates = ["photo-1"];
    state.comparison = { old: true };
    state.comparisonJobId = "old-comparison";
    state.preview = { preview_id: "old-preview" };
    state.finalTargetId = "photo-1";
    byId("previewResult").hidden = false;
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 8 });
    renderComparison = () => {};
    pollJob = async () => ({ result: {
      candidate_count: 1,
      completed_candidates: 1,
      pool_source_ids: ["photo-1", "photo-2"],
      results: [{ eligible_source_ids: ["photo-1", "photo-2"] }],
    } });
  `);

  app.element("matchingAlgorithm").value = "greedy_swaps";
  await app.element("matchingAlgorithm").emit("input");
  assert.equal(app.evaluate("state.comparison"), null);
  assert.equal(app.evaluate("state.preview"), null);
  assert.equal(app.element("previewResult").hidden, true);
  app.fireTimer(app.evaluate("state.invalidateTimer"));
  await app.evaluate("state.invalidatePromise");
  await app.evaluate("startComparison()");

  assert.ok(calls.some((call) => call.url === "/api/invalidate"));
  const comparison = calls.find((call) => call.url === "/api/compare");
  assert.deepEqual(Array.from(comparison.payload.candidate_ids), ["photo-1"]);
  assert.equal(comparison.payload.matching_algorithm, "greedy_swaps");
  assert.deepEqual(calls.filter((call) => call.url === "/api/import"), []);
  assert.deepEqual(Array.from(app.evaluate("state.selectedCandidates")), ["photo-1"]);
});

test("grayscale disables unsupported Lab correction and restores it in full color", async () => {
  const app = setup();
  app.element("correctionMethod").value = "lab_mean_shift";
  app.element("imageMode").value = "grayscale";
  await app.element("imageMode").emit("change");
  assert.equal(app.element("correctionMethod").disabled, true);
  assert.equal(app.element("correctionMethod").value, "linear_blend");

  app.element("imageMode").value = "full_color";
  await app.element("imageMode").emit("change");
  assert.equal(app.element("correctionMethod").disabled, false);
});

test("comparison copy reports approximate matching and distinct photos versus cell occurrences", () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "photo-1", display_name: "One.png", success: true, included: true }];
    renderComparison({
      results: [{
        target_id: "photo-1",
        layout: {
          width: 30, height: 10, columns: 3, rows: 1, assigned_cells: 3,
          distinct_sources_used: 2, used_photos: 2, eligible_photos: 4,
          repeated_source_counts: [["photo-1", 2]], tile_shape: "square",
          actual_cell_aspect: 1, relative_aspect_error: 0,
          target_retained_fraction: 1,
        },
        assigned_cells: 3,
        distinct_sources_used: 2,
        assigned_source_ids: ["photo-1", "photo-2"],
        repeated_source_counts: [["photo-1", 2]],
        eligible_source_ids: ["photo-1", "photo-2", "photo-3", "photo-4"],
        mean_assignment_error: 0.2, rmse: 1, relative_match_score: 99,
        solver_metadata: {
          algorithm: "greedy_swaps", image_mode: "full_color", descriptor_mode: "4x4",
          correction_method: "linear_blend", correction_scope: "matching",
          reuse_limit: "two",
        },
      }],
      rmse_warning_state: "provisional", rmse_warning_threshold: 20,
    });
  `);
  const [heading, grid] = app.element("comparisonResults").children;
  assert.equal(heading.textContent, "Comparison results");
  assert.match(grid.children[0].children[1].textContent,
    /2 distinct source photo\(s\) used across 3 cell occurrences; repeated: One\.png x2/);
  assert.match(grid.children[0].children[3].textContent, /Fast approximate/);
  assert.doesNotMatch(heading.textContent + grid.children[0].children[3].textContent, /Exact/);
});

test("compare button is re-enabled after a cancelled comparison", async () => {
  const app = setup();
  app.evaluate(`
    state.inventory = [{ id: "photo-1", success: true, included: true }];
    state.selectedCandidates = ["photo-1"];
    clearComparison = () => {};
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 8 });
    pollJob = async () => { throw new Error("Comparison was cancelled."); };
    updateComparisonButton();
  `);

  await app.evaluate("startComparison()");

  assert.equal(app.element("runComparison").disabled, false);
  assert.equal(app.evaluate("state.comparisonRunning"), false);
});

test("successful comparison retains its job id for preview", async () => {
  const app = setup();
  const calls = [];
  app.context.globalPost = async (url, payload) => {
    calls.push({ url, payload });
    if (url === "/api/compare") return { job_id: "comparison-1" };
    throw new Error(`Unexpected request: ${url}`);
  };
  app.evaluate(`
    state.inventory = [{ id: "photo-1", success: true, included: true }];
    state.selectedCandidates = ["photo-1"];
    renderComparison = () => {};
    paperSettings = () => ({ paper_width_inches: 10, paper_height_inches: 8 });
    pollJob = async () => ({ result: {
      candidate_count: 1,
      completed_candidates: 1,
      pool_source_ids: ["photo-1"],
      results: [{ eligible_source_ids: ["photo-1"] }],
    } });
  `);

  await app.evaluate("startComparison()");

  assert.equal(app.evaluate("state.comparisonJobId"), "comparison-1");
  assert.equal(app.evaluate("state.comparisonRunning"), false);
  assert.equal(calls[0].url, "/api/compare");
});