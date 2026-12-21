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
    this.files = [];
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
  replaceChildren(...children) { this.children = children; }
  append(...children) { this.children.push(...children); }
  addEventListener(type, handler) { (this.handlers[type] ||= []).push(handler); }
  async emit(type, extra = {}) {
    for (const handler of this.handlers[type] || []) {
      await handler({ preventDefault() {}, ...extra });
    }
  }
  dispatchEvent(event) { for (const handler of this.handlers[event.type] || []) handler(event); }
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
    Map, Set, Promise, Uint8Array, Number, String, Math, setTimeout: setTimer,
    clearTimeout: (timerId) => timers.delete(timerId),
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
    invalidateLocalState = () => {};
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