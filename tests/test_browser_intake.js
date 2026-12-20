"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class Element {
  constructor() {
    this.handlers = {};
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
  const document = { getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  } };
  const context = vm.createContext({ document, Event: class { constructor(type) { this.type = type; } },
    Map, Set, Promise, Uint8Array, Number, String, Math, setTimeout, clearTimeout });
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
    evaluate: (code) => vm.runInContext(code, context) };
}

function item(file, isFile = true) {
  return { kind: "file", webkitGetAsEntry: () => ({ isFile }), getAsFile: () => file };
}

test("Photos album selection needs consent and imports only the selected token", async () => {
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
  assert.equal(app.element("buildPool").disabled, true);
  await app.element("buildPool").emit("click");
  assert.equal(calls.length, 1);
  app.element("photosConsent").checked = true;
  await app.element("photosConsent").emit("change");
  assert.equal(app.element("buildPool").disabled, false);
  await app.element("buildPool").emit("click");
  assert.equal(calls[1].url, "/api/import-photos-album");
  assert.equal(calls[1].payload.album_token, "album-token");
  assert.equal(calls[1].payload.copy_consent, true);
  assert.match(app.element("notice").textContent, /1 usable/);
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
  assert.match(app.element("notice").textContent, /Dialog unavailable/);
});

test("all source choices are visible and manual folder entry is removed", async () => {
  const app = setup();
  const html = fs.readFileSync(path.join(__dirname, "../photomosaic/static/index.html"), "utf8");
  assert.match(html, /id="folderSource"/);
  assert.match(html, /id="photosSource"/);
  assert.match(html, /id="filesSource"/);
  assert.doesNotMatch(html, /id="(?:folderSource|photosSource|filesSource)"[^>]*hidden/);
  assert.match(html, /id="buildPool"[^>]*>Build tile pool/);
  assert.doesNotMatch(html, /id="folderPath"|id="scanFolder"|id="importPhotos"|id="uploadAndImport"/);
});

test("candidate filename search is case-insensitive and matches substrings", () => {
  const app = setup();
  const matches = app.evaluate(`filterCandidates([
    {display_name: "Beach-Day.JPG"},
    {display_name: "city-night.png"},
  ], "BEACH").map(recordName).join(",")`);
  assert.equal(matches, "Beach-Day.JPG");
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
  assert.match(app.element("notice").textContent, /Folders cannot/);
  assert.equal(app.evaluate("state.selectedFiles[0].name"), "one.jpg");
  await drop([{ kind: "file" }]);
  assert.match(app.element("notice").textContent, /Cannot verify/);
  await drop([item(null)]);
  assert.match(app.element("notice").textContent, /Could not read/);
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
  assert.match(app.element("notice").textContent, /no more than 1,500/);
  app.element("fileInput").files = Array.from({ length: 1501 }, () => good);
  await app.element("fileInput").emit("change");
  uploads = [];
  await app.element("buildPool").emit("click");
  assert.equal(uploads.length, 0);
  assert.match(app.element("notice").textContent, /no more than 1,500/);
});