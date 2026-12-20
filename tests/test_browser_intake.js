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
    this.checked = false;
    this.classList = { add() {}, remove() {} };
  }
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
  `, context);
  context.globalPost = async () => ({});
  return { elements, context, element: (id) => document.getElementById(id),
    evaluate: (code) => vm.runInContext(code, context) };
}

function item(file, isFile = true) {
  return { kind: "file", webkitGetAsEntry: () => ({ isFile }), getAsFile: () => file };
}

test("browse fills the path without authorizing; cancellation and errors preserve it", async () => {
  const app = setup();
  app.evaluate('state.root = {path: "/old"}');
  app.element("folderPath").value = "/old";
  app.context.globalPost = async () => ({ path: null });
  await app.element("browseFolder").emit("click");
  assert.equal(app.element("folderPath").value, "/old");
  assert.equal(app.evaluate("state.root.path"), "/old");
  app.context.globalPost = async () => ({ path: "/new" });
  await app.element("browseFolder").emit("click");
  assert.equal(app.element("folderPath").value, "/new");
  assert.equal(app.evaluate("state.root"), null);
  assert.equal(app.element("scanFolder").disabled, true);
  app.context.globalPost = async () => { throw new Error("Dialog unavailable"); };
  await app.element("browseFolder").emit("click");
  assert.equal(app.element("folderPath").value, "/new");
  assert.match(app.element("notice").textContent, /Dialog unavailable/);
  let authorization;
  app.element("recursiveFolder").checked = false;
  app.context.globalPost = async (url, payload) => {
    authorization = { url, payload };
    return { path: payload.folder, recursive: payload.recursive };
  };
  await app.element("folderForm").emit("submit");
  assert.equal(authorization.url, "/api/authorize-folder");
  assert.equal(authorization.payload.recursive, false);
  assert.equal(app.element("scanFolder").disabled, false);
});

test("drop accepts individual files and rejects directories and unverifiable items", async () => {
  const app = setup();
  const file = { name: "one.jpg", size: 3 };
  const drop = (items) => app.element("dropTarget").emit("drop", { dataTransfer: { items } });
  await drop([item(file)]);
  assert.equal(app.evaluate("state.selectedFiles[0].name"), "one.jpg");
  assert.equal(app.element("uploadAndImport").disabled, false);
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
  await app.element("uploadForm").emit("submit");
  assert.deepEqual(uploads, ["good.jpg", "bad.jpg"]);
  assert.equal(app.context.importPayload.include_duplicates, true);
  assert.equal(app.context.importPayload.uploaded_paths[0], "/private/good.jpg");
  assert.match(app.element("uploadSelection").textContent, /1 file\(s\) uploaded; 2 upload failure/);
  assert.match(app.evaluate("state.inventory[0].error.message"), /Upload failed/);
  assert.match(app.evaluate("state.inventory[1].error.message"), /100 MB/);
  await app.element("dropTarget").emit("drop", { dataTransfer: { items: Array.from({ length: 501 }, () => item(good)) } });
  uploads = [];
  await app.element("uploadForm").emit("submit");
  assert.equal(uploads.length, 0);
  assert.match(app.element("notice").textContent, /no more than 500/);
  app.element("fileInput").files = Array.from({ length: 501 }, () => good);
  await app.element("fileInput").emit("change");
  uploads = [];
  await app.element("uploadForm").emit("submit");
  assert.equal(uploads.length, 0);
  assert.match(app.element("notice").textContent, /no more than 500/);
});