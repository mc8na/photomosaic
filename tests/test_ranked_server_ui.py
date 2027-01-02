import base64
import io
import json
import re
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photomosaic.server import (
    BackendError,
    LocalAppBackend,
    MAX_RANKED_CANDIDATE_WINDOW,
    _require_integer,
    _solver_metadata,
    _validate_ranked_comparison,
    create_server,
)


ROOT = Path(__file__).resolve().parents[1]


def solver(algorithm, **overrides):
    values = {
        "matching_algorithm": algorithm,
        "algorithm_version": 1,
        "cost_version": 1,
        "descriptor_version": 1,
        "sparse_fallback_used": None,
        "sparse_fallback_policy": None,
        "sparse_candidate_count": None,
        "sparse_final_k": None,
        "sparse_attempted_k": (),
        "sparse_edge_count": 0,
        "sparse_max_k": None,
        "sparse_edge_budget": None,
        "sparse_expansion_time_limit_seconds": None,
        "sparse_solver_time_limit_seconds": None,
        "swap_count": 0,
        "image_mode": "grayscale" if algorithm == "ranked_grayscale" else "full_color",
        "descriptor_mode": "4x4",
        "correction_method": "linear_blend",
        "correction_scope": "matching",
        "correction_version": 1,
        "blend_strength": 0.0,
        "source_reuse_limit": "one",
        "cell_assignments": (),
        "repeated_source_counts": (),
        "optimality_scope": "heuristic_ranked_assignment",
        "ranked_candidate_window": 7,
        "ranked_candidate_count": 7,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class RankedServerUITests(unittest.TestCase):
    def test_candidate_window_is_an_authoritatively_bounded_integer(self):
        self.assertEqual(_require_integer({}, "ranked_candidate_window", 32, 1,
                                          MAX_RANKED_CANDIDATE_WINDOW), 32)
        for value in (True, 1.0, 0, MAX_RANKED_CANDIDATE_WINDOW + 1):
            with self.subTest(value=value), self.assertRaises(BackendError):
                _require_integer({"ranked_candidate_window": value},
                                 "ranked_candidate_window", 32, 1,
                                 MAX_RANKED_CANDIDATE_WINDOW)

    def test_ranked_mode_enforces_grayscale_descriptor_blend_and_capacity(self):
        _validate_ranked_comparison("ranked_grayscale", "grayscale", "4x4", 0.0,
                                    "one", 32)
        for kwargs, message in (
            ({"image_mode": "full_color"}, "image_mode"),
            ({"descriptor_mode": "multiscale"}, "descriptor_mode"),
            ({"correction_strength": 0.1}, "correction_strength"),
            ({"source_count": 2, "cell_count": 3}, "capacity"),
        ):
            arguments = {
                "matching_algorithm": "ranked_grayscale",
                "image_mode": "grayscale",
                "descriptor_mode": "4x4",
                "correction_strength": 0.0,
                "source_reuse_limit": "one",
                "ranked_candidate_window": 32,
            }
            arguments.update(kwargs)
            with self.subTest(message=message), self.assertRaisesRegex(BackendError, message):
                _validate_ranked_comparison(**arguments)

    def test_preview_freezes_and_validates_candidate_window(self):
        backend = object.__new__(LocalAppBackend)
        session = SimpleNamespace(
            jobs={
                "comparison": {
                    "status": "complete",
                    "result": {"results": [{"target_id": "target"}]},
                    "pool_generation": 1,
                    "comparison_generation": 2,
                    "settings": {"ranked_candidate_window": 32},
                },
            },
            pool_generation=1,
            comparison_generation=2,
        )
        base_payload = {"comparison_job_id": "comparison", "target_id": "target"}
        for value, message in ((True, "integer"), (0, "must be 1"), (33, "differ")):
            with self.subTest(value=value), self.assertRaisesRegex(BackendError, message):
                backend.create_preview(
                    session, {**base_payload, "ranked_candidate_window": value}
                )

    def test_solver_metadata_uses_ranked_scope_without_changing_other_algorithms(self):
        regular = _solver_metadata(solver("exact"))
        self.assertEqual(regular["optimality_scope"], "global_exact_assignment")
        self.assertNotIn("ranked_candidate_window", regular)

        ranked = _solver_metadata(solver("ranked_grayscale"))
        self.assertEqual(ranked["optimality_scope"], "heuristic_ranked_assignment")
        self.assertEqual(ranked["ranked_candidate_window"], 7)
        self.assertEqual(ranked["ranked_candidate_count"], 7)

    def test_ranked_grayscale_comparison_preview_and_frozen_window_over_http(self):
        storage_temp = tempfile.TemporaryDirectory()
        self.addCleanup(storage_temp.cleanup)
        storage = Path(storage_temp.name)
        server, backend = create_server("127.0.0.1", 0, storage)
        base = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None, token=None):
            headers = {"Host": f"127.0.0.1:{server.server_port}"}
            if token:
                headers["X-Session-Token"] = token
            data = json.dumps(payload).encode() if payload is not None else None
            if data is not None:
                headers["Content-Type"] = "application/json"
            req = Request(base + path, data=data, headers=headers, method=method)
            try:
                with urlopen(req, timeout=10) as response:
                    return response.status, json.loads(response.read())
            except HTTPError as exc:
                return exc.code, json.loads(exc.read())

        try:
            status, session = request("POST", "/api/session", {})
            self.assertEqual(status, 201)
            token = session["token"]
            files = []
            for name, color in (("target.png", (20, 40, 80)), ("tile.png", (210, 170, 35))):
                image = Image.new("RGB", (8, 8), color)
                output = io.BytesIO()
                image.save(output, format="PNG")
                files.append({"name": name, "data": base64.b64encode(output.getvalue()).decode()})
            status, upload = request("POST", "/api/upload", {"files": files}, token)
            self.assertEqual(status, 200)
            status, started = request("POST", "/api/import", {
                "uploaded_paths": [item["path"] for item in upload["uploaded"]],
                "include_duplicates": True,
            }, token)
            self.assertEqual(status, 202)
            for _ in range(300):
                status, imported = request("GET", "/api/status/import", token=token)
                if imported["status"] in ("complete", "failed", "cancelled"):
                    break
                time.sleep(0.01)
            self.assertEqual(imported["status"], "complete", imported.get("error"))
            candidates = [item["id"] for item in imported["result"]["inventory"] if item["included"]]

            compare_settings = {
                "candidate_ids": [candidates[0]],
                "width": 8,
                "height": 8,
                "tile_shape": "square",
                "cell_limit": 1,
                "matching_algorithm": "ranked_grayscale",
                "image_mode": "grayscale",
                "descriptor_mode": "4x4",
                "ranked_candidate_window": 2,
                "source_reuse_limit": "one",
                "correction_strength": 0.0,
            }
            invalid_settings = (
                ({"ranked_candidate_window": True}, "integer"),
                ({"ranked_candidate_window": 0}, "must be 1"),
                ({"image_mode": "full_color"}, "image_mode"),
                ({"descriptor_mode": "multiscale"}, "descriptor_mode"),
                ({"correction_strength": 0.1}, "correction_strength"),
            )
            for override, error in invalid_settings:
                status, rejected = request("POST", "/api/compare", {
                    **compare_settings, **override,
                }, token)
                self.assertEqual(status, 400)
                self.assertIn(error, rejected["error"])
            status, rejected = request("POST", "/api/compare", {
                **compare_settings,
                "matching_algorithm": "exact",
                "ranked_candidate_window": 257,
            }, token)
            self.assertEqual(status, 400)
            self.assertIn("256", rejected["error"])

            status, started = request("POST", "/api/compare", compare_settings, token)
            self.assertEqual(status, 202)
            for _ in range(300):
                status, compared = request("GET", f"/api/status/{started['job_id']}", token=token)
                if compared["status"] in ("complete", "failed", "cancelled"):
                    break
                time.sleep(0.01)
            self.assertEqual(compared["status"], "complete", compared.get("error"))
            result = compared["result"]["results"][0]
            self.assertEqual(result["solver_metadata"]["algorithm"], "ranked_grayscale")
            self.assertEqual(result["solver_metadata"]["ranked_candidate_window"], 2)
            self.assertEqual(result["solver_metadata"]["optimality_scope"],
                             result["frozen_handoff"]["solver_metadata"]["optimality_scope"])

            preview_settings = {
                key: value for key, value in compare_settings.items()
                if key != "candidate_ids"
            }
            preview_payload = {
                **preview_settings,
                "comparison_job_id": started["job_id"],
                "target_id": candidates[0],
                "dpi": 300,
            }
            status, mismatch = request("POST", "/api/preview", {
                **preview_payload, "ranked_candidate_window": 1,
            }, token)
            self.assertEqual(status, 400)
            self.assertIn("differ", mismatch["error"])
            status, preview = request("POST", "/api/preview", preview_payload, token)
            self.assertEqual(status, 200, preview)
            self.assertEqual(preview["solver_metadata"]["ranked_candidate_window"], 2)
            self.assertEqual(preview["settings"]["ranked_candidate_window"], 2)
        finally:
            backend.cleanup()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            storage_temp.cleanup()

    def test_browser_exposes_only_compatible_ranked_mode_and_normalizes_inactive_window(self):
        html = (ROOT / "photomosaic/static/index.html").read_text()
        script = (ROOT / "photomosaic/static/app.js").read_text()
        self.assertRegex(
            html,
            r'<option id="rankedGrayscaleOption" value="ranked_grayscale" disabled>'
            r'Ranked Structure \(Grayscale\)</option>',
        )
        self.assertIn(
            "Fast grayscale matching that preserves spatial structure. "
            "Uses a small rank window instead of comparing every source with every cell.",
            script,
        )
        self.assertIn(
            'byId("rankedGrayscaleOption").disabled = byId("imageMode").value !== "grayscale";',
            script,
        )
        self.assertIn('byId("imageMode").disabled = ranked;', script)
        self.assertRegex(
            script,
            r'ranked_candidate_window:\s*ranked \? Number\(byId\("rankedCandidateWindow"\)\.value\) : 32',
        )
        self.assertIn('byId("rankedCandidateWindow").disabled = !ranked;', script)
        self.assertIn("Select Black and White to enable Ranked Structure", html)

    def test_browser_switches_ranked_constraints_synchronously_and_restores_prior_values(self):
        harness = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const ids = ["matchingAlgorithm", "imageMode", "descriptorMode", "blend", "blendValue",
  "sourceReuseLimit", "sparseCandidateCount", "sparseFallback", "rankedCandidateWindow",
  "rankedGrayscaleOption", "matchingHelp", "correctionMethod", "correctionScope", "cellLimit"];
const elements = new Map(ids.map((id) => [id, { value: "", disabled: false, textContent: "" }]));
elements.get("matchingAlgorithm").value = "ranked_grayscale";
elements.get("imageMode").value = "grayscale";
elements.get("descriptorMode").value = "multiscale";
elements.get("blend").value = "25";
elements.get("rankedCandidateWindow").value = "11";
elements.get("sourceReuseLimit").value = "two";
elements.get("sparseCandidateCount").value = "20";
elements.get("sparseFallback").value = "greedy_swaps";
elements.get("correctionMethod").value = "linear_blend";
elements.get("correctionScope").value = "matching";
elements.get("cellLimit").value = "";
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, { value: "", disabled: false, textContent: "" });
    return elements.get(id);
  },
  addEventListener() {},
};
const context = vm.createContext({ document, window: { addEventListener() {} },
  setInterval() {}, Map, Set, Promise, Number, Math, String, URL });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8").split("\nbindEvents();")[0], context);
vm.runInContext("updateMatchingPresetControls()", context);
assert.equal(elements.get("imageMode").value, "grayscale");
assert.equal(elements.get("imageMode").disabled, true);
assert.equal(elements.get("descriptorMode").value, "4x4");
assert.equal(elements.get("descriptorMode").disabled, true);
assert.equal(elements.get("blend").value, "0");
assert.equal(elements.get("blend").disabled, true);
assert.equal(elements.get("rankedCandidateWindow").disabled, false);
assert.match(elements.get("matchingHelp").textContent, /preserves spatial structure/);
elements.get("matchingAlgorithm").value = "exact";
vm.runInContext("updateMatchingPresetControls()", context);
assert.equal(elements.get("imageMode").value, "grayscale");
assert.equal(elements.get("descriptorMode").value, "multiscale");
assert.equal(elements.get("blend").value, "25");
assert.equal(elements.get("rankedCandidateWindow").disabled, true);
elements.get("imageMode").value = "full_color";
vm.runInContext("updateMatchingPresetControls()", context);
assert.equal(elements.get("rankedGrayscaleOption").disabled, true);
assert.equal(elements.get("rankedAvailabilityHelp").hidden, false);
elements.get("rankedCandidateWindow").value = "";
assert.equal(vm.runInContext("effectiveComparisonSettings({}).ranked_candidate_window", context), 32);
assert.equal(vm.runInContext("validateComparisonSettings(effectiveComparisonSettings({}))", context), "");
elements.get("matchingAlgorithm").value = "fast_sparse";
elements.get("sourceReuseLimit").value = "three";
elements.get("sparseCandidateCount").value = "9";
elements.get("sparseFallback").value = "greedy_swaps";
elements.get("descriptorMode").value = "multiscale";
elements.get("blend").value = "25";
vm.runInContext("updateMatchingPresetControls()", context);
elements.get("imageMode").value = "grayscale";
vm.runInContext("updateMatchingPresetControls()", context);
assert.equal(elements.get("rankedAvailabilityHelp").hidden, true);
elements.get("matchingAlgorithm").value = "ranked_grayscale";
vm.runInContext("updateMatchingPresetControls()", context);
assert.equal(elements.get("sourceReuseLimit").value, "three");
assert.equal(elements.get("sparseCandidateCount").value, "9");
assert.equal(elements.get("descriptorMode").value, "4x4");
assert.equal(elements.get("descriptorMode").disabled, true);
assert.equal(elements.get("blend").value, "0");
assert.equal(elements.get("blend").disabled, true);
elements.get("rankedCandidateWindow").value = "0";
assert.match(vm.runInContext("validateComparisonSettings(effectiveComparisonSettings({}))", context),
  /candidate window must be a whole number/);
"""
        result = subprocess.run(
            ["node", "-e", harness, str(ROOT / "photomosaic/static/app.js")],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
