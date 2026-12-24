import json
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from PIL import Image

from photomosaic import assignment as assignment_module
from photomosaic import cli
from photomosaic import ranking as ranking_module
from photomosaic import server as server_module
from photomosaic.layout import LayoutError
from photomosaic.server import create_server


def _slow_render_worker(preview, inventory, destination, session_root, dpi, compression_level,
                        cancellation, output_queue):
    for _ in range(500):
        if cancellation.is_set():
            output_queue.put({"kind": "result", "ok": False,
                              "error": {"type": "CancelledRenderError",
                                        "message": "Print rendering cancelled"}})
            return
        time.sleep(0.005)


class T9WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.sources = tempfile.TemporaryDirectory()
        self.source_root = Path(self.sources.name)
        self.paths = [
            self.source_root / "landscape-a.png",
            self.source_root / "portrait-b.png",
            self.source_root / "square-c.png",
            self.source_root / "landscape-d.png",
        ]
        Image.new("RGB", (12, 8), (210, 45, 50)).save(self.paths[0])
        Image.new("RGB", (8, 12), (35, 155, 90)).save(self.paths[1])
        Image.new("RGB", (10, 10), (40, 90, 210)).save(self.paths[2])
        Image.new("RGB", (14, 8), (225, 175, 35)).save(self.paths[3])
        duplicate = self.source_root / "landscape-a-copy.png"
        duplicate.write_bytes(self.paths[0].read_bytes())
        self.server, self.backend = create_server("127.0.0.1", 0, self.storage.name)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        status, session = self.request("POST", "/api/session", {})
        self.assertEqual(status, 201)
        self.session = session
        self.token = session["token"]
        status, _ = self.request("POST", "/api/authorize-folder", {
            "folder": str(self.source_root), "recursive": True,
        })
        self.assertEqual(status, 200)
        status, started = self.request("POST", "/api/import", {
            "paths": [str(self.source_root)], "include_duplicates": True,
        })
        self.assertEqual(status, 202)
        self.import_state = self.wait_status("import")
        self.assertEqual(self.import_state["status"], "complete")
        self.ids_by_name = {
            Path(item["path"]).name: item["id"]
            for item in self.import_state["result"]["inventory"] if item["success"]
        }
        self.candidate_ids = [self.ids_by_name[path.name] for path in self.paths]
        self.pool_ids = [item["id"] for item in self.import_state["result"]["inventory"]
                         if item["included"]]

    def tearDown(self):
        self.backend.cleanup()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.sources.cleanup()
        self.storage.cleanup()

    def request(self, method, path, payload=None):
        headers = {"Host": f"127.0.0.1:{self.server.server_port}",
                   "X-Session-Token": self.token} if hasattr(self, "token") else {
                       "Host": f"127.0.0.1:{self.server.server_port}"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=10) as response:
                content = response.read()
                content_type = response.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    return response.status, json.loads(content) if content else None
                return response.status, content
        except HTTPError as exc:
            content = exc.read()
            return exc.code, json.loads(content) if content else None

    def wait_status(self, job_id, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, state = self.request("GET", f"/api/status/{job_id}")
            self.assertEqual(status, 200)
            if state["status"] in ("complete", "failed", "cancelled"):
                return state
            time.sleep(0.01)
        self.fail(f"Job {job_id} did not finish")

    def compare(self, candidate_ids, **settings):
        payload = {
            "candidate_ids": candidate_ids,
            "width": 12,
            "height": 12,
            "tile_shape": "square",
            "cell_limit": 1,
            "blend": 0.0,
        }
        payload.update(settings)
        status, started = self.request("POST", "/api/compare", payload)
        self.assertEqual(status, 202, started)
        result = self.wait_status(started["job_id"])
        self.assertEqual(result["status"], "complete", result)
        return started["job_id"], result["result"]

    def create_preview(self, job_id, target_id, dpi=300):
        return self.request("POST", "/api/preview", {
            "comparison_job_id": job_id, "target_id": target_id, "dpi": dpi,
        })

    def retouch(self, job_id, target_id, previous_id, method="linear_blend", strength=1.0):
        return self.request("POST", "/api/preview", {
            "comparison_job_id": job_id, "target_id": target_id,
            "previous_preview_id": previous_id,
            "retouch": {"correction_method": method, "correction_strength": strength},
        })

    def preview_pixels(self, preview):
        status, data = self.request("GET", preview["download_url"])
        self.assertEqual(status, 200)
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB").tobytes()

    def test_retouch_fast_preset_is_nondestructive_and_final_render_matches(self):
        target = self.candidate_ids[0]
        job_id, comparison = self.compare([target], cell_limit=4, matching_preset="fast_sparse")
        status, initial = self.create_preview(job_id, target)
        self.assertEqual(status, 200, initial)
        original_pixels = self.preview_pixels(initial)
        with patch.object(server_module, "build_preview_data_from_items", side_effect=AssertionError("matching reran")):
            status, corrected = self.retouch(job_id, target, initial["preview_id"])
            self.assertEqual(status, 200, corrected)
            corrected_pixels = self.preview_pixels(corrected)
            self.assertNotEqual(original_pixels, corrected_pixels)
            status, zero = self.retouch(job_id, target, corrected["preview_id"], strength=0.0)
            self.assertEqual(status, 200, zero)
            self.assertEqual(original_pixels, self.preview_pixels(zero))
            status, lab = self.retouch(job_id, target, zero["preview_id"], method="lab_mean_shift", strength=0.7)
            self.assertEqual(status, 200, lab)
            self.assertNotEqual(original_pixels, self.preview_pixels(lab))

        for preview in (corrected, zero, lab):
            self.assertEqual(preview["assignment_id"], initial["assignment_id"])
            self.assertEqual(preview["cells"], initial["cells"])
            self.assertEqual(preview["layout"], initial["layout"])
            self.assertEqual(preview["dimensions"], initial["dimensions"])
            self.assertEqual(preview["solver_metadata"], initial["solver_metadata"])
            self.assertEqual(preview["frozen_handoff"]["cells"], initial["frozen_handoff"]["cells"])
            self.assertEqual(preview["frozen_handoff"]["source_crop_metadata"], initial["frozen_handoff"]["source_crop_metadata"])
            self.assertEqual(preview["settings"], comparison["effective_settings"])
        self.assertEqual(lab["settings"]["correction_strength"], 0)
        self.assertEqual(lab["render_correction"], {"correction_method": "lab_mean_shift", "correction_strength": 0.7})
        destination = str(Path(self.storage.name) / "retouched.png")
        render_payload = {"destination": destination, "dpi": 300, "approve_warnings": True,
                          "approve_grid_mismatch": True, "approved_preview_id": lab["preview_id"]}
        status, _ = self.request("POST", "/api/render", {**render_payload, "preview_id": initial["preview_id"]})
        self.assertEqual(status, 400)
        status, _ = self.request("POST", "/api/render", {**render_payload, "preview_id": lab["preview_id"], "approved_preview_id": initial["preview_id"]})
        self.assertEqual(status, 400)
        status, render = self.request("POST", "/api/render", {**render_payload, "preview_id": lab["preview_id"]})
        self.assertEqual(status, 202, render)
        result = self.wait_status(render["job_id"])
        self.assertEqual(result["status"], "complete", result)
        self.assertEqual(result["result"]["frozen_handoff"]["render_correction"], lab["render_correction"])
        with Image.open(destination) as image:
            self.assertEqual(image.convert("RGB").tobytes(), self.preview_pixels(lab))
        status, _ = self.request("POST", "/api/render", {**render_payload, "preview_id": lab["preview_id"]})
        self.assertEqual(status, 400)

    def test_retouch_preserves_matching_correction_and_validates_inputs(self):
        target = self.candidate_ids[0]
        job_id, comparison = self.compare([target], cell_limit=4, blend=0.6,
                                          correction_method="linear_blend", correction_scope="matching")
        status, initial = self.create_preview(job_id, target)
        self.assertEqual(status, 200, initial)
        base = {"comparison_job_id": job_id, "target_id": target,
                "previous_preview_id": initial["preview_id"]}
        for invalid in (None, {}, {"correction_method": "other", "correction_strength": 0.5},
                        {"correction_method": "linear_blend", "correction_strength": True},
                        {"correction_method": "linear_blend", "correction_strength": 1.1}):
            status, _ = self.request("POST", "/api/preview", {**base, "retouch": invalid})
            self.assertEqual(status, 400, invalid)
        status, retouched = self.retouch(job_id, target, initial["preview_id"], "lab_mean_shift", 0.3)
        self.assertEqual(status, 200, retouched)
        self.assertEqual(retouched["settings"], comparison["effective_settings"])
        self.assertEqual(retouched["settings"]["correction_strength"], 0.6)
        self.assertEqual(retouched["solver_metadata"], initial["solver_metadata"])
        self.assertEqual(retouched["rmse"], initial["rmse"])
        self.assertEqual(retouched["render_correction"]["correction_strength"], 0.3)
        status, _ = self.retouch(job_id, target, initial["preview_id"])
        self.assertEqual(status, 400)

    def test_retouch_preserves_render_only_matching_settings(self):
        target = self.candidate_ids[0]
        job_id, comparison = self.compare([target], cell_limit=4, blend=0.6,
                                          correction_method="lab_mean_shift", correction_scope="render_only")
        status, initial = self.create_preview(job_id, target)
        self.assertEqual(status, 200, initial)
        self.assertEqual(initial["render_correction"], {"correction_method": "lab_mean_shift", "correction_strength": 0.6})
        status, retouched = self.retouch(job_id, target, initial["preview_id"], "linear_blend", 0.2)
        self.assertEqual(status, 200, retouched)
        self.assertEqual(retouched["settings"], comparison["effective_settings"])
        self.assertEqual(retouched["settings"]["correction_scope"], "render_only")
        self.assertEqual(retouched["solver_metadata"], initial["solver_metadata"])
        self.assertEqual(retouched["assignment_id"], initial["assignment_id"])

    def test_retouch_grayscale_source_verification_and_failed_retry(self):
        target = self.candidate_ids[0]
        job_id, _ = self.compare([target], cell_limit=4, image_mode="grayscale")
        status, initial = self.create_preview(job_id, target)
        self.assertEqual(status, 200, initial)
        status, rejected = self.retouch(job_id, target, initial["preview_id"], "lab_mean_shift")
        self.assertEqual(status, 400)
        self.assertIn("grayscale", rejected["error"])
        with patch.object(server_module, "render_print", side_effect=RuntimeError("preview failure")):
            status, _ = self.retouch(job_id, target, initial["preview_id"])
            self.assertNotEqual(status, 200)
        status, _ = self.request("POST", "/api/render", {
            "preview_id": initial["preview_id"], "destination": str(Path(self.storage.name) / "old.png"),
            "approved_preview_id": initial["preview_id"], "approve_warnings": True, "approve_grid_mismatch": True,
        })
        self.assertEqual(status, 400)
        status, retry = self.retouch(job_id, target, initial["preview_id"], strength=0.5)
        self.assertEqual(status, 200, retry)
        pixels = self.preview_pixels(retry)
        self.assertTrue(all(pixels[index] == pixels[index + 1] == pixels[index + 2]
                            for index in range(0, len(pixels), 3)))
        self.paths[0].write_bytes(b"changed")
        status, failure = self.retouch(job_id, target, retry["preview_id"])
        self.assertEqual(status, 400)
        self.assertIn("verification", failure["error"])
        status, _ = self.request("POST", "/api/render", {
            "preview_id": retry["preview_id"], "destination": str(Path(self.storage.name) / "changed.png"),
            "approved_preview_id": retry["preview_id"], "approve_warnings": True, "approve_grid_mismatch": True,
        })
        self.assertEqual(status, 400)

    def test_retouch_blocks_overlapping_render_and_stale_completion(self):
        target = self.candidate_ids[0]
        job_id, _ = self.compare([target], cell_limit=4)
        status, initial = self.create_preview(job_id, target)
        self.assertEqual(status, 200, initial)
        entered, release = threading.Event(), threading.Event()
        original = server_module.render_print

        def delayed(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            return original(*args, **kwargs)

        responses = []
        with patch.object(server_module, "render_print", side_effect=delayed):
            thread = threading.Thread(target=lambda: responses.append(self.retouch(job_id, target, initial["preview_id"])))
            thread.start()
            self.assertTrue(entered.wait(5))
            status, _ = self.retouch(job_id, target, initial["preview_id"], strength=0.2)
            self.assertEqual(status, 400)
            status, _ = self.request("POST", "/api/render", {
                "preview_id": initial["preview_id"], "destination": str(Path(self.storage.name) / "overlap.png"),
                "approved_preview_id": initial["preview_id"], "approve_warnings": True, "approve_grid_mismatch": True,
            })
            self.assertEqual(status, 400)
            self.request("POST", "/api/invalidate", {})
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertNotEqual(responses[0][0], 200)

    def test_one_two_three_candidates_share_all_tiles_and_provisional_rmse(self):
        self.assertEqual(len(self.pool_ids), 5)
        self.assertTrue(any(item["duplicate"] and item["included"]
                            for item in self.import_state["result"]["inventory"]))
        for count in (1, 2, 3):
            _, result = self.compare(self.candidate_ids[:count])
            self.assertEqual(result["candidate_count"], count)
            self.assertEqual(result["completed_candidates"], count)
            self.assertEqual(set(result["pool_source_ids"]), set(self.pool_ids))
            self.assertEqual(result["rmse_warning_state"], "provisional")
            self.assertEqual(result["rmse_warning_threshold"], 20.0)
            for candidate in result["results"]:
                self.assertEqual(set(candidate["eligible_source_ids"]), set(self.pool_ids))
                self.assertEqual(candidate["rmse_warning"], candidate["rmse"] >= 20.0)
        status, rejected = self.request("POST", "/api/compare", {
            "candidate_ids": self.candidate_ids, "width": 12, "height": 12,
        })
        self.assertEqual(status, 400)
        self.assertIn("one and three", rejected["error"])

    def test_provisional_rmse_warning_is_inclusive_at_threshold(self):
        threshold = cli.PROVISIONAL_RMSE_WARNING_THRESHOLD
        self.assertFalse(cli._rmse_warning_for(threshold - 0.001))
        self.assertTrue(cli._rmse_warning_for(threshold))
        self.assertTrue(cli._rmse_warning_for(threshold + 0.001))

    def test_candidate_replacement_final_target_and_exact_preview_reuse(self):
        old_job, old_result = self.compare(self.candidate_ids[:2])
        old_preview_status, old_preview = self.create_preview(old_job, self.candidate_ids[0])
        self.assertEqual(old_preview_status, 200)
        self.assertEqual(old_preview["assignment_id"], old_result["results"][0]["assignment_id"]
                         if old_result["results"][0]["target_id"] == self.candidate_ids[0]
                         else next(row["assignment_id"] for row in old_result["results"]
                                   if row["target_id"] == self.candidate_ids[0]))

        new_job, new_result = self.compare([self.candidate_ids[0], self.candidate_ids[2]])
        self.assertEqual({row["target_id"] for row in new_result["results"]},
                         {self.candidate_ids[0], self.candidate_ids[2]})
        stale_status, stale = self.create_preview(old_job, self.candidate_ids[0])
        self.assertEqual(stale_status, 400)
        self.assertIn("stale", stale["error"].lower())

        target = self.candidate_ids[2]
        status, preview = self.create_preview(new_job, target)
        self.assertEqual(status, 200)
        expected = next(row for row in new_result["results"] if row["target_id"] == target)
        self.assertEqual(preview["assignment_id"], expected["assignment_id"])
        self.assertEqual(preview["job_id"], expected["assignment_id"])
        self.assertEqual(preview["blend_strength"], 0.0)
        self.assertEqual(preview["layout"]["width"], expected["layout"]["width"])
        self.assertEqual(preview["dimensions"]["dpi"], 300)

    def test_fast_preset_handoff_preserves_assignment_geometry_and_settings(self):
        target = self.candidate_ids[0]
        job_id, result = self.compare(
            [target], matching_preset="fast_sparse", matching_algorithm="sparse",
            source_reuse_limit="one", sparse_candidate_count=30,
            sparse_fallback="none", descriptor_mode="4x4", correction_strength=0.0,
        )
        candidate = next(row for row in result["results"] if row["target_id"] == target)
        frozen = candidate["frozen_handoff"]
        settings = result["effective_settings"]
        solver = candidate["solver_metadata"]

        self.assertEqual(settings["matching_preset"], "fast_sparse")
        self.assertEqual(settings["matching_algorithm"], "sparse")
        self.assertEqual(settings["sparse_candidate_count"], 30)
        self.assertEqual(settings["descriptor_mode"], "4x4")
        self.assertEqual(settings["correction_strength"], 0.0)
        self.assertEqual(settings["source_reuse_limit"], "one")
        self.assertEqual(settings["sparse_fallback"], "none")
        self.assertEqual(solver["algorithm_identity"], "sparse-retained-graph")
        self.assertEqual(solver["optimality_scope"], "retained_sparse_graph")
        self.assertEqual(solver["status"], "complete")
        self.assertEqual(solver["exact_fallback_used"], False)
        self.assertEqual(solver["expansion_time_limit_seconds"], 30.0)
        self.assertEqual(solver["solver_time_limit_seconds"], 30.0)
        self.assertTrue(solver["sparse_expansion_budget_applies"])
        self.assertTrue(solver["sparse_solver_budget_applies"])
        self.assertIn("not preempted", solver["sparse_budget_enforcement"])
        self.assertIn("before detailed costs", solver["sparse_expansion_budget_scope"])
        self.assertIn("detailed retained-edge costs", solver["sparse_budget_excludes"])
        self.assertLessEqual(solver["edge_count"], len(frozen["cells"]) * len(self.pool_ids))
        self.assertEqual(candidate["distinct_sources_used"],
                         len(set(candidate["assigned_source_ids"])))
        self.assertEqual(candidate["repeated_source_counts"], [
            [source_id, count] for source_id, count in sorted(
                (source_id, candidate["assigned_source_ids"].count(source_id))
                for source_id in set(candidate["assigned_source_ids"])
                if candidate["assigned_source_ids"].count(source_id) > 1
            )
        ])

        stale_status, stale = self.request("POST", "/api/preview", {
            "comparison_job_id": job_id, "target_id": target, "dpi": 300,
            "matching_preset": None,
        })
        self.assertEqual(stale_status, 400)
        self.assertIn("settings differ", stale["error"])

        status, preview = self.create_preview(job_id, target)
        self.assertEqual(status, 200)
        self.assertEqual(preview["assignment_id"], frozen["assignment_id"])
        self.assertEqual(preview["frozen_handoff"], frozen)
        self.assertEqual(preview["settings"], settings)
        self.assertEqual(preview["solver_metadata"], solver)
        self.assertEqual(
            [(cell["source_id"], cell["crop"]) for cell in preview["cells"]],
            [(cell["source_id"], cell["crop"]) for cell in frozen["cells"]],
        )
        self.assertEqual(preview["layout"]["target_crop"], frozen["target_crop"])
        self.assertEqual(preview["layout"]["columns"], frozen["grid"]["columns"])
        self.assertEqual(preview["layout"]["rows"], frozen["grid"]["rows"])
        self.assertEqual(preview["source_crop_metadata"], frozen["source_crop_metadata"])

        destination = str(Path(self.storage.name) / "fast-preset.png")
        invalid_status, invalid = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"],
            "destination": str(Path(self.storage.name) / "invalid-level.png"),
            "dpi": 300, "compression_level": 4, "replace": False,
            "approved_preview_id": preview["preview_id"],
            "approve_warnings": True, "approve_grid_mismatch": True,
        })
        self.assertEqual(invalid_status, 400)
        self.assertIn("compression level", invalid["error"])
        status, render = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "destination": destination,
            "dpi": 300, "compression_level": 2, "replace": False,
            "approved_preview_id": preview["preview_id"],
            "approve_warnings": True, "approve_grid_mismatch": True,
        })
        self.assertEqual(status, 202)
        self.assertEqual(render["frozen_handoff"], frozen)
        rendered = self.wait_status(render["job_id"])
        self.assertEqual(rendered["status"], "complete", rendered)
        self.assertEqual(rendered["result"]["frozen_handoff"], frozen)
        self.assertEqual(rendered["result"]["compression_level"], 2)

    def test_fast_preset_rejects_conflicting_explicit_values(self):
        conflicts = ({"sparse_candidate_count": 20},
                     {"source_reuse_limit": "unlimited"})
        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                status, response = self.request("POST", "/api/compare", {
                    "candidate_ids": [self.candidate_ids[0]], "width": 12, "height": 12,
                    "matching_preset": "fast_sparse", "matching_algorithm": "sparse",
                    **conflict,
                })
                self.assertEqual(status, 400)
                self.assertIn("conflicts with the fast_sparse preset", response["error"])

    def test_source_mutation_after_preview_is_rejected_before_render(self):
        target = self.candidate_ids[0]
        job_id, _ = self.compare([target])
        status, preview = self.create_preview(job_id, target)
        self.assertEqual(status, 200)
        self.paths[0].write_bytes(b"changed after preview")
        status, response = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"],
            "destination": str(Path(self.storage.name) / "mutated.png"),
            "dpi": 300, "replace": False,
            "approved_preview_id": preview["preview_id"],
            "approve_warnings": True, "approve_grid_mismatch": True,
        })
        self.assertEqual(status, 400)
        self.assertIn("source verification failed", response["error"].lower())

    def test_preview_and_render_job_creation_do_not_rebuild_matching_data(self):
        target = self.candidate_ids[0]
        job_id, result = self.compare([target])
        expected = next(row["frozen_handoff"] for row in result["results"]
                        if row["target_id"] == target)
        with patch.object(ranking_module, "rank_targets", side_effect=AssertionError("ranking rerun")), \
                patch.object(assignment_module, "calculate_costs", side_effect=AssertionError("costs rebuilt")), \
                patch.object(assignment_module, "calculate_costs_from_items", side_effect=AssertionError("costs rebuilt")), \
                patch.object(assignment_module, "_actual_crop_descriptor", side_effect=AssertionError("descriptor rebuilt")), \
                patch.object(assignment_module, "_descriptors_for_bounds", side_effect=AssertionError("descriptor rebuilt")), \
                patch.object(server_module, "build_preview_data_from_items", side_effect=AssertionError("assignment rebuilt")):
            status, preview = self.create_preview(job_id, target)
            self.assertEqual(status, 200)
            status, render = self.request("POST", "/api/render", {
                "preview_id": preview["preview_id"],
                "destination": str(Path(self.storage.name) / "frozen-job.png"),
                "dpi": 300, "compression_level": 2, "replace": False,
                "approved_preview_id": preview["preview_id"],
                "approve_warnings": True, "approve_grid_mismatch": True,
            })
            self.assertEqual(status, 202)
            self.assertEqual(preview["frozen_handoff"], expected)
            self.assertEqual(render["frozen_handoff"], expected)
        rendered = self.wait_status(render["job_id"])
        self.assertEqual(rendered["status"], "complete", rendered)
        self.assertEqual(rendered["result"]["frozen_handoff"], expected)

    def test_sparse_budget_failures_are_explicit_and_never_use_exact_fallback(self):
        payload = {
            "candidate_ids": [self.candidate_ids[0]], "width": 12, "height": 12,
            "tile_shape": "square", "cell_limit": 1,
            "matching_algorithm": "sparse", "source_reuse_limit": "one",
            "sparse_candidate_count": 1, "sparse_fallback": "none",
        }
        failures = (
            ("expansion", "_expanded_sparse_candidates",
             "Sparse expansion time budget exhausted before feasibility",
             "sparse_expansion_budget_exhausted"),
              ("K expansion", "_expanded_sparse_candidates",
               "Sparse K expansion budget exhausted before feasibility",
               "sparse_k_budget_exhausted"),
              ("edge cap", "_expanded_sparse_candidates",
               "Sparse retained-edge budget exhausted before feasibility",
               "sparse_edge_budget_exhausted"),
            ("solver", "_stable_sparse_assignment",
             "Sparse solver time budget exhausted", "sparse_solver_budget_exhausted"),
        )
        for _, function_name, message, expected_code in failures:
            with self.subTest(stage=function_name), patch.object(
                    assignment_module, function_name, side_effect=LayoutError(message)):
                status, started = self.request("POST", "/api/compare", payload)
                self.assertEqual(status, 202)
                state = self.wait_status(started["job_id"])
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["error"]["status"], "failed")
                self.assertEqual(state["error"]["code"], expected_code)
                self.assertEqual(state["error"]["algorithm"], "sparse")
                self.assertFalse(state["error"]["exact_fallback_used"])
                self.assertEqual(state["error"]["fallback_policy"], "none")

    def test_blending_and_settings_change_invalidate_old_preview(self):
        first_job, first = self.compare(self.candidate_ids[:2], blend=0.0)
        status, first_preview = self.create_preview(first_job, self.candidate_ids[0])
        self.assertEqual(status, 200)
        blended_job, blended = self.compare(self.candidate_ids[:2], blend=0.35,
                                            tile_shape="3:2")
        self.assertNotEqual(first_job, blended_job)
        self.assertEqual(blended["results"][0]["layout"]["tile_shape"], "3:2")
        stale_status, stale = self.create_preview(first_job, self.candidate_ids[0])
        self.assertEqual(stale_status, 400)
        self.assertIn("stale", stale["error"].lower())
        status, preview = self.create_preview(blended_job, self.candidate_ids[0])
        self.assertEqual(status, 200)
        self.assertEqual(preview["blend_strength"], 0.35)
        self.assertEqual(preview["assignment_id"], next(
            row["assignment_id"] for row in blended["results"]
            if row["target_id"] == self.candidate_ids[0]
        ))

    def test_paper_presets_follow_each_selected_target_orientation(self):
        _, result = self.compare(self.candidate_ids[:2], paper_width_inches=2.0,
                                 paper_height_inches=3.0, paper_follow_target=True,
                                 dpi=10, fit_mode="fill_paper")
        dimensions = {row["target_id"]: (row["layout"]["width"], row["layout"]["height"])
                      for row in result["results"]}
        self.assertEqual(dimensions[self.ids_by_name["landscape-a.png"]], (30, 20))
        self.assertEqual(dimensions[self.ids_by_name["portrait-b.png"]], (20, 30))

        _, keep_shape = self.compare([self.candidate_ids[3], self.candidate_ids[1]],
                         paper_width_inches=2.0, paper_height_inches=3.0,
                         paper_follow_target=True, dpi=10,
                         fit_mode="keep_target_shape")
        keep_dimensions = {row["target_id"]: (row["layout"]["width"], row["layout"]["height"])
                   for row in keep_shape["results"]}
        self.assertEqual(keep_dimensions[self.ids_by_name["landscape-d.png"]], (30, 17))
        self.assertEqual(keep_dimensions[self.ids_by_name["portrait-b.png"]], (20, 30))

    def test_automatic_shape_is_candidate_specific_and_frozen_for_preview(self):
        candidates = [self.candidate_ids[1], self.candidate_ids[2]]
        for fit_mode, expected in (
            ("fill_paper", {candidates[0]: "2:3", candidates[1]: "2:3"}),
            ("keep_target_shape", {candidates[0]: "2:3", candidates[1]: "square"}),
        ):
            with self.subTest(fit_mode=fit_mode):
                job_id, result = self.compare(
                    candidates, paper_width_inches=2.0, paper_height_inches=3.0,
                    paper_follow_target=True, dpi=10, fit_mode=fit_mode,
                    tile_shape="auto",
                )
                for candidate in result["results"]:
                    target_id = candidate["target_id"]
                    self.assertEqual(candidate["layout"]["tile_shape"], expected[target_id])
                    status, preview = self.create_preview(job_id, target_id, dpi=10)
                    self.assertEqual(status, 200, preview)
                    self.assertEqual(preview["layout"]["tile_shape"], expected[target_id])

    def test_custom_paper_orientation_is_never_silently_swapped(self):
        status, error = self.request("POST", "/api/compare", {
            "candidate_ids": self.candidate_ids[:2],
            "paper_width_inches": 2.0, "paper_height_inches": 3.0,
            "paper_follow_target": False, "dpi": 10,
            "fit_mode": "fill_paper", "tile_shape": "square", "cell_limit": 1,
        })
        self.assertEqual(status, 400)
        self.assertIn("orientation must match", error["error"].lower())

    def test_changed_source_and_explicit_invalidation_make_preview_stale(self):
        job_id, _ = self.compare([self.candidate_ids[0]])
        self.paths[0].write_bytes(b"changed after comparison")
        status, error = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 400)
        self.assertIn("verification failed", error["error"].lower())

        self.paths[0].write_bytes(Image.new("RGB", (12, 8), (210, 45, 50)).tobytes())
        status, _ = self.request("POST", "/api/invalidate", {"reason": "settings changed"})
        self.assertEqual(status, 200)
        stale_status, stale = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(stale_status, 400)
        self.assertIn("stale", stale["error"].lower())

    def test_preview_specific_invalidation_preserves_comparison_for_target_switch(self):
        job_id, _ = self.compare(self.candidate_ids[:2])
        status, first = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        status, removed = self.request("POST", "/api/invalidate-preview", {
            "preview_id": first["preview_id"],
        })
        self.assertEqual(status, 200)
        self.assertEqual(removed["status"], "invalidated")
        status, stale_download = self.request("GET", first["download_url"])
        self.assertEqual(status, 400)
        self.assertIn("unknown or stale", stale_download["error"].lower())
        status, second = self.create_preview(job_id, self.candidate_ids[1])
        self.assertEqual(status, 200)
        self.assertNotEqual(first["preview_id"], second["preview_id"])
        self.paths[1].write_bytes(b"changed after preview")
        status, stale_source = self.request("GET", second["download_url"])
        self.assertEqual(status, 400)
        self.assertIn("source verification failed", stale_source["error"].lower())

    def test_comparison_cancellation_is_cooperative_and_terminal(self):
        original = server_module.build_preview_data_from_items

        def delayed(*args, **kwargs):
            cancellation = kwargs.get("cancel_event")
            for _ in range(200):
                if cancellation is not None and cancellation.is_set():
                    raise LayoutError("Comparison cancelled")
                time.sleep(0.005)
            return original(*args, **kwargs)

        with patch.object(server_module, "build_preview_data_from_items", side_effect=delayed):
            status, started = self.request("POST", "/api/compare", {
                "candidate_ids": self.candidate_ids[:3], "width": 12, "height": 12,
                "tile_shape": "square", "cell_limit": 1,
            })
            self.assertEqual(status, 202)
            status, cancelled = self.request("POST", f"/api/cancel/{started['job_id']}", {})
            self.assertEqual(status, 200)
            self.assertTrue(cancelled["cancelled"])
        state = self.wait_status(started["job_id"])
        self.assertEqual(state["status"], "cancelled")

    def test_render_requires_exact_warning_approval_and_reports_progress(self):
        job_id, result = self.compare([self.candidate_ids[0]])
        status, preview = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        self.assertTrue(preview["warnings"])
        destination = Path(self.storage.name) / "approved-render.png"
        status, refused = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "destination": str(destination),
            "dpi": 300, "replace": False,
        })
        self.assertEqual(status, 400)
        self.assertIn("approve", refused["error"].lower())
        status, relative = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "destination": "relative-output.png",
            "dpi": 300, "replace": False,
            "approved_preview_id": preview["preview_id"], "approve_warnings": True,
        })
        self.assertEqual(status, 400)
        self.assertIn("absolute", relative["error"].lower())
        status, started = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "destination": str(destination),
            "dpi": 300, "replace": False,
            "approved_preview_id": preview["preview_id"], "approve_warnings": True,
        })
        self.assertEqual(status, 202)
        rendered = self.wait_status(started["job_id"], timeout=20)
        self.assertEqual(rendered["status"], "complete", rendered)
        self.assertEqual(rendered["stage"], "complete")
        self.assertEqual(rendered["completed"], 1)
        self.assertEqual(rendered["total"], 1)
        self.assertTrue(destination.is_file())

    def test_grid_mismatch_requires_separate_approval(self):
        job_id, result = self.compare([self.candidate_ids[0]], width=13, height=9,
                                      tile_shape="square")
        self.assertTrue(result["results"][0]["layout"]["mismatch_requires_approval"])
        status, preview = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        destination = Path(self.storage.name) / "grid-render.png"
        status, refused = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "destination": str(destination),
            "dpi": 300, "replace": False,
            "approved_preview_id": preview["preview_id"], "approve_warnings": True,
        })
        self.assertEqual(status, 400)
        self.assertIn("grid aspect mismatch", refused["error"].lower())

    def test_failed_neighbor_file_does_not_block_preview_or_download(self):
        bad_path = self.source_root / "broken.png"
        bad_path.write_bytes(b"not a PNG")
        status, started = self.request("POST", "/api/import", {
            "paths": [str(self.source_root)], "include_duplicates": True,
        })
        self.assertEqual(status, 202)
        imported = self.wait_status("import")
        self.assertEqual(imported["status"], "complete")
        failures = [item for item in imported["result"]["inventory"] if not item["success"]]
        self.assertTrue(failures)
        self.assertEqual(Path(failures[0]["path"]).name, "broken.png")
        self.assertNotIn(".photomosaic-import-", failures[0]["error"]["message"])
        self.assertNotIn(str(self.source_root), failures[0]["error"]["message"])
        status, compared = self.request("POST", "/api/compare", {
            "candidate_ids": [self.candidate_ids[0]], "width": 12, "height": 12,
            "tile_shape": "square", "cell_limit": 1,
        })
        self.assertEqual(status, 202)
        job = self.wait_status(compared["job_id"])
        self.assertEqual(job["status"], "complete")
        status, preview = self.create_preview(compared["job_id"], self.candidate_ids[0])
        self.assertEqual(status, 200)
        status, image = self.request("GET", preview["download_url"])
        self.assertEqual(status, 200)
        self.assertGreater(len(image), 0)

    def test_folder_traversal_permission_error_is_reported_in_inventory(self):
        blocked = self.source_root / "blocked-subfolder"
        blocked.mkdir()

        def inaccessible_walk(base, followlinks=False, onerror=None):
            onerror(PermissionError("permission denied", None, str(blocked)))
            return []

        with patch.object(server_module.os, "walk", side_effect=inaccessible_walk):
            status, started = self.request("POST", "/api/import", {
                "paths": [str(self.source_root)], "include_duplicates": True,
            })
        self.assertEqual(status, 202)
        imported = self.wait_status("import")
        self.assertEqual(imported["status"], "complete")
        failures = [item for item in imported["result"]["inventory"] if not item["success"]]
        self.assertTrue(any(Path(item["path"]).resolve() == blocked.resolve()
                    for item in failures), failures)
        blocked_record = next(item for item in failures
                      if Path(item["path"]).resolve() == blocked.resolve())
        self.assertEqual(blocked_record["error"]["code"], "permission_denied")

    def test_render_cancellation_stops_worker(self):
        job_id, _ = self.compare([self.candidate_ids[0]])
        status, preview = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        destination = Path(self.storage.name) / "cancelled-render.png"
        with patch.object(server_module, "_render_worker", _slow_render_worker):
            status, started = self.request("POST", "/api/render", {
                "preview_id": preview["preview_id"], "destination": str(destination),
                "dpi": 300, "replace": False,
                "approved_preview_id": preview["preview_id"], "approve_warnings": True,
            })
            self.assertEqual(status, 202)
            status, cancelled = self.request("POST", f"/api/cancel/{started['job_id']}", {})
            self.assertEqual(status, 200)
            self.assertTrue(cancelled["cancelled"])
        final = self.wait_status(started["job_id"])
        self.assertEqual(final["status"], "cancelled")
        self.assertFalse(destination.exists())

    def test_uploaded_inventory_keeps_user_filename(self):
        image_path = self.paths[0]
        import base64
        status, uploaded = self.request("POST", "/api/upload", {
            "files": [{"name": "client-selected-name.png",
                       "data": base64.b64encode(image_path.read_bytes()).decode("ascii")}],
        })
        self.assertEqual(status, 200)
        status, started = self.request("POST", "/api/import", {
            "uploaded_paths": [uploaded["uploaded"][0]["path"]],
            "include_duplicates": True,
        })
        self.assertEqual(status, 202)
        state = self.wait_status("import")
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["result"]["inventory"][0]["display_name"],
                         "client-selected-name.png")

    def test_stage9_validation_metadata_and_preview_consistency(self):
        base = {
            "candidate_ids": [self.candidate_ids[0]],
            "width": 12,
            "height": 12,
            "tile_shape": "square",
            "cell_limit": 1,
            "correction_strength": 0.25,
        }
        _, default_result = self.compare([self.candidate_ids[0]])
        self.assertEqual(default_result["effective_settings"]["matching_algorithm"], "exact")
        self.assertEqual(default_result["effective_settings"]["source_reuse_limit"], "one")
        self.assertEqual(default_result["effective_settings"]["descriptor_mode"], "4x4")
        solver = default_result["results"][0]["solver_metadata"]
        self.assertEqual(solver["algorithm"], "exact")
        self.assertEqual(solver["image_mode"], "full_color")
        self.assertEqual(solver["reuse_limit"], "one")

        invalid_payloads = [
            {**base, "matching_algorithm": "unknown"},
            {**base, "correction_strength": True},
            {**base, "correction_strength": "0.25"},
            {**base, "swap_iteration_limit": -1},
            {**base, "swap_iteration_limit": True},
            {**base, "sparse_candidate_count": 0},
            {**base, "sparse_fallback": "unknown"},
            {**base, "descriptor_mode": "unknown"},
            {**base, "image_mode": "sepia"},
            {**base, "correction_method": "unknown"},
            {**base, "correction_scope": "unknown"},
            {**base, "source_reuse_limit": "four"},
            {**base, "image_mode": "grayscale", "correction_method": "lab_mean_shift"},
        ]
        for payload in invalid_payloads:
            status, error = self.request("POST", "/api/compare", payload)
            self.assertEqual(status, 400, payload)
            self.assertIn("error", error)
            if payload.get("image_mode") == "grayscale":
                self.assertIn("unsupported with grayscale", error["error"])

        job_id, result = self.compare([self.candidate_ids[0]],
                                      matching_algorithm="greedy_swaps",
                                      source_reuse_limit="two",
                                      swap_iteration_limit=12,
                                      descriptor_mode="multiscale",
                                      image_mode="grayscale",
                                      correction_method="linear_blend",
                                      correction_scope="render_only",
                                      blend=0.4,
                                      correction_strength=0.4)
        effective = result["effective_settings"]
        self.assertEqual(effective["matching_algorithm"], "greedy_swaps")
        self.assertEqual(effective["source_reuse_limit"], "two")
        solver = result["results"][0]["solver_metadata"]
        self.assertEqual(solver["algorithm"], "greedy_swaps")
        self.assertEqual(solver["descriptor_mode"], "multiscale")
        self.assertEqual(solver["image_mode"], "grayscale")
        self.assertEqual(solver["correction_scope"], "render_only")

        status, preview = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        self.assertEqual(preview["settings"]["matching_algorithm"], "greedy_swaps")
        self.assertEqual(preview["solver_metadata"]["reuse_limit"], "two")

        status, stale = self.request("POST", "/api/preview", {
            "comparison_job_id": job_id,
            "target_id": self.candidate_ids[0],
            "dpi": 300,
            "matching_algorithm": "exact",
        })
        self.assertEqual(status, 400)
        self.assertIn("differ", stale["error"])

    def test_candidate_ids_and_correction_strength_reject_invalid_values(self):
        for candidate in ([self.candidate_ids[0]], {"id": self.candidate_ids[0]}, 7, None, ""):
            status, error = self.request("POST", "/api/compare", {
                "candidate_ids": [candidate], "width": 12, "height": 12,
            })
            self.assertEqual(status, 400)
            self.assertIn("candidate_id", error["error"])

        status, duplicate = self.request("POST", "/api/compare", {
            "candidate_ids": [self.candidate_ids[0], self.candidate_ids[0]],
            "width": 12, "height": 12,
        })
        self.assertEqual(status, 400)
        self.assertIn("only once", duplicate["error"])

        for strength in (1.01, float("nan"), float("inf"), float("-inf"),
                         True, "0.5", None, 10 ** 400):
            status, error = self.request("POST", "/api/compare", {
                "candidate_ids": [self.candidate_ids[0]], "width": 12, "height": 12,
                "correction_strength": strength,
            })
            self.assertEqual(status, 400, repr(strength))
            self.assertIn("correction_strength", error["error"])

    def test_sparse_workflow_reports_effective_k_and_fallback(self):
        with patch.object(assignment_module, "_stable_sparse_assignment", return_value=None):
            _, result = self.compare(
                [self.candidate_ids[0]], matching_algorithm="sparse",
                sparse_candidate_count=len(self.pool_ids),
                sparse_fallback="greedy_swaps",
            )
        solver = result["results"][0]["solver_metadata"]
        self.assertEqual(solver["effective_k"], len(self.pool_ids))
        self.assertEqual(solver["attempted_k"], [len(self.pool_ids)])
        self.assertEqual(solver["fallback_used"], "greedy_swaps")

    def test_repeated_source_usage_reports_distinct_ids_and_cell_occurrences(self):
        job_id, result = self.compare(
            [self.candidate_ids[0]], width=120, height=120, cell_limit=8,
            source_reuse_limit="two",
        )
        candidate = result["results"][0]
        self.assertGreater(candidate["assigned_cells"], candidate["distinct_sources_used"])
        self.assertEqual(candidate["layout"]["used_photos"], candidate["distinct_sources_used"])
        status, preview = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 200)
        cell_counts = {}
        for cell in preview["cells"]:
            cell_counts[cell["source_id"]] = cell_counts.get(cell["source_id"], 0) + 1
        expected_repeated = [[source_id, count] for source_id, count in sorted(cell_counts.items())
                             if count > 1]
        self.assertEqual(candidate["assigned_source_ids"], sorted(cell_counts))
        self.assertEqual(candidate["repeated_source_counts"], expected_repeated)
        self.assertTrue(expected_repeated)
        self.assertEqual(preview["assigned_cells"], len(preview["cells"]))
        self.assertEqual(preview["distinct_sources_used"], len(cell_counts))
        self.assertEqual(preview["assigned_source_ids"], sorted(cell_counts))
        self.assertEqual(preview["repeated_source_counts"], expected_repeated)
        self.assertEqual(preview["solver_metadata"]["repeated_source_counts"], expected_repeated)

    def test_unavailable_preview_error_uses_neutral_copy(self):
        job_id, _ = self.compare([self.candidate_ids[0]])
        session = self.backend.sessions[self.session["session_id"]]
        session.jobs[job_id]["previews"].pop(self.candidate_ids[0])
        status, error = self.create_preview(job_id, self.candidate_ids[0])
        self.assertEqual(status, 400)
        self.assertIn("preview data is unavailable", error["error"].lower())
        self.assertNotIn("exact", error["error"].lower())

    def test_algorithm_change_recompares_same_candidates_and_pool_and_stales_preview(self):
        first_job, first = self.compare(self.candidate_ids[:2], matching_algorithm="exact")
        status, old_preview = self.create_preview(first_job, self.candidate_ids[0])
        self.assertEqual(status, 200)

        second_job, second = self.compare(self.candidate_ids[:2], matching_algorithm="greedy_swaps")
        self.assertNotEqual(first_job, second_job)
        self.assertEqual(second["effective_settings"]["matching_algorithm"], "greedy_swaps")
        self.assertEqual(second["pool_source_ids"], first["pool_source_ids"])
        self.assertEqual({row["target_id"] for row in second["results"]},
                         {row["target_id"] for row in first["results"]})
        self.assertTrue(all(set(row["eligible_source_ids"]) == set(self.pool_ids)
                            for row in second["results"]))
        stale_status, stale = self.request("POST", "/api/preview", {
            "comparison_job_id": first_job,
            "target_id": self.candidate_ids[0], "dpi": 300,
        })
        self.assertEqual(stale_status, 400)
        self.assertIn("stale", stale["error"].lower())
        self.assertTrue(old_preview["preview_id"])

    def test_uploaded_file_error_does_not_reveal_private_session_path(self):
        import base64
        status, uploaded = self.request("POST", "/api/upload", {
            "files": [{"name": "client-broken.png",
                       "data": base64.b64encode(b"not an image").decode("ascii")}],
        })
        self.assertEqual(status, 200)
        status, started = self.request("POST", "/api/import", {
            "uploaded_paths": [uploaded["uploaded"][0]["path"]],
        })
        self.assertEqual(status, 202)
        state = self.wait_status("import")
        item = state["result"]["inventory"][0]
        self.assertEqual(item["display_name"], "client-broken.png")
        self.assertFalse(item["success"])
        self.assertNotIn("/uploads/", item["error"]["message"])
        self.assertNotIn("photomosaic-app-", item["error"]["message"])

    def test_static_app_is_same_origin_and_has_security_headers(self):
        request = Request(self.base + "/", headers={
            "Host": f"127.0.0.1:{self.server.server_port}",
        })
        with urlopen(request, timeout=5) as response:
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("Content-Security-Policy", response.headers)
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertIn("Build your tile pool", body)


if __name__ == "__main__":
    unittest.main()