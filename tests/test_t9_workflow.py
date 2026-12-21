import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from PIL import Image

from photomosaic import cli
from photomosaic import server as server_module
from photomosaic.layout import LayoutError
from photomosaic.server import create_server


def _slow_render_worker(preview, inventory, destination, session_root, dpi,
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