import base64
import io
import json
import shutil
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photomosaic.server import LocalAppBackend, create_server


class OklabServerIntegrationTests(unittest.TestCase):
    def test_infeasible_layout_is_rejected_before_descriptor_extraction(self):
        backend = object.__new__(LocalAppBackend)
        backend.job_slots = Mock()
        settings = SimpleNamespace(
            matching_algorithm="mean_oklab_pca", image_mode="full_color",
            descriptor_mode="4x4", blend_strength=0.0, source_reuse_limit="one",
            ranked_candidate_window=32,
        )
        target = SimpleNamespace(source_id="target", rgb=None)
        job = {"cancellation": threading.Event(), "settings": {"matching_algorithm": "mean_oklab_pca"}}
        source = SimpleNamespace(record=SimpleNamespace(size=(8, 8)))
        with patch("photomosaic.server.source_from_pool_item", return_value=target), \
             patch("photomosaic.server.build_layout", return_value=SimpleNamespace(cells=[None] * 3)), \
             patch("photomosaic.server.build_preview_data_from_items") as extract:
            backend._run_comparison(None, job, (source, source), {"target": source},
                                    ["target"], 8, 8, None, settings)
        self.assertEqual(job["status"], "failed")
        self.assertIn("reuse limit", job["error"]["message"])
        extract.assert_not_called()

    def test_compare_and_preview_validate_and_freeze_oklab_settings(self):
        root = Path(f".test-server-oklab-{uuid.uuid4().hex}")
        root.mkdir(exist_ok=False)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        server, backend = create_server("127.0.0.1", 0, root.resolve())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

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

        def wait(job, token):
            for _ in range(500):
                _, result = request("GET", f"/api/status/{job}", token=token)
                if result["status"] in ("complete", "failed", "cancelled"):
                    return result
                time.sleep(0.01)
            self.fail(f"job {job} timed out")

        try:
            _, session = request("POST", "/api/session", {})
            token = session["token"]
            files = []
            for name, color in (("a.png", (20, 70, 180)), ("b.png", (200, 80, 30))):
                image = io.BytesIO()
                Image.new("RGB", (8, 8), color).save(image, format="PNG")
                files.append({"name": name, "data": base64.b64encode(image.getvalue()).decode()})
            _, uploaded = request("POST", "/api/upload", {"files": files}, token)
            _, started = request("POST", "/api/import", {
                "uploaded_paths": [item["path"] for item in uploaded["uploaded"]],
                "include_duplicates": True,
            }, token)
            imported = wait("import", token)
            self.assertEqual(imported["status"], "complete", imported.get("error"))
            ids = [item["id"] for item in imported["result"]["inventory"] if item["included"]]
            settings = {
                "candidate_ids": [ids[0]], "width": 8, "height": 8,
                "tile_shape": "square", "cell_limit": 1,
                "matching_algorithm": "mean_oklab_pca", "image_mode": "full_color",
                "oklab_candidate_window": 2, "ranked_candidate_window": 4,
                "sparse_candidate_count": 5, "source_reuse_limit": "one",
                "correction_scope": "render_only", "correction_strength": 0.1,
            }
            for override, message in (
                ({"image_mode": "grayscale"}, "full_color"),
                ({"oklab_candidate_window": True}, "integer"),
                ({"oklab_candidate_window": 0}, "must be 1"),
                ({"oklab_candidate_window": 257}, "256"),
                ({"correction_scope": "matching"}, "render_only"),
            ):
                with self.subTest(override=override):
                    status, rejected = request("POST", "/api/compare", {**settings, **override}, token)
                    self.assertEqual(status, 400)
                    self.assertIn(message, rejected["error"])
            status, started = request("POST", "/api/compare", settings, token)
            self.assertEqual(status, 202, started)
            compared = wait(started["job_id"], token)
            self.assertEqual(compared["status"], "complete", compared.get("error"))
            result = compared["result"]["results"][0]
            self.assertEqual(compared["result"]["rmse_warning_state"], "unconfigured")
            self.assertIsNone(compared["result"]["rmse_warning_threshold"])
            self.assertIsNone(result["rmse_warning"])
            self.assertEqual(result["score_version"], 2)
            metadata = result["solver_metadata"]
            self.assertEqual(metadata["algorithm"], "mean_oklab_pca")
            self.assertEqual(metadata["optimality_scope"], "heuristic_mean_oklab_rank_assignment")
            self.assertEqual(metadata["oklab_candidate_window"], 2)
            self.assertEqual(metadata["source_count"], 2)
            self.assertEqual(metadata["target_cell_count"], 1)
            self.assertEqual(result["frozen_handoff"]["matching_settings"]["ranked_candidate_window"], 4)
            payload = {"comparison_job_id": started["job_id"], "target_id": ids[0]}
            for window in (True, 1, 257):
                status, _ = request("POST", "/api/preview", {**payload, "oklab_candidate_window": window}, token)
                self.assertEqual(status, 400)
            status, preview = request("POST", "/api/preview", {**payload, "oklab_candidate_window": 2}, token)
            self.assertEqual(status, 200, preview)
            self.assertEqual(preview["settings"]["oklab_candidate_window"], 2)
            self.assertEqual(preview["solver_metadata"]["oklab_candidate_window"], 2)
        finally:
            backend.cleanup()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
