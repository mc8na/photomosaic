import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photomosaic.server import create_server


class T8HTTPTests(unittest.TestCase):
    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.server, self.backend = create_server("127.0.0.1", 0, self.storage.name)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.backend.cleanup()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.storage.cleanup()

    def request(self, method, path, payload=None, token=None, origin=None, host=None):
        headers = {"Host": host or f"127.0.0.1:{self.server.server_port}"}
        if token:
            headers["X-Session-Token"] = token
        if origin:
            headers["Origin"] = origin
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=10) as response:
                content = response.read()
                content_type = response.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    return response.status, json.loads(content) if content else None
                return response.status, content
        except HTTPError as exc:
            content = exc.read()
            return exc.code, json.loads(content) if content else None

    def create_session(self):
        status, payload = self.request("POST", "/api/session", {})
        self.assertEqual(status, 201)
        return payload

    def test_loopback_host_origin_and_session_authentication(self):
        status, _ = self.request("GET", "/api/status/missing", host="evil.example")
        self.assertEqual(status, 403)
        status, _ = self.request("GET", "/health", origin="https://evil.example")
        self.assertEqual(status, 403)
        status, _ = self.request("GET", "/health")
        self.assertEqual(status, 200)
        status, _ = self.request("GET", "/api/status/missing")
        self.assertEqual(status, 400)
        session = self.create_session()
        status, payload = self.request("GET", "/api/status/missing", token=session["token"])
        self.assertEqual(status, 400)
        self.assertIn("stale", payload["error"])

    def test_upload_import_compare_preview_render_download_and_cleanup(self):
        session = self.create_session()
        token = session["token"]
        payload = {"files": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_a = root / "a.png"
            source_b = root / "b.png"
            Image.new("RGB", (12, 12), (20, 40, 80)).save(source_a)
            Image.new("RGB", (12, 12), (200, 20, 40)).save(source_b)
            payload["files"] = [
                {"name": "a.png", "data": base64.b64encode(source_a.read_bytes()).decode("ascii")},
                {"name": "b.png", "data": base64.b64encode(source_b.read_bytes()).decode("ascii")},
            ]
            status, upload = self.request("POST", "/api/upload", payload, token)
            self.assertEqual(status, 200)
            uploaded_paths = [item["path"] for item in upload["uploaded"]]

        status, imported = self.request("POST", "/api/import",
                                        {"uploaded_paths": uploaded_paths,
                                         "include_duplicates": True}, token)
        self.assertEqual(status, 200)
        self.assertEqual(imported["usable_count"], 2)
        candidates = [item["id"] for item in imported["inventory"] if item["included"]]

        status, started = self.request("POST", "/api/compare", {
            "candidate_ids": candidates,
            "width": 32,
            "height": 32,
            "tile_shape": "square",
            "blend": 0.0,
        }, token)
        self.assertEqual(status, 202)
        job_id = started["job_id"]
        for _ in range(100):
            status, polled = self.request("GET", f"/api/status/{job_id}", token=token)
            if polled["status"] in ("complete", "failed", "cancelled"):
                break
            time.sleep(0.02)
        self.assertEqual(polled["status"], "complete")
        self.assertEqual(len(polled["result"]["results"]), 2)
        self.assertEqual(polled["result"]["rmse_warning_state"], "unconfigured")
        self.assertIn("cost_version", polled["result"]["results"][0])

        target_id = polled["result"]["results"][0]["target_id"]
        status, preview = self.request("POST", "/api/preview", {
            "comparison_job_id": job_id,
            "target_id": target_id,
            "width": 32,
            "height": 32,
            "tile_shape": "square",
            "blend": 0.0,
            "dpi": 300,
        }, token)
        self.assertEqual(status, 200)
        status, download = self.request("GET", preview["download_url"].replace("/api/", "/api/"), token=token)
        self.assertEqual(status, 200)

        status, dpi_mismatch = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "replace": False,
            "destination": str(Path(self.storage.name) / "dpi.png"), "dpi": 200,
        }, token)
        self.assertEqual(status, 400)
        self.assertIn("differs", dpi_mismatch["error"])

        status, replaced = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "replace": True,
            "destination": str(Path(self.storage.name) / "x.png"), "dpi": 300,
        }, token)
        self.assertEqual(status, 400)
        self.assertIn("refused", replaced["error"])

        existing = Path(self.storage.name) / "existing.png"
        existing.write_bytes(b"keep")
        status, collision = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "replace": False,
            "destination": str(existing), "dpi": 300,
        }, token)
        self.assertEqual(status, 400)
        self.assertIn("collision", collision["error"])
        self.assertEqual(existing.read_bytes(), b"keep")

        status, deleted = self.request("DELETE", f"/api/session/{session['session_id']}", token=token)
        self.assertEqual(status, 200)
        self.assertEqual(deleted["status"], "deleted")

    def test_upload_validation_rolls_back_invalid_batch_and_private_permissions(self):
        session = self.create_session()
        token = session["token"]
        root = Path(session["session_root"])
        self.assertEqual(root.stat().st_mode & 0o777, 0o700)

        status, _ = self.request("POST", " /api/upload".strip(), {
            "files": [
                {"name": "valid.png", "data": base64.b64encode(b"not decoded here").decode("ascii")},
                {"name": "../invalid.png", "data": base64.b64encode(b"bad name").decode("ascii")},
            ]
        }, token)
        self.assertEqual(status, 400)
        upload_dir = root / "uploads"
        if upload_dir.exists():
            self.assertEqual(list(upload_dir.iterdir()), [])

        status, _ = self.request("POST", "/api/upload", {
            "files": [{"name": "bad.png", "data": "%%%not-base64%%%"}]
        }, token)
        self.assertEqual(status, 400)
        self.assertEqual(list((root / "uploads").iterdir()), [])

        status, _ = self.request("POST", "/api/import", {"paths": ["relative/path"]}, token)
        self.assertEqual(status, 400)

    def test_preview_download_and_render_stale_after_reimport(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "target.png"
            Image.new("RGB", (12, 12), (40, 80, 120)).save(source)
            status, upload = self.request("POST", "/api/upload", {
                "files": [{"name": "target.png", "data": base64.b64encode(source.read_bytes()).decode("ascii")}]
            }, token)
            self.assertEqual(status, 200)
            uploaded_paths = [item["path"] for item in upload["uploaded"]]
            status, imported = self.request("POST", "/api/import",
                                            {"uploaded_paths": uploaded_paths,
                                             "include_duplicates": True}, token)
            self.assertEqual(status, 200)
            candidate = next(item["id"] for item in imported["inventory"] if item["included"])

        status, started = self.request("POST", "/api/compare", {
            "candidate_ids": [candidate], "width": 16, "height": 16,
            "tile_shape": "square", "blend": 0.0,
        }, token)
        self.assertEqual(status, 202)
        job_id = started["job_id"]
        for _ in range(100):
            status, polled = self.request("GET", f"/api/status/{job_id}", token=token)
            if polled["status"] in ("complete", "failed", "cancelled"):
                break
            time.sleep(0.02)
        self.assertEqual(polled["status"], "complete")

        status, preview = self.request("POST", "/api/preview", {
            "comparison_job_id": job_id, "target_id": candidate,
            "width": 16, "height": 16, "tile_shape": "square",
            "blend": 0.0, "dpi": 300,
        }, token)
        self.assertEqual(status, 200)

        status, imported_again = self.request("POST", "/api/import",
                                               {"uploaded_paths": uploaded_paths,
                                                "include_duplicates": True}, token)
        self.assertEqual(status, 200)
        status, stale_download = self.request("GET", preview["download_url"], token=token)
        self.assertEqual(status, 400)
        self.assertIn("stale", stale_download["error"])

        status, stale_render = self.request("POST", "/api/render", {
            "preview_id": preview["preview_id"], "replace": False,
            "destination": str(Path(self.storage.name) / "stale.png"), "dpi": 300,
        }, token)
        self.assertEqual(status, 400)
        self.assertIn("stale", stale_render["error"])

    def test_authorized_folder_rejects_relative_traversal_and_symlink(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (8, 8), (30, 50, 70)).save(root / "photo.png")
            outside = root.parent / (root.name + "-outside.png")
            outside.write_bytes(b"not in root")
            status, authorized = self.request("POST", "/api/authorize-folder",
                                              {"folder": str(root), "recursive": True}, token)
            self.assertEqual(status, 200)
            status, _ = self.request("POST", "/api/import",
                                     {"paths": [str(outside)]}, token)
            self.assertEqual(status, 400)
            status, imported = self.request("POST", "/api/import",
                                            {"paths": [str(root)]}, token)
            self.assertEqual(status, 200)
            self.assertEqual(imported["usable_count"], 1)
            symlink = root / "link.png"
            try:
                symlink.symlink_to(root / "photo.png")
            except OSError:
                return
            status, relative = self.request("POST", "/api/authorize-folder",
                                             {"folder": "relative/photos", "recursive": True}, token)
            self.assertEqual(status, 400)
            status, symlink_root = self.request("POST", "/api/authorize-folder",
                                                {"folder": str(symlink), "recursive": True}, token)
            self.assertEqual(status, 400)
            status, symlink_result = self.request("POST", "/api/import",
                                                  {"paths": [str(symlink)]}, token)
            self.assertEqual(status, 400)
            self.assertIn("Symlinks", symlink_result["error"])


if __name__ == "__main__":
    unittest.main()
