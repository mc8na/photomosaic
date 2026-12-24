import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import URLError
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from PIL import Image

from photomosaic import server as server_module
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

    def test_tab_close_cleans_only_its_session_and_last_close_stops_server(self):
        first = self.create_session()
        second = self.create_session()
        first_root = Path(first["session_root"])
        leftover = first_root / "unexpected" / "nested" / "temporary.bin"
        leftover.parent.mkdir(parents=True)
        leftover.write_bytes(b"private")

        status, _ = self.request("POST", "/api/session/close", {
            "session_id": first["session_id"], "token": first["token"],
        })
        self.assertEqual(status, 200)
        self.assertFalse(first_root.exists())
        self.assertIn(second["session_id"], self.backend.sessions)
        status, _ = self.request("GET", "/api/heartbeat", token=second["token"])
        self.assertEqual(status, 200)

        status, _ = self.request("POST", "/api/session/close", {
            "session_id": second["session_id"], "token": second["token"],
        })
        self.assertEqual(status, 200)
        self.assertFalse(Path(second["session_root"]).exists())
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive(), "Server did not stop after the final tab closed")

    def test_idle_cleanup_removes_stale_session_storage(self):
        session = self.create_session()
        root = Path(session["session_root"])
        (root / "unexpected.tmp").write_bytes(b"private")
        self.backend.sessions[session["session_id"]].last_activity = 0
        self.backend.last_activity = 0

        self.assertTrue(self.backend.cleanup_idle_sessions(1))
        self.assertFalse(root.exists())

    def test_persistent_cache_survives_session_cleanup(self):
        first_id, first_data = self.backend.create_session()
        _, first_session = self.backend.get_session(first_data["token"])
        key = ("session-restart", "content-derived")
        payload = b"c" * 128
        self.assertTrue(first_session.cache.put_descriptor(key, payload, "content-hash"))
        first_session.cleanup()
        self.assertFalse(first_session.root.exists())

        _, second_data = self.backend.create_session()
        _, second_session = self.backend.get_session(second_data["token"])
        self.assertEqual(second_session.cache.get_descriptor(key), payload)
        self.assertIn(first_id, self.backend.sessions)

    def test_cancellable_osascript_terminates_child_on_session_close(self):
        cancellation = threading.Event()

        class FakeProcess:
            returncode = -15

            def __init__(self):
                self.terminated = False

            def communicate(self, timeout=None):
                if not self.terminated:
                    cancellation.set()
                    raise subprocess.TimeoutExpired("osascript", timeout)
                return "", ""

            def terminate(self):
                self.terminated = True

        process = FakeProcess()
        with patch("photomosaic.server.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(server_module.BackendError, "cancelled"):
                self.backend._run_cancellable(["osascript"], cancellation)
        self.assertTrue(process.terminated)

    def test_photos_script_uses_cancellable_subprocess_runner(self):
        cancellation = threading.Event()
        with patch.object(self.backend, "_run_cancellable",
                          return_value=subprocess.CompletedProcess([], 0, "OK\n", "")) as runner:
            self.assertEqual(self.backend._photos_script("script", "argument",
                                                         cancellation=cancellation), "OK")
        self.assertEqual(runner.call_args.args[0], ["/usr/bin/osascript", "-e", "script", "argument"])
        self.assertIs(runner.call_args.args[1], cancellation)

    def test_launcher_stops_and_cleans_sessions_when_browser_exits(self):
        project = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            mock_open = Path(directory) / "open"
            arguments = Path(directory) / "arguments"
            release = Path(directory) / "release"
            mock_open.write_text(
                f'#!{sys.executable}\n'
                'import os, sys, time\n'
                'from pathlib import Path\n'
                'Path(os.environ["OPEN_ARGUMENTS"]).write_text("\\n".join(sys.argv[1:]) + "\\n")\n'
                'while not Path(os.environ["OPEN_RELEASE"]).exists():\n'
                '    time.sleep(0.05)\n'
            )
            mock_open.chmod(0o755)
            environment = os.environ.copy()
            environment.update({
                "PATH": directory + os.pathsep + environment.get("PATH", ""),
                "OPEN_ARGUMENTS": str(arguments),
                "OPEN_RELEASE": str(release),
                "PHOTOMOSAIC_PORT": "0",
            })
            process = subprocess.Popen([str(project / "launch-macos.command")],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, env=environment, text=True)
            try:
                for _ in range(200):
                    if arguments.exists() or process.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(arguments.exists(), "Browser was not opened")
                options = arguments.read_text().splitlines()
                self.assertEqual(options[0], "-W")
                request = Request(options[1] + "api/session", data=b"{}", method="POST")
                with urlopen(request, timeout=5) as response:
                    session = json.load(response)
                session_root = Path(session["session_root"])
                self.assertTrue(session_root.exists())
                release.touch()
                stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, stdout + stderr)
                self.assertFalse(session_root.exists())
                self.assertFalse(session_root.parent.exists())
                with self.assertRaises(URLError):
                    urlopen(options[1] + "health", timeout=2)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.communicate(timeout=15)

    def test_launcher_exits_when_last_tab_closes(self):
        project = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            mock_open = Path(directory) / "open"
            arguments = Path(directory) / "arguments"
            release = Path(directory) / "release"
            mock_open.write_text(
                f'#!{sys.executable}\n'
                'import os, sys, time\n'
                'from pathlib import Path\n'
                'Path(os.environ["OPEN_ARGUMENTS"]).write_text("\\n".join(sys.argv[1:]) + "\\n")\n'
                'while not Path(os.environ["OPEN_RELEASE"]).exists():\n'
                '    time.sleep(0.05)\n'
            )
            mock_open.chmod(0o755)
            environment = os.environ.copy()
            environment.update({
                "PATH": directory + os.pathsep + environment.get("PATH", ""),
                "OPEN_ARGUMENTS": str(arguments),
                "OPEN_RELEASE": str(release),
                "PHOTOMOSAIC_PORT": "0",
            })
            process = subprocess.Popen([str(project / "launch-macos.command")],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, env=environment, text=True)
            try:
                for _ in range(200):
                    if arguments.exists() or process.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(arguments.exists(), "Browser was not opened")
                options = arguments.read_text().splitlines()
                request = Request(options[1] + "api/session", data=b"{}", method="POST")
                with urlopen(request, timeout=5) as response:
                    session = json.load(response)
                session_root = Path(session["session_root"])
                request = Request(options[1] + "api/session/close",
                                  data=json.dumps({"session_id": session["session_id"],
                                                   "token": session["token"]}).encode("utf-8"),
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, 200)
                stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, stdout + stderr)
                self.assertFalse(session_root.exists())
                self.assertFalse(session_root.parent.exists())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.communicate(timeout=15)

    def import_pool(self, token, payload):
        status, started = self.request("POST", "/api/import", payload, token)
        self.assertEqual(status, 202)
        self.assertEqual(started["status"], "running")
        for _ in range(200):
            status, state = self.request("GET", "/api/status/import", token=token)
            if state["status"] in ("complete", "failed", "cancelled"):
                return status, state
            time.sleep(0.01)
        self.fail("Pool import did not reach a terminal state")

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

    def test_native_folder_selection_requires_session_and_explicit_authorization(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original.png"
            Image.new("RGB", (4, 4), (20, 40, 80)).save(source)
            original_bytes = source.read_bytes()
            nested = Path(directory) / "nested"
            nested.mkdir()
            Image.new("RGB", (4, 4), (80, 40, 20)).save(nested / "nested.png")
            with patch("photomosaic.server.sys.platform", "darwin"), patch.object(
                    self.backend, "_run_cancellable") as dialog:
                dialog.side_effect = [
                    subprocess.CompletedProcess([], 0, directory + "\n", ""),
                    subprocess.CompletedProcess([], 0, "\n", ""),
                    subprocess.CompletedProcess([], 1, "", ""),
                    OSError("unavailable"),
                ]
                status, _ = self.request("POST", "/api/choose-folder", {})
                self.assertEqual(status, 400)
                status, _ = self.request("POST", "/api/choose-folder", {}, token,
                                         origin="https://evil.example")
                self.assertEqual(status, 403)
                dialog.assert_not_called()
                status, _ = self.request("POST", "/api/choose-folder", {"path": directory}, token)
                self.assertEqual(status, 400)
                dialog.assert_not_called()
                status, result = self.request("POST", "/api/choose-folder", {}, token)
                self.assertEqual((status, result["path"]), (200, directory))
                status, _ = self.request("POST", "/api/import", {"paths": [directory]}, token)
                self.assertEqual(status, 400)
                status, root = self.request("POST", "/api/authorize-folder", {
                    "folder": directory, "recursive": False,
                }, token)
                self.assertEqual(status, 200)
                self.assertFalse(root["recursive"])
                status, imported = self.import_pool(token, {"paths": [directory]})
                self.assertEqual(status, 200)
                self.assertEqual(imported["status"], "complete")
                self.assertEqual([item["path"] for item in imported["result"]["inventory"]],
                                 [str(source.resolve())])
                self.assertEqual(source.read_bytes(), original_bytes)
                self.assertFalse((Path(session["session_root"]) / "uploads").exists())
                status, result = self.request("POST", "/api/choose-folder", {}, token)
                self.assertEqual((status, result["path"]), (200, None))
                status, result = self.request("POST", "/api/choose-folder", {}, token)
                self.assertEqual(status, 400)
                self.assertIn("manually", result["error"])
                status, result = self.request("POST", "/api/choose-folder", {}, token)
                self.assertEqual(status, 400)
                self.assertIn("unavailable", result["error"])
        with patch("photomosaic.server.sys.platform", "other"):
            status, result = self.request("POST", "/api/choose-folder", {}, token)
            self.assertEqual(status, 400)
            self.assertIn("macOS", result["error"])

    def test_photos_album_chooser_requires_session_and_never_accepts_an_album_id(self):
        session = self.create_session()
        token = session["token"]
        with patch("photomosaic.server.sys.platform", "darwin"), patch.object(
                self.backend, "_run_cancellable") as dialog:
            dialog.side_effect = [
                subprocess.CompletedProcess([], 0, "private-album-id\nHoliday\n", ""),
                subprocess.CompletedProcess([], 0, "\n", ""),
                subprocess.CompletedProcess([], 0, "NO_ALBUMS\n", ""),
                subprocess.CompletedProcess([], 1, "", ""),
            ]
            status, _ = self.request("POST", "/api/choose-photos-album", {})
            self.assertEqual(status, 400)
            status, _ = self.request("POST", "/api/choose-photos-album", {"id": "other"}, token)
            self.assertEqual(status, 400)
            dialog.assert_not_called()
            status, result = self.request("POST", "/api/choose-photos-album", {}, token)
            self.assertEqual(status, 200)
            self.assertEqual(result["album"]["name"], "Holiday")
            self.assertNotIn("private-album-id", json.dumps(result))
            chosen = self.backend.sessions[session["session_id"]].photos_album
            self.assertEqual(chosen["id"], "private-album-id")
            self.assertEqual(chosen["token"], result["album"]["token"])
            status, result = self.request("POST", "/api/choose-photos-album", {}, token)
            self.assertEqual((status, result["album"]), (200, None))
            self.assertEqual(chosen, self.backend.sessions[session["session_id"]].photos_album)
            status, result = self.request("POST", "/api/choose-photos-album", {}, token)
            self.assertEqual(status, 400)
            self.assertIn("No user-created", result["error"])
            status, result = self.request("POST", "/api/choose-photos-album", {}, token)
            self.assertEqual(status, 400)
            self.assertIn("Privacy & Security", result["error"])
        with patch("photomosaic.server.sys.platform", "other"):
            status, result = self.request("POST", "/api/choose-photos-album", {}, token)
            self.assertEqual(status, 400)
            self.assertIn("macOS", result["error"])

    def test_photos_import_requires_selected_session_and_consent_and_cleans_up(self):
        session = self.create_session()
        other = self.create_session()
        token = session["token"]
        stored = self.backend.sessions[session["session_id"]]
        stored.photos_album = {"id": "album-id", "name": "Trip", "token": "selected-token"}

        def photos_script(script, *arguments, **kwargs):
            self.assertIsNotNone(kwargs.get("cancellation"))
            if script == server_module.PHOTOS_ALBUM_ITEMS:
                self.assertEqual(arguments, ("album-id",))
                return "good\nbad"
            self.assertEqual(script, server_module.PHOTOS_EXPORT_ITEM)
            if arguments[0] == "bad":
                return "TOO_LARGE"
            Image.new("RGB", (5, 5), (10, 20, 30)).save(Path(arguments[1]) / "original.png")
            return "OK"

        with patch("photomosaic.server.sys.platform", "darwin"), patch.object(
                self.backend, "_photos_script", side_effect=photos_script):
            status, _ = self.request("POST", "/api/import-photos-album", {
                "album_token": "selected-token", "copy_consent": True,
            }, other["token"])
            self.assertEqual(status, 400)
            status, _ = self.request("POST", "/api/import-photos-album", {
                "album_token": "selected-token", "copy_consent": False,
            }, token)
            self.assertEqual(status, 400)
            status, _ = self.request("POST", "/api/import-photos-album", {
                "album_token": "different", "copy_consent": True,
            }, token)
            self.assertEqual(status, 400)
            status, started = self.request("POST", "/api/import-photos-album", {
                "album_token": "selected-token", "copy_consent": True,
                "include_duplicates": True,
            }, token)
            self.assertEqual((status, started["job_id"]), (202, "import"))
            for _ in range(200):
                _, job = self.request("GET", "/api/status/import", token=token)
                if job["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(job["status"], "complete", job)
            self.assertEqual(job["result"]["usable_count"], 1)
            self.assertEqual(len(job["result"]["inventory"]), 2)
            self.assertIn("100 MB", job["result"]["inventory"][1]["error"]["message"])
            original = Path(job["result"]["inventory"][0]["path"])
            self.assertTrue(original.is_file())
            self.assertTrue(original.is_relative_to(Path(session["session_root"]).resolve()))
            status, _ = self.request("DELETE", f"/api/session/{session['session_id']}", token=token)
            self.assertEqual(status, 200)
            self.assertFalse(original.exists())

    def test_photos_album_limit_is_checked_before_copying(self):
        session = self.create_session()
        token = session["token"]
        stored = self.backend.sessions[session["session_id"]]
        stored.photos_album = {"id": "album-id", "name": "Large", "token": "selected-token"}
        with patch("photomosaic.server.sys.platform", "darwin"), patch.object(
                self.backend, "_photos_script", return_value="\n".join(str(item) for item in range(1501))) as script:
            status, _ = self.request("POST", "/api/import-photos-album", {
                "album_token": "selected-token", "copy_consent": True,
            }, token)
            self.assertEqual(status, 202)
            for _ in range(200):
                _, job = self.request("GET", "/api/status/import", token=token)
                if job["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(job["status"], "failed")
            self.assertIn("limit is 1500", job["error"]["message"])
            script.assert_called_once()
            self.assertEqual(script.call_args.args,
                             (server_module.PHOTOS_ALBUM_ITEMS, "album-id"))
            self.assertIsNotNone(script.call_args.kwargs.get("cancellation"))
            self.assertFalse((Path(session["session_root"]) / "uploads").exists())

    def test_cancelled_photos_import_removes_partial_copies(self):
        session = self.create_session()
        token = session["token"]
        stored = self.backend.sessions[session["session_id"]]
        stored.photos_album = {"id": "album-id", "name": "Trip", "token": "selected-token"}
        started = threading.Event()
        release = threading.Event()

        def photos_script(script, *arguments, **kwargs):
            if script == server_module.PHOTOS_ALBUM_ITEMS:
                return "good"
            started.set()
            self.assertTrue(release.wait(5))
            Image.new("RGB", (5, 5), (10, 20, 30)).save(Path(arguments[1]) / "original.png")
            return "OK"

        with patch("photomosaic.server.sys.platform", "darwin"), patch.object(
                self.backend, "_photos_script", side_effect=photos_script):
            try:
                status, _ = self.request("POST", "/api/import-photos-album", {
                    "album_token": "selected-token", "copy_consent": True,
                }, token)
                self.assertEqual(status, 202)
                self.assertTrue(started.wait(5))
                stored.import_cancellation.set()
                release.set()
                stored.import_job["thread"].join(timeout=5)
                self.assertEqual(stored.import_job["status"], "cancelled")
                self.assertEqual(list((stored.root / "uploads").rglob("*.png")), [])
                self.assertEqual(stored.upload_original_names, {})
            finally:
                release.set()

    def test_photos_import_stops_before_export_when_session_storage_is_full(self):
        session = self.create_session()
        token = session["token"]
        stored = self.backend.sessions[session["session_id"]]
        stored.photos_album = {"id": "album-id", "name": "Trip", "token": "selected-token"}
        with patch("photomosaic.server.sys.platform", "darwin"), patch(
                "photomosaic.server.MAX_SESSION_BYTES", 1), patch.object(
                self.backend, "_photos_script", return_value="good") as script:
            status, _ = self.request("POST", "/api/import-photos-album", {
                "album_token": "selected-token", "copy_consent": True,
            }, token)
            self.assertEqual(status, 202)
            stored.import_job["thread"].join(timeout=5)
            self.assertEqual(stored.import_job["status"], "failed")
            self.assertIn("storage", stored.import_job["error"]["message"])
            script.assert_called_once()
            self.assertEqual(script.call_args.args,
                             (server_module.PHOTOS_ALBUM_ITEMS, "album-id"))
            self.assertIsNotNone(script.call_args.kwargs.get("cancellation"))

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

        status, import_state = self.import_pool(token, {"uploaded_paths": uploaded_paths,
                                "include_duplicates": True})
        self.assertEqual(status, 200)
        self.assertEqual(import_state["status"], "complete")
        self.assertEqual(import_state["completed"], import_state["total"])
        imported = import_state["result"]
        self.assertEqual(imported["usable_count"], 2)
        candidates = [item["id"] for item in imported["inventory"] if item["included"]]

        status, started = self.request("POST", "/api/compare", {
            "candidate_ids": candidates,
            "width": 32,
            "height": 32,
            "tile_shape": "4:3",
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
        self.assertEqual(polled["result"]["results"][0]["layout"]["tile_shape"], "4:3")
        self.assertEqual(polled["result"]["rmse_warning_state"], "provisional")
        self.assertEqual(polled["result"]["rmse_warning_threshold"], 20.0)
        self.assertIn("cost_version", polled["result"]["results"][0])

        target_id = polled["result"]["results"][0]["target_id"]
        status, preview = self.request("POST", "/api/preview", {
            "comparison_job_id": job_id,
            "target_id": target_id,
            "width": 32,
            "height": 32,
            "tile_shape": "4:3",
            "blend": 0.0,
            "dpi": 300,
        }, token)
        self.assertEqual(status, 200)
        self.assertEqual(preview["layout"]["tile_shape"], "4:3")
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
            status, import_state = self.import_pool(token, {"uploaded_paths": uploaded_paths,
                                                            "include_duplicates": True})
            self.assertEqual(status, 200)
            imported = import_state["result"]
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

        status, import_again = self.import_pool(token, {"uploaded_paths": uploaded_paths,
                                "include_duplicates": True})
        self.assertEqual(status, 200)
        self.assertEqual(import_again["status"], "complete")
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
            status, import_state = self.import_pool(token, {"paths": [str(root)]})
            self.assertEqual(status, 200)
            imported = import_state["result"]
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

    def test_candidate_thumbnail_requires_session_and_active_pool_member(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory) / "photo.png"
            Image.new("RGB", (24, 32), (40, 60, 80)).save(photo)
            status, _ = self.request("POST", "/api/authorize-folder",
                                     {"folder": directory}, token)
            self.assertEqual(status, 200)
            status, imported = self.import_pool(token, {"paths": [str(photo)]})
            self.assertEqual(status, 200)
            source_id = imported["result"]["inventory"][0]["id"]

            status, unauthorized = self.request("GET", f"/api/thumbnail/{source_id}")
            self.assertEqual(status, 400)
            self.assertIn("Session token", unauthorized["error"])

            status, thumbnail = self.request(
                "GET", f"/api/thumbnail/{source_id}?tile_shape=4%3A3", token=token,
            )
            self.assertEqual(status, 200)
            self.assertTrue(thumbnail.startswith(b"\x89PNG\r\n\x1a\n"))
            from io import BytesIO
            with Image.open(BytesIO(thumbnail)) as image:
                self.assertGreater(image.width, image.height)
                self.assertAlmostEqual(image.width / image.height, 4 / 3)

            status, missing = self.request("GET", "/api/thumbnail/not-in-this-pool", token=token)
            self.assertEqual(status, 400)
            self.assertIn("unavailable", missing["error"])

    def test_initial_fixed_crop_uses_preview_rotation_for_selected_tile_aspect(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory) / "photo.png"
            Image.new("RGB", (600, 300), (40, 60, 80)).save(photo)
            status, _ = self.request("POST", "/api/authorize-folder",
                                     {"folder": directory}, token)
            self.assertEqual(status, 200)
            status, imported = self.import_pool(token, {"paths": [str(photo)]})
            self.assertEqual(status, 200)
            source_id = imported["result"]["inventory"][0]["id"]
            crop = {"source_id": source_id, "tile_aspect": 3 / 4,
                    "tile_fit_mode": "fill", "crop_x": 0, "crop_y": 1 / 6,
                    "crop_width": 1, "crop_height": 2 / 3}
            status, applied = self.request("POST", "/api/source/crop", crop, token)
            self.assertEqual(status, 200, applied)
            self.assertEqual(applied["crop_orientation"]["crop_mode"], "fixed")

            status, rotated = self.request("POST", "/api/source/rotation",
                                           {"source_id": source_id, "quarter_turns": 0}, token)
            self.assertEqual(status, 200, rotated)
            status, rejected = self.request("POST", "/api/source/crop", crop, token)
            self.assertEqual(status, 400, rejected)
            self.assertIn("aspect", rejected["error"])

            crop.update(crop_x=5 / 16, crop_y=0, crop_width=3 / 8, crop_height=1)
            status, applied = self.request("POST", "/api/source/crop", crop, token)
            self.assertEqual(status, 200, applied)
            self.assertEqual(applied["crop_orientation"]["rotation_mode"], "explicit")
            self.assertEqual(applied["crop_orientation"]["effective_rotation_quarter_turns"], 0)

    def test_import_status_preserves_individual_file_errors(self):
        session = self.create_session()
        token = session["token"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / "good.png"
            bad = root / "bad.png"
            Image.new("RGB", (8, 8), (40, 60, 80)).save(good)
            bad.write_bytes(b"not an image")
            status, authorized = self.request("POST", "/api/authorize-folder",
                                              {"folder": str(root)}, token)
            self.assertEqual(status, 200)
            status, started = self.request("POST", "/api/import",
                                           {"paths": [str(good), str(bad)]}, token)
            self.assertEqual(status, 202)
            self.assertEqual(started["total"], 2)
            for _ in range(200):
                status, state = self.request("GET", "/api/status/import", token=token)
                if state["status"] in ("complete", "failed", "cancelled"):
                    break
                time.sleep(0.01)
        self.assertEqual(state["status"], "complete", state)
        self.assertEqual(state["completed"], 2)
        self.assertEqual(state["stage"], "complete")
        inventory = state["result"]["inventory"]
        self.assertEqual(len(inventory), 2)
        self.assertEqual(sum(item["success"] for item in inventory), 1, inventory)
        self.assertTrue(any(item["error"] for item in inventory))


if __name__ == "__main__":
    unittest.main()
