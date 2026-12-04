"""Explicit real-browser integration check; not a replacement for core tests."""

import hashlib
import json
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from src import project as solution


class BrowserTests(unittest.TestCase):
    def test_javascript_archive_and_raw_evidence(self):
        root = Path(__file__).resolve().parents[1]
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(root / "site")))
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with TemporaryDirectory() as tmp:
                panel = solution.collect_history(f"http://127.0.0.1:{server.server_port}/", tmp)
                self.assertEqual(panel.groupby("product_id").size().tolist(), [84, 84])
                self.assertEqual(set(panel.source_kind), {"teaching_fixture"})
                manifests = list(Path(tmp).glob("*/manifest.json"))
                self.assertEqual(len(manifests), 1)
                manifest = json.loads(manifests[0].read_text())
                self.assertGreater(len(manifest["captures"]), 1)
                for capture in manifest["captures"]:
                    capture_path = Path(capture["path"])
                    if not capture_path.is_absolute():
                        capture_path = manifests[0].parent / capture_path
                    self.assertEqual(hashlib.sha256(capture_path.read_bytes()).hexdigest(), capture["sha256"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
