"""Tiny local stand-in for uzse.uz used ONLY by tests.

It serves the two pages saved by hand on 2026-11-21 (data/pilot/*.html). The only edits are
(1) the form action and links point back to this server and (2) the two date inputs show the
dates from the query string, like the real server does. Row data are untouched.
"""

import re
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PILOT = Path(__file__).resolve().parents[1] / "data" / "pilot"
PAGES = {
    "UZ7043200003": PILOT / "urts_manual_save_2026-11-21.html",
    "UZ7001560000": PILOT / "agba_manual_save_2026-11-21.html",
}


COVER_BUTTON = False  # tests set this to put an invisible layer over the page (a pop-up that blocks clicks)


def _page_for(query):
    isin = (query.get("isu_cd") or [""])[0]
    if isin not in PAGES:
        return None
    html = PAGES[isin].read_text(encoding="utf-8")
    html = re.sub(r"https?://(?:www\.)?uzse\.uz/isu_infos/STK", "/isu_infos/STK", html)
    for key, field in (("begin_date", "begin-date"), ("end_date", "end-date")):
        if key in query:
            html = re.sub(
                rf'(<input id="{field}"[^>]*?value=")[^"]*(")', rf"\g<1>{query[key][0]}\g<2>", html, count=1
            )
    if COVER_BUTTON:
        html = html.replace("</body>", '<div style="position:fixed;inset:0;z-index:2147483647"></div></body>')
    return html.encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        parsed = urlparse(self.path)
        body = _page_for(parse_qs(parsed.query)) if parsed.path == "/isu_infos/STK" else None
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body or b"not found")

    def log_message(self, *args):  # keep test output quiet
        pass


def start_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/isu_infos/STK"
