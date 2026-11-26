"""Exercise interrupted HTTP ranges, persistent resume, and range rejection."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import tempfile
import threading

from fetch_checkpoint import download_ranges


PAYLOAD = bytes(range(256)) * 2048
CALLS = []
FAILED_ONCE = False
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global FAILED_ONCE
        start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        with LOCK:
            CALLS.append((start, end))
            interrupt = not FAILED_ONCE and start == 0 and self.path != "/bad"
            if interrupt:
                FAILED_ONCE = True
        body = PAYLOAD[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start + int(self.path == '/bad')}-{end}/{len(PAYLOAD)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if interrupt:
            self.wfile.write(body[:len(body) // 2])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.connection.close()
        else:
            self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    expected = {"size_bytes": len(PAYLOAD), "sha256": hashlib.sha256(PAYLOAD).hexdigest()}
    try:
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "checkpoint.part"
            url = f"http://127.0.0.1:{server.server_port}/data"
            download_ranges(url, partial, expected, chunk_bytes=65536)
            assert partial.read_bytes() == PAYLOAD and FAILED_ONCE
            calls = len(CALLS)
            download_ranges(url, partial, expected, chunk_bytes=65536)
            assert len(CALLS) == calls
            marker = partial.with_suffix(partial.suffix + ".ranges.json")
            saved = json.loads(marker.read_text())
            saved["completed"].remove(0)
            marker.write_text(json.dumps(saved))
            with partial.open("r+b") as stream:
                stream.write(bytes(65536))
            download_ranges(url, partial, expected, chunk_bytes=65536)
            assert len(CALLS) == calls + 1 and partial.read_bytes() == PAYLOAD
            rejected = False
            try:
                download_ranges(url.replace("/data", "/bad"), Path(directory) / "bad.part", expected, chunk_bytes=65536)
            except ValueError:
                rejected = True
            assert rejected
    finally:
        server.shutdown()
        server.server_close()
    print("DOWNLOAD_INTERRUPT_RESUME_AND_RANGE_VALIDATION_OK")


if __name__ == "__main__":
    main()
