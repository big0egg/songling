"""Loopback-only read-only index and bounded frame cache for the browser player."""

import re
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore, Lock
from urllib.parse import urlsplit

from paint.frames import read_json
from visual.episodes import details, discover
from visual.player import Playback, encode, template


def create_server(entries, port, **options):
    if not entries:
        raise ValueError("没有可播放的已归档轨迹，请检查 --runs-root 和 --inference-root")
    page = template().replace("<!--FRAMES-->", "").replace("<!--META-->", "null").encode()
    catalog = encode([dict(info, id=i) for i, (_, info) in enumerate(entries)]).encode()
    lock = Lock()
    workers = BoundedSemaphore(3)

    @lru_cache(maxsize=2)
    def episode(index):
        return Playback(entries[index][0], **options)

    @lru_cache(maxsize=64)
    def payload(index, offset):
        with lock:
            source = episode(index)
        if offset >= len(source.frames):
            raise IndexError
        return encode(source.payload(offset)).encode()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, status=200, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                self.route()
            except (BrokenPipeError, ConnectionResetError):
                pass  # The user scrubbed past a frame or closed the tab.

        def route(self):
            port = self.server.server_port
            if self.headers.get("Host") not in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            ):
                return self.respond(b"{}", 403)
            path = urlsplit(self.path).path
            if path == "/":
                return self.respond(page, content_type="text/html")
            if path == "/api/catalog":
                return self.respond(catalog)
            # URLs address only indices from the catalog. No user-provided file paths.
            match = re.fullmatch(r"/api/(episode|frame)/([0-9]{1,9})(?:/([0-9]{1,9}))?", path)
            if not match:
                return self.respond(b"{}", 404)
            kind, index, offset = match.groups()
            index = int(index)
            if (kind == "frame") != (offset is not None) or index >= len(entries):
                return self.respond(b"{}", 404)
            try:
                with workers:
                    if kind == "frame":
                        data = payload(index, int(offset))
                    else:
                        with lock:
                            source = episode(index)
                        data = encode({"meta": source.meta, "frames": source.frames}).encode()
            except IndexError:
                return self.respond(b"{}", 404)
            except (KeyError, OSError, ValueError, TypeError, ImportError) as exc:
                return self.respond(encode({"error": str(exc)}).encode(), 422)
            self.respond(data)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(args, root, options):
    if root is None:
        entries = discover(args.runs_root, args.inference_root)
    else:
        entries = [(root, details(read_json(root / "metadata.json")))]
    with create_server(entries, args.port, **options) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"已索引 {len(entries)} 条轨迹 · {url} · Ctrl+C 退出", flush=True)
        if args.open is not False:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
