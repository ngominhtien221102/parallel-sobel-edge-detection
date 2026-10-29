# Static server with COOP/COEP headers so performance.now() is not coarsened.
# Usage: python3 demo/serve.py [port]  ->  http://localhost:8765/demo/

import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
print(f"Open http://localhost:{port}/demo/")
http.server.ThreadingHTTPServer(("", port), Handler).serve_forever()
