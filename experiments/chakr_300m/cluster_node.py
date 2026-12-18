"""Lightweight distributed worker/coordinator node for ChakrView (Phase 4)."""
import argparse
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer


class NodeHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "node": "chakrview-worker"}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/task":
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            q = data.get("query", "")
            resp = {"status": "done", "result": f"Processed on worker: {q}"}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())
        else:
            self.send_response(404)
            self.end_headers()


def dispatch_task(nodes: list, query: str) -> dict:
    """Try each worker node in order; automatically failover if a node is offline."""
    for url in nodes:
        try:
            req = urllib.request.Request(
                f"{url.rstrip('/')}/task",
                data=json.dumps({"query": query}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
    return {"status": "error", "result": "All worker nodes unreachable."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    print(f"ChakrView cluster worker listening on {args.host}:{args.port}")
    HTTPServer((args.host, args.port), NodeHandler).serve_forever()


if __name__ == "__main__":
    main()
