"""Serve local MobileCLIP run summaries and live progress in a browser."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PAGE = Path(__file__).with_name("eval_dashboard.html")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def latest_progress(path):
    try:
        lines = path.read_bytes().splitlines(keepends=True)
    except FileNotFoundError:
        return {}
    return next((json.loads(line) for line in reversed(lines) if line.endswith(b"\n")), {})


def run_history(root):
    history = []
    for run in sorted(root.glob("mobileclip-zero-shot-*"), reverse=True):
        status = read_json(run / "status.json")
        if not status:
            continue
        progress = latest_progress(run / "progress.jsonl")
        summary = read_json(run / "summary.json") if status["state"] == "completed" else {}
        history.append({
            "id": run.name,
            "state": status["state"],
            "started_at": status["started_at"],
            "processed": summary.get("n", progress.get("processed", 0)),
            "total": summary.get("n", progress.get("total", 1500)),
            "confusion_matrix": summary.get("confusion_matrix", progress.get("confusion_matrix")),
        })
    return history


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed_hosts:
            self.send_error(403)
            return
        if self.path == "/":
            payload, content_type = self.server.page, "text/html"
        elif self.path == "/api/runs":
            payload = json.dumps(run_history(self.server.runs)).encode("utf-8")
            content_type = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_request(self, code="-", size="-"):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        port = server.server_port
        server.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        server.runs = args.root.resolve() / "runs"
        server.page = PAGE.read_bytes()
        print(f"Dashboard: http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
