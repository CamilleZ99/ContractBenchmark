"""Serve the annotation platform and receive submitted CSV/metadata files.

Usage:
  python scripts/annotation_submission_server.py --platform pilot --port 8766
  python scripts/annotation_submission_server.py --platform full --port 8765

Submitted files are written to data/data_for_validation/submissions/<platform>/.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_PLATFORMS = {
    "full": PROJECT_ROOT / "data" / "data_for_validation" / "annotation_platform",
    "pilot": PROJECT_ROOT / "data" / "data_for_validation" / "annotation_platform_pilot",
}
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "data_for_validation" / "submissions"


def next_expert_label(output_dir: Path) -> str:
    max_seen = 0
    if output_dir.exists():
        for path in output_dir.glob("expert*_expert_annotation.*"):
            prefix = path.name.split("_", 1)[0]
            if prefix.startswith("expert") and prefix[6:].isdigit():
                max_seen = max(max_seen, int(prefix[6:]))
    return f"expert{max_seen + 1:03d}"


def safe_timestamp(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in (value or "no_time"))
    return cleaned.strip("_")[:80] or "no_time"


def safe_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in (value or "anonymous"))
    return cleaned.strip("_")[:80] or "anonymous"


def make_handler(platform_dir: Path, output_dir: Path):
    class AnnotationHandler(BaseHTTPRequestHandler):
        server_version = "AnnotationSubmissionServer/1.0"

        def _send(self, code: int, body: bytes, content_type: str = "text/plain; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def _static_path(self) -> Path | None:
            raw_path = unquote(self.path.split("?", 1)[0])
            if raw_path in ("", "/"):
                raw_path = "/index.html"
            rel = raw_path.lstrip("/").replace("/", "\\")
            candidate = (platform_dir / rel).resolve()
            try:
                candidate.relative_to(platform_dir.resolve())
            except ValueError:
                return None
            return candidate

        def do_GET(self) -> None:  # noqa: N802
            path = self._static_path()
            if path is None or not path.is_file():
                self._send(404, b"File not found")
                return
            content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self._send(200, path.read_bytes(), content_type)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/submit-annotation":
                self._send_json(404, {"ok": False, "error": "Unknown endpoint"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                csv_content = payload["csv_content"]
                metadata_content = payload["metadata_content"]
                output_dir.mkdir(parents=True, exist_ok=True)
                expert_label = next_expert_label(output_dir)
                annotator_name = safe_name(payload.get("annotator_name", "anonymous"))
                submitted_at = safe_timestamp(payload.get("submitted_at", "no_time"))
                base_filename = f"{expert_label}_{annotator_name}_{submitted_at}"
                csv_filename = f"{base_filename}_expert_annotation.csv"
                metadata_filename = f"{base_filename}_expert_metadata.json"
                csv_path = output_dir / csv_filename
                metadata_path = output_dir / metadata_filename
                csv_path.write_text(csv_content, encoding="utf-8-sig", newline="")
                metadata_path.write_text(metadata_content, encoding="utf-8")

                self._send_json(
                    200,
                    {
                        "ok": True,
                        "csv_path": str(csv_path),
                        "metadata_path": str(metadata_path),
                    },
                )
            except Exception as exc:  # pragma: no cover - defensive server path
                self._send_json(400, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} - {fmt % args}")

    return AnnotationHandler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=sorted(VALID_PLATFORMS), default="pilot")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()

    platform_dir = VALID_PLATFORMS[args.platform]
    output_dir = args.output_root / args.platform
    handler = make_handler(platform_dir, output_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {platform_dir}")
    print(f"Receiving submissions in {output_dir}")
    print(f"Open http://{args.host}:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
