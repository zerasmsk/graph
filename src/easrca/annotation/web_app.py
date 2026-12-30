"""Zero-dependency local HTTP web application for blind dual-assessor pilot labeling."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>EASRCA Blind Evidence Sufficiency Annotation</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 980px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
  .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 20px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
  pre { background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 6px; overflow-x: auto; font-size: 13px; line-height: 1.45; white-space: pre-wrap; }
  .btns button { padding: 10px 18px; margin-right: 10px; border-radius: 6px; border: none; font-weight: 600; cursor: pointer; }
  .suff { background: #16a34a; color: white; }
  .insuff { background: #dc2626; color: white; }
  .undec { background: #ca8a04; color: white; }
  select, input { padding: 8px; border-radius: 6px; border: 1px solid #94a3b8; }
</style>
</head>
<body>
  <h2>EASRCA Blind Evidence-Sufficiency Pilot</h2>
  <div class="card">
    <label><strong>Assessor ID:</strong>
      <select id="assessor" onchange="loadState()">
        <option value="assessor_1">Assessor 1</option>
        <option value="assessor_2">Assessor 2</option>
      </select>
    </label>
    <span id="progress" style="margin-left: 18px; font-weight: 600;"></span>
  </div>
  <div class="card">
    <h3 id="itemTitle">Loading...</h3>
    <pre id="evidenceBox"></pre>
    <div style="margin: 12px 0;">
      <label>Suspected Root Cause (optional check): <select id="suspectedSvc"></select></label>
    </div>
    <div class="btns">
      <button class="suff" onclick="submitLabel('sufficient')">Sufficient</button>
      <button class="insuff" onclick="submitLabel('insufficient')">Insufficient</button>
      <button class="undec" onclick="submitLabel('undecided')">Undecided</button>
      <button onclick="prevItem()">Previous</button>
      <button onclick="nextItem()">Next</button>
    </div>
  </div>
<script>
let items = [];
let labels = {};
let idx = 0;

async function loadState() {
  const assessor = document.getElementById('assessor').value;
  const r1 = await fetch('/api/items');
  items = await r1.json();
  const r2 = await fetch('/api/labels?assessor=' + assessor);
  labels = await r2.json();
  render();
}

function render() {
  if (!items.length) return;
  const it = items[idx];
  const cur = labels[it.blind_id] ? labels[it.blind_id].label : 'UNLABELED';
  document.getElementById('progress').textContent =
    `Labeled: ${Object.keys(labels).length} / ${items.length} | Current [${idx+1}/${items.length}]: ${cur}`;
  document.getElementById('itemTitle').textContent = `Item ${it.blind_id}`;
  document.getElementById('evidenceBox').textContent = it.rendered_evidence;
  const sel = document.getElementById('suspectedSvc');
  sel.innerHTML = '<option value="">-- none / unsure --</option>' +
    it.candidate_services.map(s => `<option value="${s}">${s}</option>`).join('');
}

async function submitLabel(lbl) {
  const assessor = document.getElementById('assessor').value;
  const it = items[idx];
  const svc = document.getElementById('suspectedSvc').value;
  await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({assessor, blind_id: it.blind_id, label: lbl, suspected_service: svc})
  });
  labels[it.blind_id] = {label: lbl, suspected_service: svc};
  if (idx < items.length - 1) idx++;
  render();
}
function prevItem() { if (idx > 0) { idx--; render(); } }
function nextItem() { if (idx < items.length - 1) { idx++; render(); } }
loadState();
</script>
</body>
</html>
"""


def serve_pilot_annotation_ui(pilot_dir: str | Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start local web server serving `blind_items_for_assessors.json` and saving ratings."""
    pdir = Path(pilot_dir)
    items_path = pdir / "blind_items_for_assessors.json"
    if not items_path.exists():
        raise FileNotFoundError(f"Missing {items_path}. Generate pilot first.")

    items_bytes = items_path.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_TEMPLATE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/items":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(items_bytes)
            elif parsed.path == "/api/labels":
                qs = parse_qs(parsed.query)
                assessor = qs.get("assessor", ["assessor_1"])[0]
                safe_name = "assessor_1" if assessor not in ("assessor_1", "assessor_2") else assessor
                lpath = pdir / f"{safe_name}_ratings.json"
                data = lpath.read_bytes() if lpath.exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/save":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            assessor = payload.get("assessor", "assessor_1")
            safe_name = "assessor_1" if assessor not in ("assessor_1", "assessor_2") else assessor
            lpath = pdir / f"{safe_name}_ratings.json"
            cur = json.loads(lpath.read_text(encoding="utf-8")) if lpath.exists() else {}
            cur[payload["blind_id"]] = {
                "label": payload["label"],
                "suspected_service": payload.get("suspected_service", ""),
            }
            lpath.write_text(json.dumps(cur, indent=2), encoding="utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer((host, port), Handler)
    print(f"Annotation UI running at http://{host}:{port} (Pilot dir: {pdir})")
    server.serve_forever()
