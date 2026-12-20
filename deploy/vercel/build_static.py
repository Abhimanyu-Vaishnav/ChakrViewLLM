"""Generate standalone Vercel frontend (index.html + readme.html) from web_ui.py.

No fake browser-side replies: if no real ChakrView backend is connected/available,
show 'No model available' and reply 'Model is not available right now. Please try again later.'
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))

import web_ui as w

BACKEND_GUARD_JS = r"""
const __origFetch = window.fetch;
window.fetch = async function(url, opts) {
  try {
    const r = await __origFetch(url, opts);
    if (r.ok) return r;
    throw new Error('backend_unavailable');
  } catch (e) {
    if (url === '/api/status') {
      return new Response(JSON.stringify({
        device: 'offline',
        learned: 0,
        active_model: '',
        models: ['No model available'],
        active_file: ''
      }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    }
    if (url === '/api/feedback' || url === '/api/file/clear') {
      return new Response(JSON.stringify({ ok: false, error: 'backend_unavailable' }), { status: 503, headers: { 'Content-Type': 'application/json' } });
    }
    if (url === '/api/chat' || url === '/api/file' || url === '/api/model') {
      return new Response(JSON.stringify({
        ok: false,
        reply: 'Model is not available right now. Please try again later.',
        message: 'Model is not available right now. Please try again later.',
        tag: 'Model Unavailable',
        meta: {
          steps: ['No live ChakrView backend is currently reachable.'],
          confidence: 0,
          tokens: 0,
          elapsed_ms: 0,
          tps: 0
        }
      }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    }
    throw e;
  }
};
"""


def main():
    out_dir = Path(__file__).resolve().parent
    html = w.HTML_PAGE.replace("<script>", "<script>" + BACKEND_GUARD_JS, 1)
    html = html.replace('href="/readme"', 'href="/readme.html"').replace("window.open('/readme'", "window.open('/readme.html'")
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    readme = w.README_HTML.replace('href="/"', 'href="/index.html"')
    (out_dir / "readme.html").write_text(readme, encoding="utf-8")

    assert re.search(r"<script>[\s\S]*</script>", html)
    print("Generated strict backend-only deploy/vercel/index.html and readme.html")


if __name__ == "__main__":
    main()
