"""Generate standalone interactive Vercel frontend (index.html + readme.html) from web_ui.py."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))

import web_ui as w

FALLBACK_JS = r"""
const __origFetch = window.fetch;
window.fetch = async function(url, opts) {
  try {
    const r = await __origFetch(url, opts);
    if (r.ok) return r;
    throw new Error('backend_offline');
  } catch (e) {
    if (url === '/api/status') {
      return new Response(JSON.stringify({
        device: 'browser',
        learned: 3,
        active_model: 'ChakrView Web Preview',
        models: ['ChakrView Web Preview', 'chakr_300m_int8.pt (Backend)'],
        active_file: ''
      }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    }
    if (url === '/api/feedback' || url === '/api/file/clear') {
      return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    }
    if (url === '/api/chat') {
      const body = JSON.parse((opts && opts.body) || '{}');
      const raw = (body.q || '').trim();
      const low = raw.toLowerCase();
      let reply = '', tag = 'ChakrView Web Preview', conf = 95;
      const hj = raw.match(/(\d+(?:\.\d+)?)\s+me\s+(\d+(?:\.\d+)?)\s+jod/i);
      const m = raw.match(/(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)/);
      if (hj) {
        const res = Number(hj[1]) + Number(hj[2]);
        reply = `Iska result ${hj[1]} + ${hj[2]} hai **${res}**.`;
        tag = 'Tool • Hinglish Math'; conf = 100;
      } else if (m) {
        const a = Number(m[1]), b = Number(m[3]), op = m[2];
        const res = op === '+' ? a + b : op === '-' ? a - b : op === '*' ? a * b : (b !== 0 ? a / b : 'undefined');
        reply = `The result of ${m[1]} ${op} ${m[3]} is **${res}**.`;
        tag = 'Tool • Exact Math'; conf = 100;
      } else if (/joke|funny|hasao|sunao/i.test(low)) {
        reply = /ek|sunao|hasao|hai/i.test(low)
          ? "Ek programmer ne fridge khola aur bola: 'Error 404: Khana not found!'"
          : "Why do programmers prefer dark mode? Because light attracts bugs!";
        tag = 'Tool • Humor'; conf = 95;
      } else if (/^(hi|hello|hey|namaste)\b/i.test(low)) {
        reply = "Namaste! Main **ChakrView Studio** hoon (Live Vercel Preview).\n\n- Math & Hinglish Math\n- Humor & Voice Conversation\n- Markdown, Code Copy, Search & Export\n- Themes & Live Color Pickers\n\nFull 253M neural model + PDF OCR ke liye GitHub repo ya backend connect karein!";
        tag = 'ChakrView • Live Preview'; conf = 96;
      } else {
        reply = "Browser preview mode me **Math**, **Hinglish Math**, **Jokes**, **Voice Loop**, **Themes**, **Chat History**, aur **Markdown Export** 100% live hain.\n\nFull 253M neural model + PDF/Image OCR ke liye:\n- GitHub: https://github.com/Abhimanyu-Vaishnav/ChakrViewLLM\n- Hugging Face: https://huggingface.co/AbhimanyuVaishnav/chakr-300m-ckpt";
        tag = 'ChakrView • Web Preview'; conf = 82;
      }
      return new Response(JSON.stringify({
        reply, tag,
        meta: { steps: ['Processed locally in browser (zero-cost Vercel mode)'], confidence: conf, tokens: reply.split(/\s+/).length, elapsed_ms: 1.0, tps: 500 }
      }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    }
    return new Response(JSON.stringify({ reply: 'Backend not connected. Use local Python app for PDF/Image OCR.', tag: 'Web Preview', meta: { steps: ['No remote backend configured'], confidence: 70 } }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  }
};
"""


def main():
    out_dir = Path(__file__).resolve().parent
    html = w.HTML_PAGE.replace("<script>", "<script>" + FALLBACK_JS, 1)
    html = html.replace('href="/readme"', 'href="/readme.html"').replace("window.open('/readme'", "window.open('/readme.html'")
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    readme = w.README_HTML.replace('href="/"', 'href="/index.html"')
    (out_dir / "readme.html").write_text(readme, encoding="utf-8")

    # Quick JS syntax sanity check marker
    assert re.search(r"<script>[\s\S]*</script>", html)
    print("Generated deploy/vercel/index.html and deploy/vercel/readme.html")


if __name__ == "__main__":
    main()
