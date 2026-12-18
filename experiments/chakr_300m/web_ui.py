"""Zero-dependency Local Web UI for ChakrView (http://127.0.0.1:7860)."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_300m import extract_summary_extractive, normalize_user_query, try_safe_math

HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>ChakrView Local UI</title>
<style>body{font-family:sans-serif;max-width:720px;margin:40px auto;background:#111;color:#eee}
#log{height:380px;overflow-y:auto;border:1px solid #333;padding:12px;margin-bottom:10px;border-radius:8px}
input{width:80%;padding:10px;border-radius:6px;border:1px solid #444;background:#222;color:#fff}
button{padding:10px 18px;border-radius:6px;border:none;background:#4f46e5;color:#fff;cursor:pointer}</style>
</head><body><h2>ChakrView Local Chat UI</h2><div id="log"></div>
<input id="q" placeholder="Ask ChakrView (math, summarize, chat)..." onkeydown="if(event.key==='Enter')send()">
<button onclick="send()">Send</button>
<script>
async function send(){
  const q=document.getElementById('q').value.trim(); if(!q)return;
  const log=document.getElementById('log');
  log.innerHTML+='<p><b>You:</b> '+q+'</p>'; document.getElementById('q').value='';
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q})});
  const d=await r.json();
  log.innerHTML+='<p><b>ChakrView:</b> '+d.reply.replace(/\\n/g,'<br>')+'</p>';
  log.scrollTop=log.scrollHeight;
}
</script></body></html>"""


class WebHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/chat":
            n = int(self.headers.get("Content-Length", 0))
            q = normalize_user_query(json.loads(self.rfile.read(n).decode("utf-8") or "{}").get("q", ""))
            reply = try_safe_math(q) or (extract_summary_extractive(q[11:]) if q.lower().startswith("/summarize ") else f"Received: {q}")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"reply": reply}).encode("utf-8"))


def main():
    print("ChakrView Web UI running at http://127.0.0.1:7860")
    HTTPServer(("127.0.0.1", 7860), WebHandler).serve_forever()


if __name__ == "__main__":
    main()
