"""Refined, Animated Local Web UI for ChakrView (Multi-Model Selector + File Attach + Full Tools)."""
import json
import random
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))

from model_300m import build_300m_model
from tokenization_chakrview import load_tokenizer_artifacts
from chat_300m import (
    PKG_DIR as CHAT_PKG_DIR,
    apply_lang_pack,
    auto_route_tool,
    detect_language,
    extract_summary_extractive,
    generate_reply,
    load_lang_packs,
    load_memory,
    normalize_user_query,
    save_memory,
    search_memory,
    smart_format,
    try_safe_math,
    verify_relevance,
    web_search_verified,
)

STATE = {
    "model": None,
    "active_ckpt": "",
    "available_models": [],
    "tok": None,
    "device": "cpu",
    "history": "",
    "think": "medium",
    "learned": [],
    "mem_path": ROOT / "memory" / "learned_facts.jsonl",
    "fb_path": ROOT / "memory" / "rl_feedback.jsonl",
    "lang_packs": {},
}

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChakrView Studio — Local AI</title>
<style>
  :root{--bg:#070b14;--panel:rgba(16,24,44,.78);--border:rgba(148,163,184,.16);--accent:#38bdf8;--accent2:#818cf8;--text:#f1f5f9;--muted:#94a3b8;--ok:#22c55e}
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:radial-gradient(circle at 15% 10%,rgba(56,189,248,.14),transparent 40%),radial-gradient(circle at 85% 0%,rgba(129,140,248,.16),transparent 40%),var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column;overflow:hidden}
  header{display:flex;align-items:center;justify-content:space-between;padding:12px 20px;border-bottom:1px solid var(--border);background:rgba(10,15,29,.82);backdrop-filter:blur(12px);gap:12px;flex-wrap:wrap}
  .brand{display:flex;align-items:center;gap:10px}
  .dot{width:10px;height:10px;border-radius:50%;background:var(--ok);box-shadow:0 0 12px var(--ok);animation:pulse 2s infinite}
  @keyframes pulse{0%,100%{transform:scale(1);opacity:1}50%{transform:scale(1.25);opacity:.65}}
  .brand h1{margin:0;font-size:17px;font-weight:700;background:linear-gradient(90deg,#f8fafc,var(--accent));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
  .badge{font-size:11.5px;color:var(--accent);border:1px solid rgba(56,189,248,.32);padding:3px 10px;border-radius:999px;background:rgba(56,189,248,.08)}
  .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  select,button.chip{background:rgba(24,34,61,.9);color:var(--text);border:1px solid var(--border);border-radius:9px;padding:6px 11px;font-size:12px;cursor:pointer;transition:all .18s ease}
  select:hover,button.chip:hover{border-color:var(--accent);color:var(--accent);transform:translateY(-1px)}
  main{flex:1;max-width:900px;width:100%;margin:0 auto;display:flex;flex-direction:column;padding:16px;overflow:hidden}
  #log{flex:1;overflow-y:auto;padding:8px 6px;display:flex;flex-direction:column;gap:12px;scroll-behavior:smooth}
  .msg{max-width:82%;padding:12px 16px;border-radius:15px;line-height:1.52;font-size:14.5px;white-space:pre-wrap;word-wrap:break-word;animation:slideUp .24s ease-out}
  @keyframes slideUp{from{opacity:0;transform:translateY(10px) scale(.98)}to{opacity:1;transform:translateY(0) scale(1)}}
  .user{align-self:flex-end;background:linear-gradient(135deg,#6366f1,#3b82f6);color:#fff;border-bottom-right-radius:4px;box-shadow:0 6px 20px rgba(99,102,241,.25)}
  .bot{align-self:flex-start;background:var(--panel);border:1px solid var(--border);border-bottom-left-radius:4px;backdrop-filter:blur(8px)}
  .meta{font-size:11px;color:var(--accent);margin-bottom:5px;font-weight:600;letter-spacing:.2px;opacity:.9}
  .fb{margin-top:8px;display:flex;gap:6px}
  .fb button{background:rgba(24,34,61,.85);border:1px solid var(--border);color:var(--muted);border-radius:6px;padding:3px 9px;font-size:11px;cursor:pointer;transition:all .15s}
  .fb button:hover{color:var(--text);border-color:var(--accent)}
  .dots span{display:inline-block;width:6px;height:6px;margin-right:4px;border-radius:50%;background:var(--accent);animation:bounce 1.2s infinite ease-in-out}
  .dots span:nth-child(2){animation-delay:.15s}.dots span:nth-child(3){animation-delay:.3s}
  @keyframes bounce{0%,80%,100%{transform:translateY(0);opacity:.4}40%{transform:translateY(-5px);opacity:1}}
  .chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
  .input-row{display:flex;gap:8px;padding-top:10px;border-top:1px solid var(--border);align-items:center}
  .attach-btn{background:var(--panel);border:1px solid var(--border);color:var(--text);border-radius:10px;padding:11px 13px;cursor:pointer;transition:all .18s}
  .attach-btn:hover{border-color:var(--accent);color:var(--accent)}
  input#q{flex:1;background:var(--panel);border:1px solid var(--border);color:var(--text);padding:12px 15px;border-radius:11px;font-size:14.5px;outline:none;transition:border-color .2s}
  input#q:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(56,189,248,.12)}
  button#sendBtn{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;border:none;border-radius:11px;padding:12px 22px;font-weight:600;cursor:pointer;transition:transform .15s,opacity .15s}
  button#sendBtn:hover{transform:translateY(-1px)}
  button#sendBtn:disabled{opacity:.5;cursor:not-allowed;transform:none}
</style>
</head>
<body>
<header>
  <div class="brand"><div class="dot"></div><h1>ChakrView Studio</h1><span class="badge" id="devBadge">Loading...</span></div>
  <div class="controls">
    <select id="modelSel" onchange="switchModel(this.value)" title="Select Model Checkpoint"></select>
    <select id="thinkSel" onchange="setThink(this.value)">
      <option value="low">Think: Low</option>
      <option value="medium" selected>Think: Medium</option>
      <option value="high">Think: High</option>
    </select>
    <button class="chip" onclick="resetChat()">Reset</button>
  </div>
</header>
<main>
  <div id="log">
    <div class="msg bot"><div class="meta">ChakrView • Ready</div>Namaste! Main ChakrView hoon. Koi bhi file attach karo, model switch karo, ya Math / Hinglish / Web Search / Python run — kuch bhi poochho!</div>
  </div>
  <div class="chips">
    <button class="chip" onclick="quick('what is 99 minus 40 plus two')">Word Math</button>
    <button class="chip" onclick="quick('kya hoga agr hum 99 me 99 jod de')">Hinglish Math</button>
    <button class="chip" onclick="quick('ek joke sunao')">Hinglish Joke</button>
    <button class="chip" onclick="quick('search artificial intelligence')">Web Search</button>
    <button class="chip" onclick="quick('run python print(sum(range(1, 11)))')">Run Python</button>
  </div>
  <div class="input-row">
    <label class="attach-btn" title="Attach file to summarize">📎<input type="file" id="fileIn" style="display:none" onchange="uploadFile(event)"></label>
    <input id="q" placeholder="Ask ChakrView anything (English or Hinglish)..." onkeydown="if(event.key==='Enter')send()">
    <button id="sendBtn" onclick="send()">Send</button>
  </div>
</main>
<script>
const log=document.getElementById('log'), qEl=document.getElementById('q'), btn=document.getElementById('sendBtn'), mSel=document.getElementById('modelSel');
async function loadStatus(){
  const d=await (await fetch('/api/status')).json();
  document.getElementById('devBadge').textContent=`${d.device.toUpperCase()} • ${d.learned} facts`;
  mSel.innerHTML='';
  d.models.forEach(m=>{
    const o=document.createElement('option'); o.value=m; o.textContent=m; if(m===d.active_model) o.selected=true; mSel.appendChild(o);
  });
}
loadStatus();
function quick(t){qEl.value=t;send();}
function addMsg(cls,text,tag,origQ){
  const div=document.createElement('div'); div.className='msg '+cls;
  if(tag){const m=document.createElement('div'); m.className='meta'; m.textContent=tag; div.appendChild(m);}
  const body=document.createElement('div'); body.textContent=text; div.appendChild(body);
  if(cls==='bot' && origQ){
    const fb=document.createElement('div'); fb.className='fb';
    const up=document.createElement('button'); up.textContent='Good'; up.onclick=()=>sendFb(origQ,text,'+',fb);
    const dn=document.createElement('button'); dn.textContent='Needs fix'; dn.onclick=()=>sendFb(origQ,text,'-',fb);
    fb.appendChild(up); fb.appendChild(dn); div.appendChild(fb);
  }
  log.appendChild(div); log.scrollTop=log.scrollHeight; return div;
}
async function sendFb(q,a,rating,el){
  await fetch('/api/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q,a,rating})});
  el.textContent='Queued for offline DPO';
}
async function switchModel(name){
  const t=addMsg('bot',`Switching model to ${name}...`,'System','');
  const d=await (await fetch('/api/model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:name})})).json();
  t.remove(); addMsg('bot',d.message,'System • Model',''); loadStatus();
}
async function uploadFile(ev){
  const f=ev.target.files[0]; if(!f) return;
  const txt=await f.text();
  addMsg('user',`📎 Attached: ${f.name} (${f.size} bytes)`,'');
  const t=addMsg('bot','Analyzing file...','File Tool','');
  const d=await (await fetch('/api/file',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:f.name,content:txt})})).json();
  t.remove(); addMsg('bot',d.reply,d.tag,`file:${f.name}`); ev.target.value='';
}
async function setThink(level){
  await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:'/think '+level})});
}
async function resetChat(){
  await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:'/reset'})});
  log.innerHTML=''; addMsg('bot','Conversation reset. Ready!','ChakrView • Reset','');
}
async function send(){
  const q=qEl.value.trim(); if(!q) return;
  addMsg('user',q,''); qEl.value=''; btn.disabled=true;
  const typing=document.createElement('div'); typing.className='msg bot';
  typing.innerHTML='<div class="meta">ChakrView • Thinking</div><div class="dots"><span></span><span></span><span></span></div>';
  log.appendChild(typing); log.scrollTop=log.scrollHeight;
  try{
    const d=await (await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q})})).json();
    typing.remove(); addMsg('bot',d.reply,d.tag,q);
  }catch(e){typing.textContent='Error contacting backend.';}
  btn.disabled=false; qEl.focus();
}
</script>
</body>
</html>"""


def discover_models():
    ckpts = []
    for p in sorted((ROOT / "checkpoints").rglob("*.pt")):
        ckpts.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    return ckpts


def load_selected_model(rel_path: str):
    full = ROOT / rel_path
    if not full.exists():
        return False, f"Checkpoint not found: {rel_path}"
    if "int8" in full.name.lower():
        dev = "cpu"
        m = build_300m_model().cpu().eval()
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        st = torch.load(str(full), map_location="cpu", weights_only=False)
        m.load_state_dict(st["model_state_dict"])
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = build_300m_model().to(dev)
        st = torch.load(str(full), map_location=dev, weights_only=True)
        m.load_state_dict(st["model_state_dict"])
        m.eval()
    STATE["model"] = m
    STATE["device"] = dev
    STATE["active_ckpt"] = rel_path
    STATE["history"] = ""
    return True, f"Loaded {rel_path} on {dev.upper()}."


def handle_query(raw_q: str):
    q = auto_route_tool(normalize_user_query(raw_q.strip()))
    low = q.lower()
    if low == "/reset":
        STATE["history"] = ""
        return "Conversation reset.", "System"
    if low.startswith("/think"):
        lvl = low[6:].strip()
        if lvl in ("low", "medium", "high"):
            STATE["think"] = lvl
        return f"Thinking level set to: {STATE['think']}", "Think Mode"
    if low.startswith("/run_py "):
        try:
            res = subprocess.run([sys.executable, "-c", q[8:].strip()], capture_output=True, text=True, timeout=5)
            out = ((res.stdout or "") + (res.stderr or "")).strip() or "(no output)"
            return out, f"Tool • Python (exit={res.returncode})"
        except subprocess.TimeoutExpired:
            return "Python execution timed out (5s limit).", "Tool • Python"
    if low.startswith("/summarize "):
        return extract_summary_extractive(q[11:].strip()), "Tool • Extractive Summary"
    if low.startswith("/search "):
        sq = q[8:].strip()
        info, conf, sources = web_search_verified(sq)
        if info and conf >= 0.6 and verify_relevance(sq, info):
            save_memory(STATE["mem_path"], sq, info)
            STATE["learned"].append({"q": sq, "a": info})
            return smart_format(sq, info), f"Web Verified • {', '.join(sources)} ({conf:.0%})"
        return "Could not find a verified high-confidence answer online.", "Web Search"
    target_lang = detect_language(q)
    if any(w in low for w in ["joke", "funny", "hasao", "chutkula"]):
        jokes = {
            "hi": ["एक प्रोग्रामर ने फ्रिज खोला और बोला: 'Error 404: खाना नहीं मिला!'"],
            "hinglish": [
                "Ek programmer ne fridge khola aur bola: 'Error 404: Khana not found!'",
                "AI aur insaan me kya farak hai? Insaan galti karke bolta hai 'sorry', AI galti karke bolta hai 'hallucination'!",
            ],
            "en": [
                "Why do programmers prefer dark mode? Because light attracts bugs!",
                "I told my CPU a joke about caching... it didn't get it the first time, but the second time was instant!",
            ],
        }
        return random.choice(jokes.get(target_lang, jokes["en"])), f"Tool • Humor ({target_lang})"
    math_ans = try_safe_math(q)
    if math_ans:
        ans = apply_lang_pack(math_ans, target_lang, STATE["lang_packs"])
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
        return ans, "Tool • Exact Math"
    mem_hit = search_memory(STATE["learned"], q)
    if mem_hit:
        ans = apply_lang_pack(smart_format(q, mem_hit["a"]), target_lang, STATE["lang_packs"])
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
        return ans, "Permanent Memory"
    hist = STATE["history"]
    if STATE["think"] == "high":
        prompt = f"{hist}User: {q}\nAssistant (think step-by-step critically, be accurate and concise):"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=160, temp=0.45)
    elif STATE["think"] == "low":
        prompt = f"{hist}User: {q}\nAssistant:"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=80, temp=0.4)
    else:
        prompt = f"{hist}User: {q}\nAssistant:"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=120, temp=0.5)
    STATE["history"] = f"{prompt} {reply}\n"[-1500:]
    return reply, f"{Path(STATE['active_ckpt']).name} • Think:{STATE['think']}"


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/api/status":
            return self._send_json({
                "device": STATE["device"],
                "learned": len(STATE["learned"]),
                "active_model": STATE["active_ckpt"],
                "models": STATE["available_models"],
            })
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        if self.path == "/api/feedback":
            q, a = data.get("q", "").strip(), data.get("a", "").strip()
            if data.get("rating") == "+" and len(a) >= 4:
                save_memory(STATE["fb_path"], q, a)
            return self._send_json({"ok": True})
        if self.path == "/api/model":
            ok, msg = load_selected_model(data.get("model", ""))
            return self._send_json({"ok": ok, "message": msg})
        if self.path == "/api/file":
            fname = data.get("name", "file")
            content = data.get("content", "")
            summary = extract_summary_extractive(content, max_sents=6)
            save_memory(STATE["mem_path"], f"file: {fname}", summary)
            STATE["learned"].append({"q": f"file: {fname}", "a": summary})
            return self._send_json({"reply": summary, "tag": f"File Analyzed • {fname}"})
        if self.path == "/api/chat":
            reply, tag = handle_query(data.get("q", ""))
            return self._send_json({"reply": reply, "tag": tag})
        self._send_json({"error": "not found"}, 404)


def main():
    STATE["tok"] = load_tokenizer_artifacts(str(CHAT_PKG_DIR / "vocab_4096"))[0]
    STATE["learned"] = load_memory(STATE["mem_path"])
    STATE["lang_packs"] = load_lang_packs(ROOT / "memory" / "lang_packs.json")
    STATE["available_models"] = discover_models()
    default_ckpt = "checkpoints/chakr_300m/chakr_300m_sft.pt"
    if default_ckpt not in STATE["available_models"] and STATE["available_models"]:
        default_ckpt = STATE["available_models"][0]
    ok, msg = load_selected_model(default_ckpt)
    print(msg)
    print("ChakrView Studio running at http://127.0.0.1:7860")
    HTTPServer(("127.0.0.1", 7860), WebHandler).serve_forever()


if __name__ == "__main__":
    main()
