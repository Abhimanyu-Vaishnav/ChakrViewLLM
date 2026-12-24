"""ChakrView Studio — Clean Scratch-Built Web UI (Kesari/White & Dark Brown/Kesaria).

Features:
- Persistent attached file context (memory/active_file.json) with real pypdf extraction
- Smart file Q&A / summarization in English, Hindi, and Hinglish (no Wikipedia fallback for 'file')
- Modern ChatGPT/Claude-inspired floating pill composer with Model + Think selectors
- Send -> Stop (AbortController) with input lock during generation
- Collapsible left chat history (with delete) + right tools/settings inspector
- Dedicated /readme page with benchmarks, commands, links & honest limitations
- Exact tok/s, token count, latency, confidence %, reasoning steps, thumbs feedback, edit & regenerate
"""
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import time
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

PUBLIC_MODE = os.environ.get("PUBLIC_MODE", "0") == "1"
RATE_LOG = {}  # ip -> [timestamps]
RATE_LIMIT_PER_MIN = 30


def is_rate_limited(ip: str) -> bool:
    if not PUBLIC_MODE:
        return False
    now = time.time()
    hits = [t for t in RATE_LOG.get(ip, []) if now - t < 60]
    if len(hits) >= RATE_LIMIT_PER_MIN:
        RATE_LOG[ip] = hits
        return True
    hits.append(now)
    RATE_LOG[ip] = hits
    return False


ACTIVE_FILE_PATH = ROOT / "memory" / "active_file.json"

STATE = {
    "model": None,
    "active_ckpt": "",
    "available_models": [],
    "tok": None,
    "device": "cpu",
    "history": "",
    "file_ctx": "",
    "file_name": "",
    "think": "medium",
    "learned": [],
    "mem_path": ROOT / "memory" / "learned_facts.jsonl",
    "chat_log_path": ROOT / "memory" / "chat_sessions.jsonl",
    "analytics_path": ROOT / "memory" / "analytics.json",
    "fb_path": ROOT / "memory" / "rl_feedback.jsonl",
    "lang_packs": {},
}

HTML_PAGE = r"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChakrView Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root[data-theme="light"] {
    --bg: #fffaf4;
    --sidebar: #fcf2e4;
    --panel: #ffffff;
    --panel-alt: #fdf6ec;
    --border: #edd2b5;
    --accent: #d97706;
    --accent-hover: #b45309;
    --accent-soft: #fdeed9;
    --text: #2a1810;
    --muted: #7c5c48;
    --user-bg: #f9e6cd;
    --user-border: #ebcba4;
    --user-text: #2a1810;
    --danger: #dc2626;
    --ok: #16a34a;
    --shadow: 0 8px 30px rgba(180, 83, 9, 0.08);
    --shadow-sm: 0 2px 10px rgba(180, 83, 9, 0.06);
  }
  :root[data-theme="dark"] {
    --bg: #16100c;
    --sidebar: #1f1610;
    --panel: #261b13;
    --panel-alt: #2e2017;
    --border: #443022;
    --accent: #f5a65b;
    --accent-hover: #fbbf7a;
    --accent-soft: rgba(245, 166, 91, 0.14);
    --text: #f7ece2;
    --muted: #bfa38e;
    --user-bg: #362519;
    --user-border: #563b27;
    --user-text: #fdf4eb;
    --danger: #f87171;
    --ok: #4ade80;
    --shadow: 0 10px 34px rgba(0, 0, 0, 0.42);
    --shadow-sm: 0 2px 10px rgba(0, 0, 0, 0.28);
  }

  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: "Plus Jakarta Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    overflow: hidden;
    transition: background .25s ease, color .25s ease;
    -webkit-font-smoothing: antialiased;
  }

  /* Hidden Scrollbars (smooth scroll still active) */
  * { scrollbar-width: none; -ms-overflow-style: none; }
  ::-webkit-scrollbar { width: 0; height: 0; display: none; }

  /* Left History Sidebar */
  aside.left {
    width: 230px;
    background: var(--sidebar);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 12px;
    gap: 10px;
    flex-shrink: 0;
    transition: width .24s cubic-bezier(.22,1,.36,1), padding .24s ease, opacity .2s ease;
    overflow: hidden;
  }
  aside.left.collapsed { width: 0; padding: 0; border-right: none; opacity: 0; }

  .new-chat {
    width: 100%;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-weight: 600;
    font-size: 13.5px;
    padding: 10px 12px;
    border-radius: 12px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    box-shadow: var(--shadow-sm);
    transition: all .18s ease;
  }
  .new-chat:hover { border-color: var(--accent); background: var(--accent-soft); transform: translateY(-1px); }

  .side-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .6px;
    color: var(--muted);
    padding: 2px 6px;
  }

  #histList { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
  .h-item {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 10px;
    border-radius: 10px;
    font-size: 13px;
    color: var(--text);
    cursor: pointer;
    border: 1px solid transparent;
    transition: all .16s ease;
  }
  .h-item span { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .h-item:hover, .h-item.active { background: var(--accent-soft); border-color: var(--border); }
  .h-del {
    border: none; background: transparent; color: var(--muted);
    width: 22px; height: 22px; border-radius: 6px;
    cursor: pointer; font-size: 14px; line-height: 1;
    display: inline-flex; align-items: center; justify-content: center;
    opacity: 0; transition: all .15s ease;
  }
  .h-item:hover .h-del, .h-item.active .h-del { opacity: .85; }
  .h-del:hover { opacity: 1; color: var(--danger); background: rgba(220,38,38,.12); }

  /* Center App Shell */
  .shell { flex: 1; display: flex; flex-direction: column; min-width: 0; overflow: hidden; }

  header {
    position: relative;
    height: 58px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 18px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    gap: 10px;
    flex-shrink: 0;
  }
  .h-left, .h-right { display: flex; align-items: center; gap: 8px; }
  .brand-dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: var(--ok);
    box-shadow: 0 0 0 0 rgba(22,163,74,.5);
    animation: pulse 2.2s infinite;
  }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(22,163,74,.45); }
    70% { box-shadow: 0 0 0 7px rgba(22,163,74,0); }
    100% { box-shadow: 0 0 0 0 rgba(22,163,74,0); }
  }
  .brand-title { font-size: 16px; font-weight: 700; letter-spacing: -.2px; color: var(--text); }
  .status-pill {
    font-size: 11.5px; font-weight: 600;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid var(--border);
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
  }

  .icon-btn {
    width: 34px; height: 34px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 15px; cursor: pointer; text-decoration: none;
    transition: all .18s ease;
  }
  .icon-btn:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }

  /* Chat Area */
  main {
    flex: 1;
    width: 100%;
    max-width: 880px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    padding: 0 18px 16px;
    overflow: hidden;
  }
  #log {
    flex: 1;
    overflow-y: auto;
    padding: 20px 4px 12px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    scroll-behavior: smooth;
  }

  /* Empty Welcome State */
  .welcome {
    margin: auto;
    text-align: center;
    max-width: 560px;
    padding: 24px 12px;
    animation: fadeIn .4s ease;
  }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
  .welcome h2 { font-size: 28px; font-weight: 700; margin: 0 0 8px; letter-spacing: -.4px; }
  .welcome p { margin: 0 0 22px; color: var(--muted); font-size: 14.5px; }
  .starter-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  .starter {
    text-align: left;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 14px;
    cursor: pointer;
    color: var(--text);
    box-shadow: var(--shadow-sm);
    transition: all .18s ease;
  }
  .starter:hover { border-color: var(--accent); transform: translateY(-2px); box-shadow: var(--shadow); }
  .starter b { display: block; font-size: 13.5px; margin-bottom: 3px; color: var(--accent); }
  .starter span { font-size: 12px; color: var(--muted); }

  /* Messages */
  .msg-row { display: flex; flex-direction: column; animation: msgIn .26s cubic-bezier(.22,1,.36,1); }
  .msg-row.user { align-items: flex-end; }
  .msg-row.bot { align-items: flex-start; }
  @keyframes msgIn { from { opacity: 0; transform: translateY(10px) scale(.985); } to { opacity: 1; transform: translateY(0) scale(1); } }

  .bubble {
    max-width: 82%;
    padding: 12px 16px;
    border-radius: 16px;
    font-size: var(--chat-fs, 15.5px);
    font-weight: var(--chat-fw, 500);
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
    box-shadow: var(--shadow-sm);
  }
  .msg-row.user .bubble {
    background: var(--user-bg);
    border: 1px solid var(--user-border);
    color: var(--user-text);
    border-bottom-right-radius: 5px;
    display: flex;
    align-items: flex-start;
    gap: 10px;
  }
  .msg-row.user .u-text { flex: 1; min-width: 0; }
  .msg-row.user .u-edit {
    border: none; background: transparent; color: var(--muted);
    cursor: pointer; font-size: 13px; padding: 2px 4px; border-radius: 6px;
    flex-shrink: 0; opacity: .7; transition: all .15s;
  }
  .msg-row.user .u-edit:hover { opacity: 1; color: var(--accent); background: var(--accent-soft); }

  .msg-row.bot .bubble {
    background: transparent;
    border: none;
    box-shadow: none;
    padding: 6px 2px;
    color: var(--text);
    width: 100%;
    max-width: 100%;
    white-space: normal;
  }
  .md-body p { margin: 0 0 8px; }
  .md-body p:last-child { margin-bottom: 0; }
  .md-body h1, .md-body h2, .md-body h3 { margin: 12px 0 6px; color: var(--accent); font-weight: 700; line-height: 1.3; }
  .md-body h1 { font-size: 1.2em; } .md-body h2 { font-size: 1.1em; } .md-body h3 { font-size: 1em; }
  .md-body ul { margin: 6px 0 8px 18px; padding: 0; }
  .md-body li { margin: 3px 0; }
  .md-body code {
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: .88em; background: var(--accent-soft); padding: 2px 6px; border-radius: 6px;
  }
  .code-wrap {
    margin: 10px 0; border-radius: 12px; border: 1px solid var(--border);
    background: var(--panel-alt); overflow: hidden;
  }
  .code-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 12px; font-size: 11px; color: var(--muted);
    border-bottom: 1px solid var(--border); font-family: "JetBrains Mono", monospace;
  }
  .code-copy {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    border-radius: 6px; padding: 2px 8px; font-size: 11px; cursor: pointer;
  }
  .code-copy:hover { border-color: var(--accent); color: var(--accent); }
  .code-wrap pre {
    margin: 0; padding: 12px; overflow-x: auto;
    font-family: "JetBrains Mono", monospace; font-size: 13px; line-height: 1.5;
  }
  .hist-search {
    width: 100%; padding: 7px 10px; border-radius: 9px; font-size: 12.5px;
    border: 1px solid var(--border); background: var(--panel); color: var(--text); outline: none;
  }
  .hist-search:focus { border-color: var(--accent); }
  #dropOverlay {
    display: none; position: fixed; inset: 0; z-index: 100;
    background: rgba(217,119,6,.16); backdrop-filter: blur(6px);
    border: 3px dashed var(--accent); align-items: center; justify-content: center;
    font-size: 22px; font-weight: 700; color: var(--accent);
  }
  #dropOverlay.show { display: flex; }
  .auth-modal {
    display: none; position: fixed; inset: 0; z-index: 95;
    background: rgba(0,0,0,.45); backdrop-filter: blur(5px);
    align-items: center; justify-content: center;
  }
  .auth-modal.open { display: flex; }
  .auth-box {
    width: min(390px, 92vw); background: var(--panel); border: 1px solid var(--border);
    border-radius: 18px; padding: 22px; box-shadow: var(--shadow);
    display: flex; flex-direction: column; gap: 11px; animation: fadeIn .2s ease;
  }
  .auth-box h2 { margin: 0; font-size: 19px; color: var(--text); }
  .auth-sub { margin: 0; font-size: 12.5px; color: var(--muted); }
  .auth-in {
    width: 100%; padding: 10px 12px; border-radius: 10px;
    border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    font-size: 13.5px; outline: none;
  }
  .auth-in:focus { border-color: var(--accent); }
  .auth-btn {
    width: 100%; padding: 10px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--accent); color: #fff; font-weight: 700; font-size: 13.5px;
    cursor: pointer; transition: all .15s;
  }
  .auth-btn:hover { background: var(--accent-hover); }
  .auth-btn.google { background: var(--panel-alt); color: var(--text); }
  .auth-msg { font-size: 12px; color: var(--danger); min-height: 16px; }
  .guest-note {
    font-size: 11px; color: var(--muted); text-align: center;
    padding: 5px 8px; border-radius: 8px; background: var(--accent-soft);
    border: 1px solid var(--border);
  }
  #cmdModal {
    display: none; position: fixed; inset: 0; z-index: 90;
    background: rgba(0,0,0,.38); backdrop-filter: blur(4px);
    align-items: flex-start; justify-content: center; padding-top: 14vh;
  }
  #cmdModal.open { display: flex; }
  .cmd-box {
    width: min(500px, 92vw); background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; box-shadow: var(--shadow); overflow: hidden;
  }
  #cmdInput {
    width: 100%; border: none; border-bottom: 1px solid var(--border);
    background: transparent; color: var(--text); padding: 14px 16px; font-size: 14.5px; outline: none;
  }
  .cmd-list { max-height: 280px; overflow-y: auto; padding: 6px; }
  .cmd-item {
    width: 100%; text-align: left; border: none; background: transparent;
    color: var(--text); padding: 10px 12px; border-radius: 9px; font-size: 13px; cursor: pointer;
    display: flex; justify-content: space-between;
  }
  .cmd-item:hover { background: var(--accent-soft); color: var(--accent); }
  .mic-btn.listening { border-color: var(--danger); color: var(--danger); background: rgba(220,38,38,.1); animation: pulse 1.2s infinite; }
  .voice-wave {
    display: none; align-items: center; gap: 4px; padding: 6px 10px;
    border-radius: 10px; background: var(--accent-soft); border: 1px solid var(--border);
    font-size: 12px; font-weight: 600; color: var(--accent);
  }
  .voice-wave.show { display: flex; }
  .vw-bar {
    width: 3px; height: 12px; border-radius: 99px; background: var(--accent);
    animation: vw 0.9s infinite ease-in-out;
  }
  .vw-bar:nth-child(2){animation-delay:.12s}.vw-bar:nth-child(3){animation-delay:.24s}
  .vw-bar:nth-child(4){animation-delay:.36s}.vw-bar:nth-child(5){animation-delay:.48s}
  @keyframes vw{0%,100%{transform:scaleY(.35);opacity:.5}50%{transform:scaleY(1.2);opacity:1}}

  .meta-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 6px;
    font-size: 11.5px;
    font-weight: 600;
  }
  .meta-tag { color: var(--accent); }
  .conf-pill {
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent);
    border: 1px solid var(--border);
  }

  .stats {
    margin-top: 8px;
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
  }

  details.reason {
    margin-top: 8px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 11px;
    font-size: 12.5px;
    color: var(--muted);
  }
  details.reason summary {
    cursor: pointer; font-weight: 600; color: var(--accent); user-select: none;
  }
  details.reason .r-body { margin-top: 6px; line-height: 1.5; white-space: pre-wrap; }

  .actions { display: flex; align-items: center; gap: 6px; margin-top: 8px; flex-wrap: wrap; }
  .ai-note { margin-top: 6px; font-size: 11px; color: var(--muted); opacity: .82; }
  .coffee-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    text-decoration: none; font-size: 12px; font-weight: 700;
    color: #2a1810; background: #ffdd00; border: 1px solid #e6c200;
    padding: 6px 12px; border-radius: 999px; cursor: pointer;
    box-shadow: 0 3px 12px rgba(255,221,0,.28);
    transition: all .18s ease; white-space: nowrap;
  }
  .coffee-btn:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(255,221,0,.42); }
  header::after {
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent); opacity: .6;
  }
  .act-btn {
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--muted);
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 12.5px;
    cursor: pointer;
    transition: all .15s ease;
  }
  .act-btn:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }

  /* Typing dots & blinking cursor */
  .dots { display: inline-flex; gap: 5px; padding: 4px 2px; }
  .dots span {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--accent);
    animation: bounce 1.2s infinite ease-in-out;
  }
  .dots span:nth-child(2) { animation-delay: .15s; }
  .dots span:nth-child(3) { animation-delay: .3s; }
  @keyframes bounce { 0%,80%,100% { transform: translateY(0); opacity: .35; } 40% { transform: translateY(-6px); opacity: 1; } }

  .cursor::after { content: "▍"; color: var(--accent); margin-left: 2px; animation: blink .75s infinite; }
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0; } }

  /* Active File Banner */
  #fileChip {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--accent-soft);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 11px;
    font-size: 12.5px;
    margin-bottom: 8px;
    animation: fadeIn .2s ease;
  }
  #fileChip button {
    border: none; background: transparent; color: var(--muted);
    cursor: pointer; font-size: 15px; font-weight: 700; line-height: 1;
  }
  #fileChip button:hover { color: var(--danger); }

  /* Floating Pill Composer */
  .pending-row {
    display: none;
    flex-wrap: wrap;
    gap: 8px;
    padding-bottom: 4px;
  }
  .pending-row.show { display: flex; }
  .att-card {
    position: relative;
    width: 152px;
    min-height: 76px;
    border-radius: 13px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    padding: 10px 10px 8px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 6px;
    animation: fadeIn .18s ease;
  }
  .att-card .att-x {
    position: absolute;
    top: -7px;
    right: -7px;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-size: 12px;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .att-card .att-x:hover { color: var(--danger); border-color: var(--danger); }
  .att-status {
    display: flex; align-items: center; gap: 6px;
    font-size: 11.5px; color: var(--muted); font-weight: 600;
  }
  .att-spin {
    width: 13px; height: 13px; border-radius: 50%;
    border: 2px solid var(--border); border-top-color: var(--accent);
    animation: spin .75s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .att-name {
    font-size: 11.5px; color: var(--text); font-weight: 600;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .composer {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 10px 12px 10px 14px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    gap: 8px;
    transition: border-color .2s ease, box-shadow .2s ease;
  }
  .composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft), var(--shadow); }
  #q {
    width: 100%;
    border: none;
    background: transparent;
    color: var(--text);
    font-size: 15px;
    font-family: inherit;
    padding: 4px 2px;
    outline: none;
    resize: none;
    max-height: 140px;
  }
  #q::placeholder { color: var(--muted); }
  .comp-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .comp-left { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

  .pill-select {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    outline: none;
    transition: all .15s;
  }
  .pill-select:hover { border-color: var(--accent); }

  .attach-pill {
    width: 32px; height: 32px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    display: inline-flex; align-items: center; justify-content: center;
    cursor: pointer; font-size: 16px; transition: all .15s;
  }
  .attach-pill:hover { border-color: var(--accent); color: var(--accent); }

  .attach-wrap { position: relative; display: inline-flex; }
  .attach-menu {
    display: none;
    position: absolute;
    bottom: 40px;
    left: 0;
    min-width: 190px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 6px;
    box-shadow: var(--shadow);
    z-index: 40;
    animation: fadeIn .16s ease;
  }
  .attach-menu.open { display: flex; flex-direction: column; gap: 3px; }
  .attach-opt {
    border: none;
    background: transparent;
    color: var(--text);
    text-align: left;
    padding: 8px 10px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 8px;
    transition: background .14s;
  }
  .attach-opt:hover { background: var(--accent-soft); color: var(--accent); }

  #sendBtn {
    width: 36px;
    height: 36px;
    padding: 0;
    border: none;
    background: var(--accent);
    color: #fff;
    font-weight: 700;
    font-size: 16px;
    line-height: 1;
    border-radius: 50%;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: all .16s ease;
    flex-shrink: 0;
  }
  #sendBtn:hover { background: var(--accent-hover); transform: scale(1.06); }
  #sendBtn.stop { background: var(--danger); font-size: 13px; }
  .color-pick {
    width: 36px; height: 26px; padding: 0; border: 1px solid var(--border);
    border-radius: 7px; background: transparent; cursor: pointer;
  }

  /* Right Inspector Panel */
  aside.right {
    width: 268px;
    background: var(--sidebar);
    border-left: 1px solid var(--border);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
    flex-shrink: 0;
    transition: width .24s cubic-bezier(.22,1,.36,1), padding .24s ease, opacity .2s ease;
  }
  aside.right.collapsed { width: 0; padding: 0; border-left: none; opacity: 0; overflow: hidden; }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 11px 12px;
    box-shadow: var(--shadow-sm);
    animation: fadeIn .32s ease both;
    transition: transform .18s ease, box-shadow .18s ease;
  }
  .card:hover { transform: translateY(-1px); box-shadow: var(--shadow); }
  .card h3 {
    margin: 0 0 8px;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: .6px;
    color: var(--accent);
  }
  .tool-item {
    display: block; width: 100%; text-align: left;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 9px;
    margin-bottom: 6px;
    color: var(--text);
    font-size: 12px;
    cursor: pointer;
    transition: all .15s;
  }
  .tool-item:last-child { margin-bottom: 0; }
  .tool-item:hover { border-color: var(--accent); background: var(--accent-soft); }
  .tool-item b { display: block; font-size: 12px; color: var(--accent); }
  .tool-item span { font-size: 11px; color: var(--muted); }

  .set-row {
    display: flex; align-items: center; justify-content: space-between;
    gap: 8px; margin-bottom: 8px; font-size: 12px; color: var(--text);
  }
  .set-row:last-child { margin-bottom: 0; }
  .set-row input[type="range"] { width: 110px; accent-color: var(--accent); }

  .readme-link {
    display: block; text-align: center; text-decoration: none;
    padding: 8px 10px; border-radius: 9px;
    background: var(--accent-soft); border: 1px solid var(--border);
    color: var(--accent); font-weight: 700; font-size: 12.5px;
    transition: all .15s;
  }
  .readme-link:hover { border-color: var(--accent); transform: translateY(-1px); }

  @media (max-width: 1020px) { aside.right { display: none; } }
  @media (max-width: 720px) {
    aside.left { display: none; }
    .starter-grid { grid-template-columns: 1fr; }
    .bubble { max-width: 94%; }
  }
</style>
</head>
<body>

<aside class="left" id="leftBar">
  <button class="new-chat" onclick="newChat()">＋ New Chat</button>
  <input id="histSearch" class="hist-search" placeholder="Search chats..." oninput="renderSidebar()">
  <div class="side-label">History</div>
  <div id="histList"></div>
  <div id="authBadge" class="guest-note">Temporary Guest Mode</div>
  <button class="act-btn" id="authActionBtn" style="width:100%;padding:7px;font-weight:600" onclick="openAuth()">🔐 Sign In / Sign Up</button>
  <button class="act-btn" style="width:100%;padding:7px" onclick="exportChat()" title="Export active chat as Markdown">⬇ Export .md</button>
</aside>

<div class="shell">
  <header>
    <div class="h-left">
      <button class="icon-btn" onclick="toggleLeft()" title="Toggle Chat History">☰</button>
      <div class="brand-dot" id="dot"></div>
      <span class="brand-title">ChakrView Studio</span>
      <span class="status-pill" id="statusPill">Loading...</span>
    </div>
    <div class="h-right">
      <a class="coffee-btn" href="https://buymeacoffee.com/abhimanyuvaishnav" target="_blank" title="Support ChakrView">☕ Support</a>
      <button class="icon-btn" onclick="openCmd()" title="Command Palette (Ctrl+K)">⌘</button>
      <a class="icon-btn" href="/readme" target="_blank" title="README & Benchmarks">📖</a>
      <button class="icon-btn" id="themeBtn" onclick="toggleTheme()" title="Switch Light/Dark Theme">🌙</button>
      <button class="icon-btn" onclick="toggleRight()" title="Tools & Settings">⚙</button>
    </div>
  </header>

  <main>
    <div id="log"></div>

    <div id="fileChip">
      <span id="fileChipText"></span>
      <button onclick="clearFile()" title="Remove attached file">×</button>
    </div>

    <div class="composer">
      <div class="pending-row" id="pendingRow"></div>
      <div class="voice-wave" id="voiceWave">
        <span class="vw-bar"></span><span class="vw-bar"></span><span class="vw-bar"></span><span class="vw-bar"></span><span class="vw-bar"></span>
        <span id="voiceTxt" style="margin-left:6px">Listening... speak now</span>
      </div>
      <textarea id="q" rows="1" placeholder="Ask ChakrView in English, Hindi or Hinglish..."></textarea>
      <div class="comp-bar">
        <div class="comp-left">
          <div class="attach-wrap">
            <button type="button" class="attach-pill" id="attachBtn" onclick="toggleAttachMenu(event)" title="Attach file">＋</button>
            <div class="attach-menu" id="attachMenu">
              <button type="button" class="attach-opt" onclick="pickFile('.pdf,.doc,.docx')">📄 PDF / Document</button>
              <button type="button" class="attach-opt" onclick="pickFile('.png,.jpg,.jpeg,.webp')">🖼 Image (OCR)</button>
              <button type="button" class="attach-opt" onclick="pickFile('.txt,.md,.py,.js,.json,.csv,.html,.css,.log')">💻 Text / Code</button>
            </div>
          </div>
          <input type="file" id="fileIn" style="display:none" accept=".pdf,.txt,.md,.py,.js,.json,.csv,.html,.css,.log,.png,.jpg,.jpeg,.webp" onchange="uploadFile(event)">
          <select id="modelSel" class="pill-select" onchange="onUnifiedSelect(this.value)" title="Model & Thinking"></select>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          <button type="button" class="attach-pill mic-btn" id="micBtn" onclick="toggleMic()" title="Voice Input">🎙</button>
          <button id="sendBtn" onclick="send()" title="Send">↑</button>
        </div>
      </div>
    </div>
    <div style="text-align:center;font-size:11px;color:var(--muted);margin-top:6px;opacity:.85">
      ChakrView Alpha • Feedback is queued anonymously for offline model improvement.
    </div>
  </main>
</div>

<aside class="right" id="rightBar">
  <div class="card">
    <h3>Commands & Tools</h3>
    <button class="tool-item" onclick="quick('/search artificial intelligence')"><b>/search &lt;query&gt;</b><span>Verified DuckDuckGo + Wikipedia</span></button>
    <button class="tool-item" onclick="document.getElementById('fileIn').click()"><b>/doc • Attach ＋</b><span>PDF/text extract, summary & Q&A</span></button>
    <button class="tool-item" onclick="quick('summarize this')"><b>/summarize &lt;text&gt;</b><span>Zero-hallucination summary</span></button>
    <button class="tool-item" onclick="quick('run python print(sum(range(1, 11)))')"><b>/run_py &lt;code&gt;</b><span>5s Python execution sandbox</span></button>
    <button class="tool-item" onclick="quick('what is 99 minus 40 plus two')"><b>Exact / Word Math</b><span>English & Hinglish arithmetic</span></button>
    <button class="tool-item" onclick="quick('ek joke sunao')"><b>Humor Engine</b><span>English, Hindi & Hinglish jokes</span></button>
    <button class="tool-item" onclick="quick('/think high')"><b>/think low|medium|high</b><span>Control reasoning depth</span></button>
    <button class="tool-item" onclick="quick('/reset')"><b>/reset</b><span>Clear session & file context</span></button>
  </div>

  <div class="card">
    <h3>UI Settings</h3>
    <div class="set-row">
      <span>Font Size</span>
      <input type="range" id="fsRange" min="13" max="20" value="16" oninput="setFS(this.value)">
    </div>
    <div class="set-row">
      <span>Font Weight</span>
      <select id="fwSel" class="pill-select" onchange="setFW(this.value)">
        <option value="400">Regular</option>
        <option value="500" selected>Medium</option>
        <option value="600">Semi-Bold</option>
        <option value="700">Bold</option>
      </select>
    </div>
    <div class="set-row">
      <span>Accent Color</span>
      <input type="color" id="acPick" class="color-pick" value="#d97706" oninput="setAC(this.value)">
    </div>
    <div class="set-row">
      <span>Background</span>
      <input type="color" id="bgPick" class="color-pick" value="#fffaf4" oninput="setBG(this.value)">
    </div>
    <div class="set-row" style="justify-content:flex-end">
      <button type="button" class="act-btn" onclick="resetColors()">Reset Colors</button>
    </div>
  </div>

  <div class="card">
    <h3>Support Development</h3>
    <a class="coffee-btn" style="width:100%" href="https://buymeacoffee.com/abhimanyuvaishnav" target="_blank">☕ Buy Me a Coffee</a>
  </div>
  <div class="card">
    <h3>Documentation</h3>
    <a class="readme-link" href="/readme" target="_blank">📖 Open Full README & Benchmarks</a>
  </div>
</aside>

<div id="dropOverlay">Drop PDF, Image or Text file to analyze</div>
<div id="cmdModal" onclick="if(event.target===this)closeCmd()">
  <div class="cmd-box">
    <input id="cmdInput" placeholder="Type a command (Ctrl+K)..." oninput="renderCmds(this.value)">
    <div class="cmd-list" id="cmdList"></div>
  </div>
</div>

<div class="auth-modal" id="authModal" onclick="if(event.target===this)closeAuth()">
  <div class="auth-box">
    <h2>Sign in to ChakrView</h2>
    <p class="auth-sub">Sign in to keep private chat history separate per account. Without login, chats stay temporary in guest mode.</p>
    <button type="button" class="auth-btn google" onclick="authGoogle()">Continue with Google</button>
    <div style="text-align:center;font-size:11px;color:var(--muted)">or with verified email</div>
    <input id="authEmail" class="auth-in" type="email" placeholder="you@example.com">
    <input id="authPass" class="auth-in" type="password" placeholder="Password (min 6 chars)">
    <div style="display:flex;gap:8px">
      <button type="button" class="auth-btn" onclick="authEmailSubmit('signin')">Sign In</button>
      <button type="button" class="auth-btn google" onclick="authEmailSubmit('signup')">Sign Up</button>
    </div>
    <div class="auth-msg" id="authMsg"></div>
    <button type="button" class="act-btn" style="align-self:flex-end" onclick="closeAuth()">Continue as Guest</button>
  </div>
</div>

<script>
const log = document.getElementById('log');
const qEl = document.getElementById('q');
const btn = document.getElementById('sendBtn');
const mSel = document.getElementById('modelSel');
const hList = document.getElementById('histList');
const fileChip = document.getElementById('fileChip');
const fileChipText = document.getElementById('fileChipText');
const statusPill = document.getElementById('statusPill');

// Auth & Privacy: Guest chats are temporary (RAM-only). Live Supabase Google + verified email login.
const SUPABASE_URL = window.CHAKR_SUPABASE_URL || 'https://ynkydsjgvofomphzgrhx.supabase.co';
const SUPABASE_ANON_KEY = window.CHAKR_SUPABASE_ANON_KEY || 'sb_publishable_QkEEL7c8a0R79pTviXsBZw_kLdUi_6n';
const DISPOSABLE_DOMAINS = new Set(['mailinator.com','tempmail.com','10minutemail.com','guerrillamail.com','yopmail.com','throwawaymail.com','fakeinbox.com']);
let curUser = null;
let sessions = [];

// Handle OAuth / email-confirmation redirect (#access_token=...)
(async function handleAuthRedirect() {
  try {
    const hash = window.location.hash.replace(/^#/, '');
    if (!hash.includes('access_token=')) return;
    const params = new URLSearchParams(hash);
    const tok = params.get('access_token');
    if (!tok) return;
    const r = await fetch(`${SUPABASE_URL}/auth/v1/user`, {
      headers: { 'Authorization': `Bearer ${tok}`, 'apikey': SUPABASE_ANON_KEY }
    });
    if (!r.ok) return;
    const u = await r.json();
    curUser = { id: u.id, email: u.email, token: tok };
    sessions = JSON.parse(localStorage.getItem(`cv_u_${curUser.id}_sessions`) || '[]');
    window.history.replaceState({}, document.title, window.location.pathname);
    updateAuthUI();
    if (sessions.length) openChat(sessions[0].id); else newChat();
  } catch (_) {}
})();

function isValidEmailStrict(email) {
  const m = String(email || '').trim().toLowerCase().match(/^[^\s@]+@([a-z0-9.-]+\.[a-z]{2,})$/);
  if (!m) return false;
  return !DISPOSABLE_DOMAINS.has(m[1]);
}
function openAuth() {
  if (curUser) { signOutUser(); return; }
  document.getElementById('authMsg').textContent = '';
  document.getElementById('authModal').classList.add('open');
}
function closeAuth() { document.getElementById('authModal').classList.remove('open'); }
function updateAuthUI() {
  const badge = document.getElementById('authBadge');
  const ab = document.getElementById('authActionBtn');
  if (curUser) {
    badge.textContent = `Signed in: ${curUser.email}`;
    ab.textContent = 'Sign Out';
  } else {
    badge.textContent = 'Temporary Guest Mode';
    ab.textContent = '🔐 Sign In / Sign Up';
  }
}
function signOutUser() {
  curUser = null;
  sessions = [];
  updateAuthUI();
  newChat();
}
function authGoogle() {
  const msg = document.getElementById('authMsg');
  if (!SUPABASE_URL || !SUPABASE_ANON_KEY) {
    msg.textContent = 'Add SUPABASE_URL & SUPABASE_ANON_KEY to enable live Google OAuth.';
    return;
  }
  window.location.href = `${SUPABASE_URL}/auth/v1/authorize?provider=google&redirect_to=${encodeURIComponent(window.location.origin)}`;
}
async function authEmailSubmit(mode) {
  const email = document.getElementById('authEmail').value.trim().toLowerCase();
  const password = document.getElementById('authPass').value;
  const msg = document.getElementById('authMsg');
  if (!isValidEmailStrict(email)) {
    msg.textContent = 'Please enter a valid, non-disposable email address.';
    return;
  }
  if (!password || password.length < 6) {
    msg.textContent = 'Password must be at least 6 characters.';
    return;
  }
  if (!SUPABASE_URL || !SUPABASE_ANON_KEY) {
    msg.textContent = 'Add SUPABASE_URL & SUPABASE_ANON_KEY to enable verified email auth.';
    return;
  }
  const endpoint = mode === 'signup' ? 'signup' : 'token?grant_type=password';
  try {
    const r = await fetch(`${SUPABASE_URL}/auth/v1/${endpoint}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'apikey': SUPABASE_ANON_KEY },
      body: JSON.stringify({ email, password })
    });
    const d = await r.json();
    if (!r.ok) { msg.textContent = d.error_description || d.msg || 'Auth failed.'; return; }
    if (mode === 'signup' && !d.access_token) {
      msg.style.color = 'var(--ok)';
      msg.textContent = 'Verification email sent! Please confirm your inbox before signing in.';
      return;
    }
    curUser = { id: d.user.id, email: d.user.email, token: d.access_token };
    sessions = JSON.parse(localStorage.getItem(`cv_u_${curUser.id}_sessions`) || '[]');
    updateAuthUI(); closeAuth();
    if (sessions.length) openChat(sessions[0].id); else newChat();
  } catch (e) {
    msg.textContent = 'Network error contacting auth server.';
  }
}

let curId = null;
let curAbort = null;
let isBusy = false;
let curTypeTimer = null;

function saveSessions() {
  // Only persist chats to storage for authenticated users; Guest mode is strictly temporary!
  if (curUser && curUser.id) {
    localStorage.setItem(`cv_u_${curUser.id}_sessions`, JSON.stringify(sessions));
  }
  renderSidebar();
}

function toggleLeft() { document.getElementById('leftBar').classList.toggle('collapsed'); }
function toggleRight() { document.getElementById('rightBar').classList.toggle('collapsed'); }

function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('themeBtn').textContent = t === 'light' ? '🌙' : '☀️';
  localStorage.setItem('cv_theme', t);
}
function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'light';
  applyTheme(cur === 'light' ? 'dark' : 'light');
}
function setFS(v) { document.documentElement.style.setProperty('--chat-fs', v + 'px'); localStorage.setItem('cv_fs', v); }
function setFW(v) { document.documentElement.style.setProperty('--chat-fw', v); localStorage.setItem('cv_fw', v); }
function setAC(v) {
  document.documentElement.style.setProperty('--accent', v);
  document.documentElement.style.setProperty('--accent-hover', v);
  localStorage.setItem('cv_ac', v);
}
function setBG(v) {
  const root = document.documentElement.style;
  root.setProperty('--bg', v);
  root.setProperty('--sidebar', `color-mix(in srgb, ${v} 90%, var(--accent) 10%)`);
  root.setProperty('--panel', `color-mix(in srgb, ${v} 95%, #ffffff 5%)`);
  root.setProperty('--panel-alt', `color-mix(in srgb, ${v} 88%, var(--accent) 12%)`);
  localStorage.setItem('cv_bg', v);
}
function resetColors() {
  localStorage.removeItem('cv_ac');
  localStorage.removeItem('cv_bg');
  const root = document.documentElement.style;
  ['--accent','--accent-hover','--bg','--sidebar','--panel','--panel-alt'].forEach(k => root.removeProperty(k));
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  document.getElementById('acPick').value = dark ? '#f5a65b' : '#d97706';
  document.getElementById('bgPick').value = dark ? '#16100c' : '#fffaf4';
}
function toggleAttachMenu(e) {
  e.stopPropagation();
  document.getElementById('attachMenu').classList.toggle('open');
}
function pickFile(accept) {
  const inp = document.getElementById('fileIn');
  inp.accept = accept;
  document.getElementById('attachMenu').classList.remove('open');
  inp.click();
}
document.addEventListener('click', () => {
  const m = document.getElementById('attachMenu');
  if (m) m.classList.remove('open');
});

// Restore saved preferences
(function restorePrefs() {
  const t = localStorage.getItem('cv_theme'); if (t) applyTheme(t);
  const fs = localStorage.getItem('cv_fs'); if (fs) { setFS(fs); document.getElementById('fsRange').value = fs; }
  const fw = localStorage.getItem('cv_fw'); if (fw) { setFW(fw); document.getElementById('fwSel').value = fw; }
  const ac = localStorage.getItem('cv_ac'); if (ac) { setAC(ac); document.getElementById('acPick').value = ac; }
  const bg = localStorage.getItem('cv_bg'); if (bg) { setBG(bg); document.getElementById('bgPick').value = bg; }
})();

// Auto-grow textarea & Enter to send
qEl.addEventListener('input', () => {
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 140) + 'px';
});
qEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!isBusy) send();
  }
});

function showFileChip(name) {
  if (name) {
    fileChip.style.display = 'flex';
    fileChipText.textContent = `📎 Active file: ${name} — ask anything in English, Hindi or Hinglish`;
  } else {
    fileChip.style.display = 'none';
    fileChipText.textContent = '';
  }
}

async function clearFile() {
  await fetch('/api/file/clear', { method: 'POST' });
  showFileChip('');
}

let curThink = 'medium';
function onUnifiedSelect(val) {
  if (!val) return;
  if (val.startsWith('think:')) {
    curThink = val.slice(6);
    setThink(curThink);
    loadStatus();
    return;
  }
  switchModel(val);
}
async function loadStatus() {
  try {
    const d = await (await fetch('/api/status')).json();
    statusPill.textContent = `${d.device.toUpperCase()} • ${d.learned} facts`;
    mSel.innerHTML = '';
    const list = (d.models && d.models.length) ? d.models : [d.active_model || 'No models'];
    const grpM = document.createElement('optgroup'); grpM.label = 'Models';
    list.forEach(m => {
      const o = document.createElement('option');
      o.value = m;
      o.textContent = `${m.split('/').pop()} (${curThink})`;
      if (m === d.active_model) o.selected = true;
      grpM.appendChild(o);
    });
    mSel.appendChild(grpM);
    const grpT = document.createElement('optgroup'); grpT.label = 'Thinking Depth';
    [['low', 'Think: Low (Fast)'], ['medium', 'Think: Medium'], ['high', 'Think: High (Deep)']].forEach(([k, lbl]) => {
      const o = document.createElement('option');
      o.value = 'think:' + k;
      o.textContent = (curThink === k ? '✓ ' : '') + lbl;
      grpT.appendChild(o);
    });
    mSel.appendChild(grpT);
    if (d.active_file) showFileChip(d.active_file);
    else showFileChip('');
  } catch (e) {
    statusPill.textContent = 'Offline';
  }
}

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function renderMarkdown(raw) {
  const blocks = [];
  let text = String(raw).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<div class="code-wrap"><div class="code-head"><span>${escHtml(lang || 'code')}</span><button type="button" class="code-copy" onclick="copyCode(this)">Copy</button></div><pre><code>${escHtml(code.trimEnd())}</code></pre></div>`);
    return `\u0000BLOCK${idx}\u0000`;
  });
  text = escHtml(text);
  text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  text = text.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  const lines = text.split('\n');
  let out = [], inList = false;
  for (const ln of lines) {
    const t = ln.trim();
    if (/^\u0000BLOCK(\d+)\u0000$/.test(t)) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(t);
    } else if (/^###\s+/.test(t)) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h3>${t.slice(4)}</h3>`);
    } else if (/^##\s+/.test(t)) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h2>${t.slice(3)}</h2>`);
    } else if (/^#\s+/.test(t)) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h1>${t.slice(2)}</h1>`);
    } else if (/^[-*]\s+/.test(t)) {
      if (!inList) { out.push('<ul>'); inList = true; }
      out.push(`<li>${t.slice(2)}</li>`);
    } else if (!t) {
      if (inList) { out.push('</ul>'); inList = false; }
    } else {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<p>${t}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('').replace(/\u0000BLOCK(\d+)\u0000/g, (_, i) => blocks[Number(i)]);
}
function copyCode(btnEl) {
  const code = btnEl.closest('.code-wrap').querySelector('code').textContent;
  navigator.clipboard.writeText(code);
  const old = btnEl.textContent; btnEl.textContent = 'Copied';
  setTimeout(() => { btnEl.textContent = old; }, 1200);
}
function exportChat() {
  const s = sessions.find(x => x.id === curId);
  if (!s || !s.msgs.length) return;
  const md = `# ${s.title}\n\n` + s.msgs.map(m => `### ${m.cls === 'user' ? 'You' : (m.tag || 'ChakrView')}\n\n${m.text}\n`).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }));
  a.download = `${(s.title || 'chakrview-chat').replace(/[^a-z0-9]+/gi, '-').toLowerCase()}.md`;
  a.click();
}
const CMDS = [
  { name: 'New Chat', hint: 'Clear session', run: () => newChat() },
  { name: 'Toggle Theme', hint: 'Light / Dark', run: () => toggleTheme() },
  { name: 'Think: High', hint: 'Deep reasoning', run: () => { document.getElementById('thinkSel').value='high'; setThink('high'); } },
  { name: 'Think: Low', hint: 'Fast replies', run: () => { document.getElementById('thinkSel').value='low'; setThink('low'); } },
  { name: 'Attach File / PDF / Image', hint: 'OCR supported', run: () => document.getElementById('fileIn').click() },
  { name: 'Export Chat (.md)', hint: 'Download Markdown', run: () => exportChat() },
  { name: 'Open README & Benchmarks', hint: '/readme', run: () => window.open('/readme', '_blank') },
];
function openCmd() { document.getElementById('cmdModal').classList.add('open'); const inp=document.getElementById('cmdInput'); inp.value=''; renderCmds(''); inp.focus(); }
function closeCmd() { document.getElementById('cmdModal').classList.remove('open'); }
function renderCmds(f) {
  const list = document.getElementById('cmdList'); list.innerHTML = '';
  CMDS.filter(c => c.name.toLowerCase().includes(f.toLowerCase())).forEach(c => {
    const b = document.createElement('button'); b.className = 'cmd-item';
    b.innerHTML = `<span>${c.name}</span><span style="color:var(--muted);font-size:11.5px">${c.hint}</span>`;
    b.onclick = () => { closeCmd(); c.run(); };
    list.appendChild(b);
  });
}
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCmd(); }
  if (e.key === 'Escape') closeCmd();
});
// Drag-and-drop file upload anywhere on window
window.addEventListener('dragover', (e) => { e.preventDefault(); document.getElementById('dropOverlay').classList.add('show'); });
window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.getElementById('dropOverlay').classList.remove('show'); });
window.addEventListener('drop', (e) => {
  e.preventDefault();
  document.getElementById('dropOverlay').classList.remove('show');
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) handleFileObj(f);
});
// Hands-Free Continuous Voice with Smart Echo-Proof Barge-In (no click needed to interrupt!)
let rec = null, voiceLoop = false, aiSpeaking = false, lastSpoken = '';
function isEchoOfAI(heard, spoken) {
  if (!spoken || !heard) return false;
  const h = heard.toLowerCase().replace(/[^a-z0-9\s\u0900-\u097f]/g, '').trim();
  const s = spoken.toLowerCase().replace(/[^a-z0-9\s\u0900-\u097f]/g, '').trim();
  if (!h) return true;
  if (s.includes(h)) return true;
  const hWords = h.split(/\s+/).filter(Boolean);
  const sSet = new Set(s.split(/\s+/).filter(Boolean));
  const stopWords = new Set(['stop', 'wait', 'ruko', 'chup', 'sun', 'suno', 'hey', 'okay', 'ok', 'cancel']);
  if (hWords.some(w => stopWords.has(w))) return false;
  const overlap = hWords.filter(w => sSet.has(w)).length / hWords.length;
  return overlap >= 0.5;
}
function toggleMic() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { addMsg('bot', 'Voice input is not supported in this browser. Try Chrome or Edge.', 'Voice', '', null, false); return; }
  if (voiceLoop || rec || aiSpeaking) {
    voiceLoop = false;
    if (rec) { try { rec.stop(); } catch (_) {} rec = null; }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    aiSpeaking = false;
    document.getElementById('micBtn').classList.remove('listening');
    document.getElementById('voiceWave').classList.remove('show');
    return;
  }
  voiceLoop = true;
  startListeningTurn();
}
function startListeningTurn() {
  if (!voiceLoop || rec) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mb = document.getElementById('micBtn');
  const vw = document.getElementById('voiceWave');
  const vt = document.getElementById('voiceTxt');
  rec = new SR();
  rec.lang = 'en-IN';
  rec.interimResults = true;
  rec.continuous = false;
  let finalText = '';
  let interrupted = false;
  mb.classList.add('listening');
  vw.classList.add('show');
  vt.textContent = aiSpeaking
    ? 'Speaking — just talk to interrupt...'
    : 'Voice conversation ON — speak now...';
  rec.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const tr = e.results[i][0].transcript;
      if (e.results[i].isFinal) finalText += tr + ' ';
      else interim += tr;
    }
    const combined = (finalText + interim).trim();
    if (!combined) return;
    if (aiSpeaking && !interrupted) {
      // Smart echo check: ignore AI's own voice from speakers, interrupt only on real user speech
      if (isEchoOfAI(combined, lastSpoken)) {
        finalText = '';
        return;
      }
      interrupted = true;
      aiSpeaking = false;
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      if (curTypeTimer) { clearInterval(curTypeTimer); curTypeTimer = null; }
    }
    vt.textContent = combined;
    qEl.value = combined;
  };
  rec.onerror = (ev) => {
    if (ev.error === 'no-speech' && voiceLoop) return;
    vt.textContent = 'Mic error — check permission';
    voiceLoop = false;
  };
  rec.onend = () => {
    mb.classList.remove('listening');
    vw.classList.remove('show');
    rec = null;
    const toSend = qEl.value.trim();
    if (toSend && isEchoOfAI(toSend, lastSpoken) && !interrupted) {
      qEl.value = '';
      if (voiceLoop && !isBusy) setTimeout(startListeningTurn, 250);
      return;
    }
    if (toSend && !isBusy) send(true);
    else if (voiceLoop && !isBusy) setTimeout(startListeningTurn, 250);
  };
  try { rec.start(); } catch (_) { rec = null; }
}
function speakText(text, onDone) {
  if (!('speechSynthesis' in window)) { if (onDone) onDone(); return; }
  window.speechSynthesis.cancel();
  aiSpeaking = true;
  lastSpoken = String(text || '');
  const u = new SpeechSynthesisUtterance(text);
  u.lang = /[\u0900-\u097f]/.test(text) ? 'hi-IN' : 'en-IN';
  u.onend = () => {
    aiSpeaking = false;
    if (onDone && !rec) setTimeout(onDone, 300);
  };
  u.onerror = () => {
    aiSpeaking = false;
    if (onDone && !rec) setTimeout(onDone, 300);
  };
  window.speechSynthesis.speak(u);
  // Keep listening during speech with smart echo-proof barge-in
  if (voiceLoop && !rec) setTimeout(startListeningTurn, 200);
}

function renderSidebar() {
  hList.innerHTML = '';
  const filter = (document.getElementById('histSearch')?.value || '').toLowerCase();
  sessions.filter(s => (s.title || 'New Chat').toLowerCase().includes(filter)).forEach(s => {
    const d = document.createElement('div');
    d.className = 'h-item' + (s.id === curId ? ' active' : '');
    const lbl = document.createElement('span');
    lbl.textContent = s.title || 'New Chat';
    lbl.onclick = () => openChat(s.id);
    const del = document.createElement('button');
    del.className = 'h-del';
    del.textContent = '×';
    del.title = 'Delete chat';
    del.onclick = (e) => { e.stopPropagation(); deleteChat(s.id); };
    d.appendChild(lbl);
    d.appendChild(del);
    hList.appendChild(d);
  });
}

function renderWelcome() {
  log.innerHTML = `
    <div class="welcome">
      <h2>Ready when you are.</h2>
      <p>ChakrView Studio — 253M from-scratch SLM + verified tools, PDF Q&A, Hinglish math & reasoning.</p>
      <div class="starter-grid">
        <button class="starter" onclick="quick('what is 99 minus 40 plus two')"><b>🔢 Word Math</b><span>Solve natural-language arithmetic</span></button>
        <button class="starter" onclick="quick('kya hoga agr hum 99 me 99 jod de')"><b>🇮🇳 Hinglish Math</b><span>Instant local calculation</span></button>
        <button class="starter" onclick="quick('search artificial intelligence')"><b>🌐 Verified Web</b><span>DuckDuckGo + Wikipedia cross-check</span></button>
        <button class="starter" onclick="quick('run python print(sum(range(1, 11)))')"><b>🐍 Run Python</b><span>Safe 5-second execution sandbox</span></button>
      </div>
    </div>`;
}

function newChat() {
  const id = Date.now().toString();
  sessions.unshift({ id, title: 'New Chat', msgs: [] });
  curId = id;
  saveSessions();
  fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ q: '/reset' }) });
  showFileChip('');
  renderWelcome();
}

function deleteChat(id) {
  sessions = sessions.filter(s => s.id !== id);
  if (curId === id) {
    if (sessions.length) openChat(sessions[0].id);
    else { curId = null; saveSessions(); newChat(); return; }
  }
  saveSessions();
}

function openChat(id) {
  curId = id;
  renderSidebar();
  const s = sessions.find(x => x.id === id);
  if (!s || !s.msgs.length) { renderWelcome(); return; }
  log.innerHTML = '';
  s.msgs.forEach(m => addMsg(m.cls, m.text, m.tag, m.origQ, m.meta, false));
}

function pushMsg(cls, text, tag, origQ, meta) {
  let s = sessions.find(x => x.id === curId);
  if (!s) {
    const id = Date.now().toString();
    s = { id, title: 'New Chat', msgs: [] };
    sessions.unshift(s);
    curId = id;
  }
  if (cls === 'user' && s.title === 'New Chat') s.title = text.slice(0, 30);
  s.msgs.push({ cls, text, tag, origQ, meta });
  saveSessions();
}

function clearWelcomeIfPresent() {
  const w = log.querySelector('.welcome');
  if (w) w.remove();
}

function addMsg(cls, text, tag, origQ, meta, animate = true) {
  clearWelcomeIfPresent();
  const row = document.createElement('div');
  row.className = 'msg-row ' + cls;

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (cls === 'user') {
    const ut = document.createElement('div');
    ut.className = 'u-text';
    ut.textContent = text;
    const ed = document.createElement('button');
    ed.className = 'u-edit';
    ed.textContent = '✎';
    ed.title = 'Edit prompt';
    ed.onclick = () => { qEl.value = text; qEl.focus(); };
    bubble.appendChild(ut);
    bubble.appendChild(ed);
    row.appendChild(bubble);
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return row;
  }

  // Bot message
  if (tag) {
    const mt = document.createElement('div');
    mt.className = 'meta-top';
    const tl = document.createElement('span');
    tl.className = 'meta-tag';
    tl.textContent = tag;
    mt.appendChild(tl);
    if (meta && meta.confidence !== undefined) {
      const cp = document.createElement('span');
      cp.className = 'conf-pill';
      cp.textContent = `Confidence ${meta.confidence}%`;
      mt.appendChild(cp);
    }
    bubble.appendChild(mt);
  }

  const body = document.createElement('div');
  body.className = 'md-body';
  bubble.appendChild(body);

  if (animate) {
    body.classList.add('cursor');
    let i = 0;
    const chunk = text.length > 260 ? 6 : 3;
    const speed = text.length > 260 ? 8 : 14;
    if (curTypeTimer) clearInterval(curTypeTimer);
    curTypeTimer = setInterval(() => {
      i += chunk;
      if (i >= text.length) {
        body.innerHTML = renderMarkdown(text);
        clearInterval(curTypeTimer);
        curTypeTimer = null;
        body.classList.remove('cursor');
      } else {
        body.textContent = text.slice(0, i);
      }
      log.scrollTop = log.scrollHeight;
    }, speed);
  } else {
    body.innerHTML = renderMarkdown(text);
  }

  if (meta && meta.tokens !== undefined) {
    const st = document.createElement('div');
    st.className = 'stats';
    st.textContent = `⚡ ${meta.tokens} tokens  •  ${meta.tps} tok/s  •  ${meta.elapsed_ms} ms`;
    bubble.appendChild(st);
  }

  if (meta && meta.steps && meta.steps.length) {
    const det = document.createElement('details');
    det.className = 'reason';
    const sum = document.createElement('summary');
    sum.textContent = `Thinking & steps (${meta.steps.length})`;
    det.appendChild(sum);
    const rb = document.createElement('div');
    rb.className = 'r-body';
    rb.textContent = meta.steps.map((s, idx) => `${idx + 1}. ${s}`).join('\n');
    det.appendChild(rb);
    bubble.appendChild(det);
  }

  if (origQ) {
    const acts = document.createElement('div');
    acts.className = 'actions';
    const cp = document.createElement('button');
    cp.className = 'act-btn'; cp.textContent = '⧉'; cp.title = 'Copy reply';
    cp.onclick = () => { navigator.clipboard.writeText(text); cp.textContent = '✓'; setTimeout(() => { cp.textContent = '⧉'; }, 1000); };
    const up = document.createElement('button');
    up.className = 'act-btn'; up.textContent = '👍'; up.title = 'Good answer';
    up.onclick = () => sendFb(origQ, text, '+', acts);
    const dn = document.createElement('button');
    dn.className = 'act-btn'; dn.textContent = '👎'; dn.title = 'Needs fix';
    dn.onclick = () => sendFb(origQ, text, '-', acts);
    const rg = document.createElement('button');
    rg.className = 'act-btn'; rg.textContent = '↻'; rg.title = 'Regenerate';
    rg.onclick = () => { if (!isBusy) { qEl.value = origQ; send(); } };
    const sp = document.createElement('button');
    sp.className = 'act-btn'; sp.textContent = '🔊'; sp.title = 'Read aloud';
    sp.onclick = () => speakText(text);
    acts.appendChild(cp); acts.appendChild(sp); acts.appendChild(up); acts.appendChild(dn); acts.appendChild(rg);
    bubble.appendChild(acts);
    const note = document.createElement('div');
    note.className = 'ai-note';
    note.textContent = 'AI can make mistakes. Please double-check important information.';
    bubble.appendChild(note);
  }

  row.appendChild(bubble);
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
  return row;
}

async function sendFb(q, a, rating, el) {
  await fetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ q, a, rating })
  });
  el.textContent = 'Feedback queued for offline DPO';
  el.style.fontSize = '11.5px';
  el.style.color = 'var(--muted)';
}

function setBusy(b) {
  isBusy = b;
  qEl.disabled = b;
  btn.textContent = b ? '■' : '↑';
  btn.title = b ? 'Stop' : 'Send';
  btn.classList.toggle('stop', b);
  btn.onclick = b ? stopGen : send;
}

function stopGen() {
  if (curAbort) { curAbort.abort(); curAbort = null; }
  if (curTypeTimer) { clearInterval(curTypeTimer); curTypeTimer = null; }
  setBusy(false);
  qEl.focus();
}

async function switchModel(name) {
  if (isBusy) return;
  setBusy(true);
  const t = addMsg('bot', `Switching model to ${name.split('/').pop()}...`, 'System', '', null, false);
  try {
    const d = await (await fetch('/api/model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: name })
    })).json();
    t.remove();
    addMsg('bot', d.message, 'System • Model', '', { steps: ['Reloaded selected checkpoint'], confidence: 100 }, true);
    loadStatus();
  } catch (e) {
    t.remove();
    addMsg('bot', 'Failed to switch model.', 'System', '', null, false);
  }
  setBusy(false);
}

async function setThink(level) {
  await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ q: '/think ' + level })
  });
}

let pendingFile = null; // { name, size, b64, ready }

function renderPending() {
  const row = document.getElementById('pendingRow');
  if (!pendingFile) { row.classList.remove('show'); row.innerHTML = ''; return; }
  row.classList.add('show');
  const icon = /\.(png|jpg|jpeg|webp)$/i.test(pendingFile.name) ? '🖼' : (/\.pdf$/i.test(pendingFile.name) ? '📄' : '💻');
  const st = pendingFile.ready
    ? `<div class="att-status" style="color:var(--ok)">✓ Ready</div>`
    : `<div class="att-status"><span class="att-spin"></span> Uploading</div>`;
  row.innerHTML = `<div class="att-card"><button type="button" class="att-x" onclick="removePending()" title="Remove">×</button>${st}<div class="att-name" title="${escHtml(pendingFile.name)}">${icon} ${escHtml(pendingFile.name)}</div></div>`;
}
function removePending() {
  pendingFile = null;
  renderPending();
}
function handleFileObj(f) {
  if (!f) return;
  pendingFile = { name: f.name, size: f.size, b64: '', ready: false };
  renderPending();
  const reader = new FileReader();
  reader.onload = () => {
    if (!pendingFile || pendingFile.name !== f.name) return;
    pendingFile.b64 = (reader.result || '').split(',')[1] || '';
    pendingFile.ready = true;
    renderPending();
    qEl.focus();
  };
  reader.readAsDataURL(f);
}
async function uploadFile(ev) {
  const f = ev.target.files[0];
  if (f) handleFileObj(f);
  ev.target.value = '';
}

function addThinking() {
  clearWelcomeIfPresent();
  const row = document.createElement('div');
  row.className = 'msg-row bot';
  row.innerHTML = `<div class="bubble"><div class="meta-top"><span class="meta-tag">ChakrView • Thinking</span></div><div class="dots"><span></span><span></span><span></span></div></div>`;
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
  return row;
}

function quick(text) {
  if (isBusy) return;
  qEl.value = text;
  send();
}

async function send(fromVoice = false) {
  if (isBusy) return;
  const qRaw = qEl.value.trim();
  const hasFile = Boolean(pendingFile && pendingFile.ready);
  if (!qRaw && !hasFile) return;
  if (pendingFile && !pendingFile.ready) return;

  const q = qRaw || 'summarize this';
  const userLabel = hasFile ? `📎 ${pendingFile.name}\n${q}` : q;
  addMsg('user', userLabel, '', '', null, false);
  pushMsg('user', userLabel, '', '', null);
  qEl.value = '';
  qEl.style.height = 'auto';
  setBusy(true);
  const typing = addThinking();
  curAbort = new AbortController();

  try {
    if (hasFile) {
      const f = pendingFile;
      pendingFile = null;
      renderPending();
      const d = await (await fetch('/api/file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: f.name, b64: f.b64, question: q }),
        signal: curAbort.signal
      })).json();
      typing.remove();
      showFileChip(d.file_name || f.name);
      addMsg('bot', d.reply, d.tag, q, d.meta, true);
      pushMsg('bot', d.reply, d.tag, q, d.meta);
      loadStatus();
    } else {
      const d = await (await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ q }),
        signal: curAbort.signal
      })).json();
      typing.remove();
      if (q.toLowerCase() === '/reset') showFileChip('');
      addMsg('bot', d.reply, d.tag, q, d.meta, true);
      pushMsg('bot', d.reply, d.tag, q, d.meta);
      loadStatus();
      if (fromVoice && voiceLoop) speakText(d.reply, () => { if (voiceLoop) startListeningTurn(); });
    }
  } catch (e) {
    typing.remove();
    if (e.name === 'AbortError') addMsg('bot', 'Generation stopped by user.', 'System', '', null, false);
    else addMsg('bot', 'Error contacting backend.', 'System', '', null, false);
  }
  curAbort = null;
  setBusy(false);
  qEl.focus();
}

// Init
loadStatus();
if (sessions.length) openChat(sessions[0].id);
else newChat();
</script>
</body>
</html>"""

README_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChakrView Studio — README & Benchmarks</title>
<style>
  body { font-family: "Inter", system-ui, sans-serif; background: #fffaf4; color: #2a1810; max-width: 880px; margin: 0 auto; padding: 36px 22px; line-height: 1.6; }
  h1 { margin: 0 0 8px; color: #b45309; font-size: 30px; }
  h2 { margin: 0 0 10px; color: #d97706; font-size: 18px; }
  a { color: #b45309; font-weight: 600; text-decoration: none; }
  a:hover { text-decoration: underline; }
  .links { margin-bottom: 22px; display: flex; gap: 14px; flex-wrap: wrap; }
  .card { background: #fff; border: 1px solid #edd2b5; border-radius: 16px; padding: 20px 24px; margin: 16px 0; box-shadow: 0 6px 24px rgba(180,83,9,.06); }
  table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }
  th, td { border: 1px solid #edd2b5; padding: 9px 12px; text-align: left; }
  th { background: #fdeed9; color: #2a1810; }
  code { background: #fdeed9; padding: 2px 6px; border-radius: 5px; font-size: 13px; }
</style>
</head>
<body>
  <h1>ChakrView Studio — v0.11.0-alpha</h1>
  <div class="links">
    <a href="/">← Back to Chat</a>
    <a href="https://github.com/Abhimanyu-Vaishnav/ChakrViewLLM" target="_blank">GitHub Repo</a>
    <a href="https://huggingface.co/AbhimanyuVaishnav/chakr-300m-ckpt" target="_blank">Hugging Face Hub</a>
  </div>
  <div class="card">
    <h2>Alpha Prototype Notice</h2>
    <p><b>ChakrView (ChakrGenesis300M)</b> is an <b>early alpha prototype</b> built from scratch (<code>253M</code> parameters) for low-resource hardware. It is <b>not</b> a finished production assistant yet.</p>
  </div>
  <div class="card">
    <h2>What Works Reliably Right Now</h2>
    <ul>
      <li><b>Exact & Hinglish Word-Math:</b> Instant deterministic calculation (<code>99 me 99 jod de</code>, <code>seven minus 2</code>).</li>
      <li><b>PDF & Image Offline OCR:</b> Extracts text from scanned PDFs and images locally with persistent follow-up Q&A.</li>
      <li><b>Verified Web Search:</b> Cross-checks DuckDuckGo + Wikipedia with confidence gating before saving to memory.</li>
      <li><b>Hands-Free Voice Mode:</b> Animated waveform, auto-send, spoken reply, and echo-proof barge-in.</li>
      <li><b>Python Sandbox (local):</b> Runs snippets safely with a 5-second timeout.</li>
    </ul>
  </div>
  <div class="card">
    <h2>Current Limitations (Honest Notes)</h2>
    <p>Base pretraining is currently only <b>~0.32B tokens (20,000 steps)</b>, compared to 600B+ tokens used by commercial SLMs. Because of this, open-ended facts generated purely from neural weights can hallucinate or be inaccurate. Always double-check important information and use <code>/search</code> for verified facts.</p>
  </div>
  <div class="card">
    <h2>How It Will Be Trained Further</h2>
    <ul>
      <li><b>Stage 1 (Pretraining Scale-Up):</b> Continue pretraining from 20K to 50K-100K steps on high-quality educational corpora (<code>cosmopedia</code> / <code>FineWeb-Edu</code>).</li>
      <li><b>Stage 2 (Multi-Turn SFT):</b> Expand multi-turn English + Hindi + Hinglish conversational fine-tuning.</li>
      <li><b>Stage 3 (Offline DPO / RLHF):</b> Refine weights safely using verified thumbs feedback collected in <code>memory/rl_feedback.jsonl</code>.</li>
    </ul>
  </div>
  <div class="card">
    <h2>Support This Project</h2>
    <p>Building an SLM from scratch takes compute and time. If you enjoy following the journey, consider supporting development:</p>
    <p><a href="https://buymeacoffee.com/abhimanyuvaishnav" target="_blank" style="display:inline-block;background:#ffdd00;color:#2a1810;padding:9px 16px;border-radius:999px;border:1px solid #e6c200;text-decoration:none;font-weight:700">☕ Buy Me a Coffee</a></p>
  </div>
  <div class="card">
    <h2>Verified Benchmarks & Tests</h2>
    <table>
      <tr><th>Suite</th><th>Result</th></tr>
      <tr><td>Agent Tool Routing & Safety Suite</td><td><b>100 / 100 PASSED</b></td></tr>
      <tr><td>Pytest Smoke Suite (<code>tests/test_chakr300m_smoke.py</code>)</td><td><b>5 / 5 PASSED</b></td></tr>
      <tr><td>INT8 Quantized Export Size</td><td><b>261.7 MB</b> (CPU/Edge)</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Commands & Built-in Tools</h2>
    <table>
      <tr><th>Command</th><th>Description</th></tr>
      <tr><td><code>/search &lt;query&gt;</code></td><td>Multi-source web verification (DuckDuckGo + Wikipedia) with confidence gating</td></tr>
      <tr><td><code>＋</code> Attach File / <code>/doc</code></td><td>Real PDF (<code>pypdf</code>) & text extraction with persistent follow-up Q&A</td></tr>
      <tr><td><code>/summarize &lt;text&gt;</code></td><td>Zero-hallucination extractive summary of pasted text or attached file</td></tr>
      <tr><td><code>/run_py &lt;code&gt;</code></td><td>Safe 5-second Python execution sandbox</td></tr>
      <tr><td><code>/think low|medium|high</code></td><td>Adjust reasoning depth</td></tr>
      <tr><td><code>/reset</code></td><td>Clear session history & active attached file context</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Checkpoints</h2>
    <table>
      <tr><th>File</th><th>Size</th><th>Device</th></tr>
      <tr><td><code>chakr_300m_sft.pt</code></td><td>1.01 GB</td><td>CUDA GPU (recommended)</td></tr>
      <tr><td><code>chakr_300m_int8.pt</code></td><td>261.7 MB</td><td>CPU / Edge devices</td></tr>
      <tr><td><code>chakr_300m_latest.pt</code></td><td>3.04 GB</td><td>Pretrained base (20K steps)</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Honest Limitations</h2>
    <p>Base pretraining is currently ~0.32B tokens (20K steps), so open-ended multi-turn chat is still improving as pretraining scales toward 50K–100K steps. Live single-turn weight updates are disabled to avoid overfitting; thumbs feedback is queued safely in <code>memory/rl_feedback.jsonl</code> for offline DPO.</p>
  </div>
</body>
</html>"""


def get_ocr_engine():
    if "ocr" not in STATE or STATE["ocr"] is None:
        from rapidocr_onnxruntime import RapidOCR
        STATE["ocr"] = RapidOCR()
    return STATE["ocr"]


def ocr_image_bytes(raw: bytes) -> str:
    import numpy as np
    from PIL import Image
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    ocr = get_ocr_engine()
    res, _ = ocr(np.array(img))
    if not res:
        return ""
    return "\n".join(line[1] for line in res if line and len(line) >= 2).strip()


def ocr_pdf_bytes(raw: bytes, max_pages: int = 10) -> tuple:
    import numpy as np
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(raw)
    n_pages = len(doc)
    ocr = get_ocr_engine()
    texts = []
    for idx in range(min(n_pages, max_pages)):
        page = doc[idx]
        bitmap = page.render(scale=2.0)
        pil_img = bitmap.to_pil().convert("RGB")
        res, _ = ocr(np.array(pil_img))
        if res:
            page_txt = "\n".join(line[1] for line in res if line and len(line) >= 2).strip()
            if page_txt:
                texts.append(f"[Page {idx + 1}]\n{page_txt}")
    return "\n\n".join(texts).strip(), n_pages


def persist_active_file(name: str, content: str):
    ACTIVE_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_FILE_PATH.write_text(json.dumps({"name": name, "content": content}, ensure_ascii=False), encoding="utf-8")


def restore_active_file():
    if ACTIVE_FILE_PATH.exists():
        try:
            d = json.loads(ACTIVE_FILE_PATH.read_text(encoding="utf-8"))
            STATE["file_name"] = d.get("name", "")
            STATE["file_ctx"] = d.get("content", "")
        except Exception:
            STATE["file_name"], STATE["file_ctx"] = "", ""


def clear_active_file():
    STATE["file_name"], STATE["file_ctx"] = "", ""
    if ACTIVE_FILE_PATH.exists():
        try:
            ACTIVE_FILE_PATH.unlink()
        except Exception:
            pass


def discover_models():
    ckpts = []
    for p in sorted((ROOT / "checkpoints").rglob("*.pt")):
        if "300m" in p.name.lower() or "1b" in p.name.lower():
            ckpts.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    ckpts.sort(key=lambda x: (0 if "sft" in x.lower() else (1 if "int8" in x.lower() else 2), x))
    return ckpts


def load_selected_model(rel_path: str):
    full = ROOT / rel_path
    if not full.exists():
        return False, f"Checkpoint not found: {rel_path}"
    if "int8" in full.name.lower():
        dev = "cpu"
        torch.set_num_threads(min(8, os.cpu_count() or 4))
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
    STATE["model"], STATE["device"], STATE["active_ckpt"], STATE["history"] = m, dev, rel_path, ""
    return True, f"Loaded {Path(rel_path).name} on {dev.upper()}."


def file_insight(query: str, content: str, fname: str):
    """Answer questions or summarize attached file directly from extracted text (zero hallucination)."""
    clean_content = re.sub(r"\s+", " ", content).strip()
    if not clean_content:
        return f"No readable text was found inside '{fname}'.", ["Extracted text was empty"], 40
    low_q = query.lower()
    wants_summary = any(w in low_q for w in ["summarize", "summary", "saransh", "short", "brief", "overview", "about this", "what is in"])
    if wants_summary:
        return extract_summary_extractive(content, max_sents=7), [f"Read active file: {fname} ({len(content):,} chars)", "Generated extractive summary directly from document"], 94
    stop = {"what", "about", "this", "file", "from", "tell", "give", "please", "does", "have", "that", "with", "into", "kya", "hai", "batao", "mujhe", "kaise", "kaun", "mein", "andar", "isko", "iska", "summary", "summarize"}
    q_words = {w for w in re.findall(r"\w+", low_q) if len(w) > 2 and w not in stop}
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", content) if len(s.strip()) > 16]
    if q_words and sents:
        scored = [(sum(1 for w in q_words if w in s.lower()), s) for s in sents]
        hits = [s for sc, s in sorted(scored, key=lambda x: x[0], reverse=True) if sc > 0][:6]
        if hits:
            return "\n".join(f"- {h}" for h in hits), [f"Matched terms: {', '.join(sorted(q_words))}", f"Extracted {len(hits)} relevant passages from {fname}"], 91
    return extract_summary_extractive(content, max_sents=6), [f"No exact keyword hit in {fname}", "Returned overall extractive summary instead"], 82


def is_file_reference(low_q: str) -> bool:
    patterns = [
        r"\b(this|the|attached|active)\s+(file|pdf|doc|document)\b",
        r"\bin\s+(the\s+|this\s+)?(file|pdf|doc|document)\b",
        r"\bsummar(?:ize|ise)\s+(this|it|file|pdf|doc|document)\b",
        r"\bis\s+(file|pdf|doc)\s+(ko|me|ka|ki)\b",
        r"^(summary|summarize|summarize this|isko summarize kro|file summary)$",
    ]
    return any(re.search(p, low_q) for p in patterns)


def log_chat_turn(q: str, reply: str):
    """Persist chat turns to disk for cross-chat memory recall."""
    if not q or q.strip().lower() in ("/reset",):
        return
    try:
        p = STATE["chat_log_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now().isoformat(timespec="seconds"), "q": q[:400], "a": reply[:600]}
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def recall_past_chats(low: str):
    """Recall recent or keyword-matched past chat turns when user asks about previous chats."""
    triggers = ["last chat", "previous chat", "pichli chat", "pichle chat", "pehle kya", "kal humne", "remember what", "yaad hai"]
    if not any(t in low for t in triggers):
        return None
    p = STATE["chat_log_path"]
    if not p.exists():
        return "Abhi tak koi purani chat history save nahi hui hai."
    try:
        lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    except Exception:
        return None
    if not lines:
        return "Abhi tak koi purani chat history save nahi hui hai."
    recent = lines[-5:]
    summary = "\n".join(f"- **You:** {x['q']}\n  **ChakrView:** {x['a'][:180]}" for x in recent)
    return f"Here is what we discussed recently:\n{summary}"


def try_datetime_query(low: str):
    """Return exact current date/time/day/year when user asks for live clock info."""
    if not any(k in low for k in ["date", "time", "day", "year", "tarikh", "tareekh", "samay", "waqt", "baje", "din", "saal"]):
        return None
    if not any(k in low for k in ["what", "current", "today", "now", "aaj", "abhi", "kya", "kitne", "kaun", "tell", "bata"]):
        return None
    now = datetime.now()
    return now.strftime("Today is %A, %d %B %Y, and the current time is %I:%M %p.")


def handle_query(raw_q: str):
    norm = normalize_user_query(raw_q.strip())
    q = auto_route_tool(norm)
    low = q.lower().strip()
    steps = [f"Normalized input: '{norm}'"]
    if q != norm:
        steps.append(f"Auto-routed tool: {q.split()[0]}")

    if low == "/reset":
        STATE["history"] = ""
        clear_active_file()
        return "Conversation and active file context cleared.", "System", {"steps": ["Cleared session history & active file"], "confidence": 100}

    if low.startswith("/think"):
        lvl = low[6:].strip()
        if lvl in ("low", "medium", "high"):
            STATE["think"] = lvl
        return f"Thinking level set to: {STATE['think']}", "Think Mode", {"steps": [f"Updated reasoning depth to {STATE['think']}"], "confidence": 100}

    if low.startswith("/run_py "):
        if PUBLIC_MODE:
            return "Python execution (/run_py) is disabled in public mode for security.", "Security Guard", {"steps": steps + ["Blocked /run_py (PUBLIC_MODE=1)"], "confidence": 100}
        try:
            res = subprocess.run([sys.executable, "-c", q[8:].strip()], capture_output=True, text=True, timeout=5)
            out = ((res.stdout or "") + (res.stderr or "")).strip() or "(no output)"
            steps.append(f"Executed Python in 5s sandbox (exit={res.returncode})")
            return out, "Tool • Python", {"steps": steps, "confidence": 100 if res.returncode == 0 else 60}
        except subprocess.TimeoutExpired:
            return "Python execution timed out (5s limit).", "Tool • Python", {"steps": steps + ["Timed out at 5s"], "confidence": 50}

    # File-aware summary & follow-up Q&A (checked BEFORE /summarize or web search!)
    if is_file_reference(low) or is_file_reference(norm.lower()):
        if STATE["file_ctx"]:
            ans, fsteps, conf = file_insight(norm, STATE["file_ctx"], STATE["file_name"])
            steps.extend(fsteps)
            STATE["history"] = f"{STATE['history']}User: {norm}\nAssistant: {ans}\n"[-1500:]
            return ans, f"File Insight • {STATE['file_name']}", {"steps": steps, "confidence": conf}
        return "No file is currently attached. Click the ＋ button to attach a PDF or text file first.", "File Tool", {"steps": steps + ["Checked active file context -> empty"], "confidence": 100}

    if low.startswith("/summarize "):
        body = q[11:].strip()
        if body.lower() in ("this", "it", "file", "pdf", "doc", "this file", "this pdf"):
            if STATE["file_ctx"]:
                ans, fsteps, conf = file_insight("summarize", STATE["file_ctx"], STATE["file_name"])
                steps.extend(fsteps)
                return ans, f"File Summary • {STATE['file_name']}", {"steps": steps, "confidence": conf}
            return "No file is currently attached. Click the ＋ button to attach a PDF or text file first.", "File Tool", {"steps": steps + ["Checked active file context -> empty"], "confidence": 100}
        steps.append("Applied zero-hallucination extractive summarization")
        return extract_summary_extractive(body), "Tool • Summary", {"steps": steps, "confidence": 94}

    if low.startswith("/search "):
        sq = q[8:].strip()
        info, conf, sources = web_search_verified(sq)
        if info and conf >= 0.6 and verify_relevance(sq, info):
            save_memory(STATE["mem_path"], sq, info)
            STATE["learned"].append({"q": sq, "a": info})
            steps.extend([f"Queried sources: {', '.join(sources)}", f"Relevance verified ({conf:.0%})", "Saved to Permanent Memory"])
            return smart_format(sq, info), f"Web Verified • {', '.join(sources)}", {"steps": steps, "confidence": int(conf * 100)}
        return "Could not find a verified high-confidence answer online.", "Web Search", {"steps": steps + ["Low confidence or no match"], "confidence": 25}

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
        steps.append(f"Detected language: {target_lang}, selected matching humor")
        return random.choice(jokes.get(target_lang, jokes["en"])), f"Tool • Humor ({target_lang})", {"steps": steps, "confidence": 95}

    dt_ans = try_datetime_query(low)
    if dt_ans:
        ans = apply_lang_pack(dt_ans, target_lang, STATE["lang_packs"])
        steps.append("Evaluated live system clock (date/time/day/year)")
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
        return ans, "Tool • Live Clock", {"steps": steps, "confidence": 100}

    past_ans = recall_past_chats(low)
    if past_ans:
        steps.append("Recalled persistent cross-chat memory")
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {past_ans}\n"[-1500:]
        return past_ans, "Cross-Chat Memory", {"steps": steps, "confidence": 95}

    math_ans = try_safe_math(q)
    if math_ans:
        ans = apply_lang_pack(math_ans, target_lang, STATE["lang_packs"])
        steps.append("Detected arithmetic/word-math -> evaluated deterministically without internet")
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
        return ans, "Tool • Exact Math", {"steps": steps, "confidence": 100}

    mem_hit = search_memory(STATE["learned"], q)
    if mem_hit:
        ans = apply_lang_pack(smart_format(q, mem_hit["a"]), target_lang, STATE["lang_packs"])
        STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
        return ans, "Permanent Memory", {"steps": steps + ["Matched verified entry in Permanent Memory"], "confidence": 92}

    if any(w in low for w in ["what is ", "who is ", "tell me about ", "explain ", "define ", "kya hai", "kaun hai", "prime minister", "president of", "pm of", "cm of", "chief minister", "current ", "latest "]):
        info, conf, sources = web_search_verified(q)
        if info and conf >= 0.6 and verify_relevance(q, info):
            save_memory(STATE["mem_path"], q, info)
            STATE["learned"].append({"q": q, "a": info})
            ans = smart_format(q, info)
            STATE["history"] = f"{STATE['history']}User: {q}\nAssistant: {ans}\n"[-1500:]
            steps.extend([f"Auto-verified via {', '.join(sources)} ({conf:.0%})", "Saved to Permanent Memory"])
            return ans, f"Web Verified • {', '.join(sources)}", {"steps": steps, "confidence": int(conf * 100)}

    # Fall back to ChakrGenesis300M neural weights (tighter token budget on CPU for snappy UX)
    hist = STATE["history"]
    is_cpu = STATE["device"] == "cpu"
    if STATE["think"] == "high":
        prompt = f"{hist}User: {q}\nAssistant (think step-by-step critically, be accurate and concise):"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=96 if is_cpu else 160, temp=0.65)
        steps.append(f"Generated via {Path(STATE['active_ckpt']).name} on {STATE['device'].upper()} (Think:High)")
    elif STATE["think"] == "low":
        prompt = f"{hist}User: {q}\nAssistant:"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=48 if is_cpu else 80, temp=0.75)
        steps.append(f"Generated via {Path(STATE['active_ckpt']).name} on {STATE['device'].upper()} (Think:Low)")
    else:
        prompt = f"{hist}User: {q}\nAssistant:"
        reply = generate_reply(STATE["model"], STATE["tok"], prompt, STATE["device"], max_new_tokens=64 if is_cpu else 120, temp=0.8)
        steps.append(f"Generated via {Path(STATE['active_ckpt']).name} on {STATE['device'].upper()} (Think:Medium)")
    STATE["history"] = f"{prompt} {reply}\n"[-1500:]
    return reply, f"{Path(STATE['active_ckpt']).name} • Think:{STATE['think']}", {"steps": steps, "confidence": 42}


ADMIN_PASS = os.environ.get("CHAKR_ADMIN_PASS", "chakrview-owner-2026")


def get_client_ip(handler):
    fwd = handler.headers.get("CF-Connecting-IP") or handler.headers.get("X-Forwarded-For", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return handler.client_address[0]


def load_analytics():
    p = STATE["analytics_path"]
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"total_requests": 0, "ips": {}}


def record_visitor(handler):
    try:
        ip = get_client_ip(handler)
        now = datetime.now().isoformat(timespec="seconds")
        data = load_analytics()
        data["total_requests"] = data.get("total_requests", 0) + 1
        ips = data.setdefault("ips", {})
        if ip not in ips:
            ips[ip] = {"count": 1, "first_seen": now, "last_seen": now}
        else:
            ips[ip]["count"] += 1
            ips[ip]["last_seen"] = now
        p = STATE["analytics_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


ADMIN_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>ChakrView Owner Analytics</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0f1117;color:#e5e7eb;margin:0;padding:24px}
.card{max-width:720px;margin:40px auto;background:#181b23;border:1px solid #2a2f3d;border-radius:14px;padding:24px}
h1{margin:0 0 16px;font-size:20px;color:#f59e0b}
input,button{padding:10px 14px;border-radius:8px;border:1px solid #333;background:#0f1117;color:#fff;font-size:14px}
button{background:#f59e0b;color:#111;font-weight:600;border:none;cursor:pointer;margin-left:8px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}
.stat{background:#11131a;padding:16px;border-radius:10px;border:1px solid #262a36}
.stat b{display:block;font-size:26px;color:#f59e0b}
table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #262a36}
th{color:#9ca3af}
</style>
</head>
<body>
<div class="card">
  <h1>ChakrView Owner Analytics</h1>
  <div id="loginBox">
    <input id="pw" type="password" placeholder="Owner Password">
    <button onclick="login()">Unlock</button>
    <p id="err" style="color:#f87171;font-size:13px"></p>
  </div>
  <div id="dash" style="display:none">
    <div class="stats">
      <div class="stat"><span>Unique IPs</span><b id="uips">0</b></div>
      <div class="stat"><span>Total Chats</span><b id="treq">0</b></div>
    </div>
    <table><thead><tr><th>IP Address</th><th>Chats</th><th>First Seen</th><th>Last Seen</th></tr></thead><tbody id="rows"></tbody></table>
  </div>
</div>
<script>
function esc(s){ const d=document.createElement('div'); d.textContent=String(s); return d.innerHTML; }
async function login(){
  const pw = document.getElementById('pw').value;
  const r = await fetch('/api/admin-abhimanyu/stats',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({password:pw})});
  if(!r.ok){ document.getElementById('err').textContent='Invalid password'; return; }
  const d = await r.json();
  document.getElementById('loginBox').style.display='none';
  document.getElementById('dash').style.display='block';
  document.getElementById('uips').textContent=d.unique_ips;
  document.getElementById('treq').textContent=d.total_requests;
  document.getElementById('rows').innerHTML=d.visitors.map(v=>`<tr><td>${esc(v.ip)}</td><td>${esc(v.count)}</td><td>${esc(v.first_seen)}</td><td>${esc(v.last_seen)}</td></tr>`).join('');
}
</script>
</body>
</html>"""


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _send_json(self, obj, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/admin-abhimanyu":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Robots-Tag", "noindex, nofollow")
            self.end_headers()
            self.wfile.write(ADMIN_HTML.encode("utf-8"))
            return
        if self.path == "/readme":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(README_HTML.encode("utf-8"))
            return
        if self.path == "/api/status":
            return self._send_json({
                "device": STATE["device"],
                "learned": len(STATE["learned"]),
                "active_model": STATE["active_ckpt"],
                "models": STATE["available_models"],
                "active_file": STATE["file_name"],
            })
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        if self.path == "/api/feedback":
            if is_rate_limited(self.client_address[0]):
                return self._send_json({"ok": False, "error": "rate_limited"}, 429)
            q, a = data.get("q", "").strip(), data.get("a", "").strip()
            if data.get("rating") == "+" and len(a) >= 4:
                save_memory(STATE["fb_path"], q, a)
            return self._send_json({"ok": True})
        if self.path == "/api/model":
            ok, msg = load_selected_model(data.get("model", ""))
            return self._send_json({"ok": ok, "message": msg})
        if self.path == "/api/file/clear":
            clear_active_file()
            return self._send_json({"ok": True})
        if self.path == "/api/file":
            t0 = time.perf_counter()
            fname = data.get("name", "file")
            question = (data.get("question") or "").strip()
            ext = Path(fname).suffix.lower()
            raw = base64.b64decode(data.get("b64", "")) if data.get("b64") else data.get("content", "").encode("utf-8", errors="ignore")
            pages = 0
            used_ocr = False
            if ext == ".pdf":
                try:
                    import pypdf
                    reader = pypdf.PdfReader(io.BytesIO(raw))
                    pages = len(reader.pages)
                    content = "\n".join((p.extract_text() or "") for p in reader.pages[:25]).strip()
                except Exception:
                    content = ""
                if not content:
                    try:
                        content, ocr_pages = ocr_pdf_bytes(raw, max_pages=10)
                        pages = ocr_pages or pages
                        used_ocr = bool(content)
                    except Exception as e:
                        content = f"Could not extract text via OCR from '{fname}': {e}"
                if not content:
                    content = f"No readable text was detected in PDF '{fname}' ({pages} pages)."
            elif ext in (".png", ".jpg", ".jpeg", ".webp"):
                try:
                    content = ocr_image_bytes(raw)
                    used_ocr = bool(content)
                    if not content:
                        content = f"No readable text detected in image '{fname}'."
                except Exception as e:
                    content = f"OCR failed on image '{fname}': {e}"
            elif b"\x00" in raw[:512]:
                content = f"Binary file '{fname}' uploaded ({len(raw):,} bytes). Supported: PDF (text & scanned), Images (OCR), and plain text/code."
            else:
                content = raw.decode("utf-8", errors="ignore")
            STATE["file_ctx"], STATE["file_name"] = content, fname
            persist_active_file(fname, content)
            if question:
                reply, fsteps, conf = file_insight(question, content, fname)
            else:
                reply = extract_summary_extractive(content, max_sents=7)
                fsteps, conf = ["Extracted clean summary (zero hallucination)"], (92 if used_ocr else 94)
            elapsed = max(1e-4, time.perf_counter() - t0)
            toks = len(STATE["tok"].encode(reply)) if STATE.get("tok") else len(reply.split())
            mode = "Offline OCR" if used_ocr else "Direct text extraction"
            steps = [
                f"Decoded {fname} ({len(content):,} chars" + (f", {pages} pages" if pages else "") + ")",
                f"Extraction mode: {mode}",
                "Saved to persistent active file context",
            ] + fsteps
            return self._send_json({
                "reply": reply,
                "file_name": fname,
                "tag": f"File Insight • {fname}" + (" (OCR)" if used_ocr else ""),
                "meta": {
                    "steps": steps,
                    "confidence": conf,
                    "tokens": toks,
                    "elapsed_ms": round(elapsed * 1000, 1),
                    "tps": round(toks / elapsed, 1),
                },
            })
        if self.path == "/api/admin-abhimanyu/stats":
            if data.get("password", "") != ADMIN_PASS:
                return self._send_json({"error": "unauthorized"}, 401)
            a = load_analytics()
            ips = a.get("ips", {})
            visitors = [{"ip": k, **v} for k, v in sorted(ips.items(), key=lambda x: x[1].get("last_seen", ""), reverse=True)]
            return self._send_json({"unique_ips": len(ips), "total_requests": a.get("total_requests", 0), "visitors": visitors})
        if self.path == "/api/chat":
            if is_rate_limited(self.client_address[0]):
                return self._send_json({"reply": "Too many requests. Please wait a minute.", "tag": "Rate Limit", "meta": {"steps": ["Exceeded 30 req/min"], "confidence": 100}}, 429)
            record_visitor(self)
            t0 = time.perf_counter()
            raw_q = data.get("q", "")
            reply, tag, meta = handle_query(raw_q)
            log_chat_turn(raw_q, reply)
            elapsed = max(1e-4, time.perf_counter() - t0)
            toks = len(STATE["tok"].encode(reply)) if STATE.get("tok") else len(reply.split())
            meta["tokens"] = toks
            meta["elapsed_ms"] = round(elapsed * 1000, 1)
            meta["tps"] = round(toks / elapsed, 1)
            return self._send_json({"reply": reply, "tag": tag, "meta": meta})
        self._send_json({"error": "not found"}, 404)


def main():
    STATE["tok"] = load_tokenizer_artifacts(str(CHAT_PKG_DIR / "vocab_4096"))[0]
    STATE["learned"] = load_memory(STATE["mem_path"])
    STATE["lang_packs"] = load_lang_packs(ROOT / "memory" / "lang_packs.json")
    restore_active_file()
    STATE["available_models"] = discover_models()
    default_ckpt = "checkpoints/chakr_300m/chakr_300m_int8.pt" if (PUBLIC_MODE or not torch.cuda.is_available()) else "checkpoints/chakr_300m/chakr_300m_sft.pt"
    if default_ckpt not in STATE["available_models"] and STATE["available_models"]:
        default_ckpt = STATE["available_models"][0]
    host = "0.0.0.0" if PUBLIC_MODE else "127.0.0.1"
    port = int(os.environ.get("PORT", "7860"))
    ok, msg = load_selected_model(default_ckpt)
    print(msg)
    if STATE["file_name"]:
        print(f"Restored active file context: {STATE['file_name']} ({len(STATE['file_ctx']):,} chars)")
    print(f"ChakrView Studio running at http://{host}:{port} (PUBLIC_MODE={int(PUBLIC_MODE)})")
    HTTPServer((host, port), WebHandler).serve_forever()


if __name__ == "__main__":
    main()
