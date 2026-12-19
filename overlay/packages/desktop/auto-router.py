#!/usr/bin/env python3
"""Auto model router for Qwen Code Desktop Custom.
OpenAI-compatible proxy on 127.0.0.1:11435 -> Ollama 127.0.0.1:11434.
Image -> qwen3-vl:4b describes, then qwen3:8b continues.
Code -> qwen2.5-coder:7b, reasoning -> deepseek-r1:8b, else qwen3:8b.
Falls back to qwen3:8b when a specialist model is not installed.
Sticky routing: one session keeps one model to preserve Ollama KV-cache reuse;
it may switch once from the general model to a specialist, never back."""
import hashlib, json, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA = "http://127.0.0.1:11434"
MODELS = {"auto": None, "qwen3:8b": "qwen3:8b", "qwen3-vl:4b": "qwen3-vl:4b",
          "qwen2.5-coder:7b": "qwen2.5-coder:7b", "deepseek-r1:8b": "deepseek-r1:8b"}
CODE_KW = ["代码", "编程", "函数", "bug", "报错", "python", "javascript", "typescript",
           "rust", "html", "css", "脚本", "程序", "debug", "refactor", "重构", "接口", "api"]
REASON_KW = ["推理", "数学", "证明", "逻辑", "分析为什么", "计算", "方程", "概率", "think"]
EXPLICIT = [("qwen2.5-coder:7b", ["用代码模型", "切换到代码模型", "用coder", "切换到coder"]),
            ("deepseek-r1:8b", ["用推理模型", "切换到推理模型", "用deepseek", "切换到deepseek", "用r1", "切换到r1"]),
            ("qwen3:8b", ["用通用模型", "切换到通用模型", "用qwen3", "切换到qwen3"]),
            ("qwen3-vl:4b", ["用视觉模型", "切换到视觉模型", "用vl", "切换到vl"])]
SESSION_MODELS = {}
NO_THINK_MODELS = {"qwen2.5-coder:7b", "qwen3-vl:4b"}
THINK_FIELDS = ("reasoning_effort", "think", "thinking", "enable_thinking")
SESSION_LOCK = threading.Lock()

def installed():
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
            return {m["name"] for m in json.loads(r.read()).get("models", [])}
    except Exception:
        return set()

def pick(text, have):
    t = text.lower()
    if any(k in t for k in CODE_KW) and "qwen2.5-coder:7b" in have:
        return "qwen2.5-coder:7b"
    if any(k in t for k in REASON_KW) and "deepseek-r1:8b" in have:
        return "deepseek-r1:8b"
    return "qwen3:8b"

def message_text(m):
    c = m.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""

def session_key(messages):
    """Stable per-conversation key: system prompt + first user message."""
    parts = []
    for m in messages:
        if m.get("role") == "system":
            parts.append(message_text(m)[:2000])
    for m in messages:
        if m.get("role") == "user":
            parts.append(message_text(m)[:1000])
            break
    return hashlib.sha256("\n".join(parts).encode("utf-8", "ignore")).hexdigest()

def explicit_model(text, have):
    t = text.lower().replace(" ", "")
    for model, phrases in EXPLICIT:
        if model in have and any(p.replace(" ", "") in t for p in phrases):
            return model
    return None

def sticky_pick(messages, have):
    """Pick a model and keep it for the whole session (KV-cache friendly)."""
    key = session_key(messages)
    text = last_user_text(messages)
    wanted = explicit_model(text, have)
    with SESSION_LOCK:
        current = SESSION_MODELS.get(key, (None, 0))[0]
        if wanted:
            model = wanted
        elif current and current in have:
            # One-way upgrade: general -> specialist once, then stick.
            candidate = pick(text, have)
            model = candidate if current == "qwen3:8b" and candidate != current else current
        else:
            model = pick(text, have)
        SESSION_MODELS[key] = (model, time.time())
        if len(SESSION_MODELS) > 128:  # drop oldest sessions
            for old in sorted(SESSION_MODELS, key=lambda k: SESSION_MODELS[k][1])[:32]:
                SESSION_MODELS.pop(old, None)
    return model

def last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            text = message_text(m)
            low = text.lower()
            if "system-reminder" in low or low.strip().startswith("<system"):
                continue
            return text
    return ""

def sanitize_thinking(payload, model):
    """Drop thinking controls for models that reject them (coder / VL)."""
    if model not in NO_THINK_MODELS:
        return payload
    for field in THINK_FIELDS:
        payload.pop(field, None)
    for nest in ("extra_body", "options", "generationConfig"):
        if isinstance(payload.get(nest), dict):
            for field in THINK_FIELDS:
                payload[nest].pop(field, None)
    return payload

def has_image(messages):
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(p.get("type") in ("image_url", "image") for p in c if isinstance(p, dict)):
            return True
    return False

def describe_images(messages):
    """Ask VL model to describe images; return messages with images replaced by text."""
    req = {"model": "qwen3-vl:4b", "messages": messages, "stream": False}
    r = urllib.request.Request(OLLAMA + "/v1/chat/completions",
        data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as resp:
        desc = json.loads(resp.read())["choices"][0]["message"]["content"]
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            text = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            out.append({"role": m.get("role", "user"),
                        "content": (text + "\n[图片内容：" + desc + "]").strip()})
        else:
            out.append(m)
    return out

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"object": "list", "data": [
                {"id": m, "object": "model"} for m in MODELS]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        messages = payload.get("messages", [])
        requested = payload.get("model", "auto")
        have = installed()
        if requested in MODELS and requested != "auto":
            model = requested
        else:
            if has_image(messages) and "qwen3-vl:4b" in have:
                try:
                    messages = describe_images(messages)
                    payload["messages"] = messages
                except Exception:
                    model = "qwen3-vl:4b"
                    payload["model"] = model
                    return self.forward(sanitize_thinking(payload, model))
            model = sticky_pick(messages, have)
        payload["model"] = model
        self.forward(sanitize_thinking(payload, model))
    def forward(self, payload):
        r = urllib.request.Request(OLLAMA + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(r, timeout=3600)
        except urllib.error.HTTPError as e:
            body = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        self.send_response(200)
        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
        self.end_headers()
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            self.wfile.write(chunk); self.wfile.flush()

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 11435), Handler).serve_forever()
