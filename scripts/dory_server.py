#!/usr/bin/env python
"""OpenAI-compatible chat-completions server for the Dory checkpoint (HF, transformers) so the
Pi durable harness can drive it exactly like an Ollama model (same gym_pi_run.py path).

This is the "Hermes adapter" for a non-Ollama model: text in, tool calls out.
  * applies Dory's own chat template WITH tools (Qwen3-coder XML tool format)
  * parses <tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>
    into OpenAI `tool_calls` (content outside the calls becomes `content`)
  * supports stream=true (SSE chunks) and stream=false (JSON); GET /v1/models

    uv run python scripts/dory_server.py --port 8765 [--max-new 1024] [--temperature 0]
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DORY = ("/home/riju279/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/"
        "snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d")

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FN_RE = re.compile(r"<function=([A-Za-z0-9_\-]+)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_\-]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    calls = []
    for block in CALL_RE.findall(text):
        for name, body in FN_RE.findall(block):
            args = {k: v for k, v in PARAM_RE.findall(body)}
            calls.append({"id": f"call_{len(calls)}_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
    content = CALL_RE.sub("", text).strip()
    return content, calls


def coerce_args(calls: list[dict], tools) -> list[dict]:
    """XML <parameter> values are plain text; cast to the type the tool schema declares."""
    types: dict[str, dict[str, str]] = {}
    for t in tools or []:
        f = t.get("function") or {}
        types[f.get("name", "")] = {k: (v.get("type") if isinstance(v, dict) else "string")
                                    for k, v in ((f.get("parameters") or {}).get("properties") or {}).items()}
    for c in calls:
        args = json.loads(c["function"]["arguments"])
        for k, ty in types.get(c["function"]["name"], {}).items():
            if k in args and isinstance(args[k], str):
                if ty == "integer":
                    args[k] = int(float(args[k]))
                elif ty == "number":
                    args[k] = float(args[k])
                elif ty == "boolean":
                    args[k] = args[k].strip().lower() in ("true", "1", "yes")
        c["function"]["arguments"] = json.dumps(args)
    return calls


class Handler(BaseHTTPRequestHandler):
    model_id = "dory"
    lock = threading.Lock()
    tok = None
    lm = None
    max_new = 1024
    temperature = 0.0
    protocol_version = "HTTP/1.1"        # the harness reuses connections; HTTP/1.0 closes them mid-loop

    def log_message(self, fmt, *a):                               # quiet
        return

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json(200, {"object": "list", "data": [{"id": self.model_id, "object": "model", "owned_by": "gym"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        try:
            return self._do_post()
        except Exception as e:                                    # noqa: BLE001  (surface, never drop the connection)
            import traceback
            traceback.print_exc()
            return self._json(500, {"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})

    def _do_post(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        messages = req.get("messages") or []
        tools = req.get("tools") or None
        for m in messages:                                        # Dory's template needs arguments as a dict
            for c in m.get("tool_calls") or [] if m.get("role") == "assistant" else []:
                f = c.get("function") or {}
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except json.JSONDecodeError:
                        f["arguments"] = {}
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools)
        except Exception:                                        # noqa: BLE001  (template without tools arg)
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tok(text, return_tensors="pt").to(self.lm.device)
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or self.max_new)
        temp = float(req.get("temperature") if req.get("temperature") is not None else self.temperature)
        t0 = time.time()
        with self.lock, torch.no_grad():
            o = self.lm.generate(**x, max_new_tokens=max_new, do_sample=temp > 0, temperature=max(temp, 1e-5),
                                 top_p=0.95, pad_token_id=self.tok.eos_token_id)
        gen_ids = o[0, x["input_ids"].shape[1]:]
        prompt_len = int(x["input_ids"].shape[1])
        del o, x
        torch.cuda.empty_cache()                             # the card is 11.6 GB: give the KV back between requests
        raw = self.tok.decode(gen_ids, skip_special_tokens=True)
        content, calls = parse_tool_calls(raw)
        content = content.replace("</think>", "").strip()      # Dory closes its reasoning with a literal tag
        calls = coerce_args(calls, tools)          # XML parameters are text; tools want int/bool
        usage = {"prompt_tokens": prompt_len, "completion_tokens": int(gen_ids.shape[0]),
                 "total_tokens": prompt_len + int(gen_ids.shape[0])}
        finish = "tool_calls" if calls else ("length" if gen_ids.shape[0] >= max_new else "stop")
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        print(f"[dory] {len(messages)} msgs, {usage['prompt_tokens']}+{usage['completion_tokens']} tok, "
              f"{len(calls)} tool call(s), finish={finish}, {time.time() - t0:.1f}s, content={content[:80]!r}", flush=True)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")            # no Content-Length on SSE: end by closing
            self.close_connection = True
            self.end_headers()

            def chunk(delta, finish_reason=None, extra=None):
                obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": self.model_id,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
                if extra:
                    obj.update(extra)
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            chunk({"role": "assistant", "content": ""})
            if content:
                chunk({"content": content})
            for i, c in enumerate(calls):
                chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function", "function": c["function"]}]})
            chunk({}, finish)
            if (req.get("stream_options") or {}).get("include_usage"):
                chunk({}, None, {"usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": self.model_id,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    Handler.tok = AutoTokenizer.from_pretrained(DORY)
    Handler.lm = AutoModelForCausalLM.from_pretrained(DORY, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    Handler.max_new, Handler.temperature = a.max_new, a.temperature
    print(f"[dory] loaded {sum(p.numel() for p in Handler.lm.parameters()) / 1e9:.2f}B params on cuda; serving :{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
