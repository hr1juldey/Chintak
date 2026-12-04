#!/usr/bin/env python
"""OpenAI-compatible server with two arms on the SAME rendered context:

  --mode nib         frozen trunk reads the conversation once; nib decodes the four-level action
  --mode trunk-base  the frozen trunk answers through its own LM head (the control arm)

Both render the conversation with src.nib_levels.render_context (identical to training) and
tokenize that string directly. HTTP/SSE/JSON shell is reused from scripts/dory_server.py.

  /home/riju279/.local/bin/uv run python scripts/nib_server.py --mode nib --ckpt runs/nib_night/nib_s/ckpt.pt --port 8766
  /home/riju279/.local/bin/uv run python scripts/nib_server.py --mode trunk-base --port 8766
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import torch
from http.server import ThreadingHTTPServer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dory_server import Handler, coerce_args, parse_tool_calls  # noqa: E402
from src.nib_levels import TOOLS, action_to_levels, levels_to_tool_call, render_context  # noqa: E402
from src.nib_action import END_ID, CHAT_END_ID, MAX_ACTION                      # noqa: E402
from src.nib_model import Nib, NibConfig, tied_distance_logits                  # noqa: E402
from scripts.gym_agent import SYSTEM                                              # noqa: E402

K = 1024
MAX_CTX_TOKENS = 24_000
HEAD_CAP = 3072                                             # trunk-sft: most tokens the task statement may take (as trained)
JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def _text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def messages_to_turns(messages: list[dict]) -> tuple[str, str, list[dict]]:
    """OpenAI chat messages -> (system, task, turns) in render_context's shape."""
    system, task, turns = SYSTEM, "", []
    by_id: dict[int, dict] = {}
    for m in messages:
        role = m.get("role")
        if role == "system" and _text(m.get("content")).strip():
            system = _text(m["content"])
        elif role == "user" and not task:
            task = _text(m.get("content"))
        elif role == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                try:
                    args = json.loads(f.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                t = {"call": {"name": f.get("name"), "arguments": args}, "id": c.get("id", ""), "out": ""}
                turns.append(t)
                by_id[t["id"]] = t
        elif role == "tool":
            t = by_id.get(m.get("tool_call_id"))
            if t is not None:
                t["out"] = _text(m.get("content"))
    return system, task, turns


def parse_qwen_tool_calls(text: str) -> list[dict]:
    calls = []
    for i, blob in enumerate(JSON_CALL_RE.findall(text)):
        try:
            d = json.loads(blob)
        except json.JSONDecodeError:
            continue
        calls.append({"id": f"call_{i}_{uuid.uuid4().hex[:8]}", "type": "function",
                      "function": {"name": d.get("name"), "arguments": json.dumps(d.get("arguments") or {})}})
    return calls


def python_from_task(task: str) -> str:
    """The environment's python, as printed in the task ("Run the tests with: <python> -m pytest ..."). The
    codebook targets say PYTHON; the server puts the real interpreter back."""
    m = re.search(r"Run the tests with: (\S+) -m pytest", task or "")
    return m.group(1) if m else "python"


class NibHandler(Handler):
    mode = "nib"
    nib = None
    table = None
    codec = None
    model_id = "nib-s"
    max_ctx = 0                                               # trunk-sft: the context length it was trained at

    def _trunk_states(self, context: str) -> torch.Tensor:
        ids = self.tok(context, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] > MAX_CTX_TOKENS:
            ids = ids[:, -MAX_CTX_TOKENS:]
        ids = ids.to(self.lm.device)
        with torch.no_grad():
            hs = self.lm(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states[-1][0]
        return hs[-min(K, hs.shape[0]):].float()[None]

    def _nib_decode(self, states: torch.Tensor) -> tuple[dict | None, list[int], int]:
        seq, lvls, level = [END_ID], [1], 1
        scale = torch.exp(self.nib.log_scale)
        for _ in range(MAX_ACTION):
            inp = torch.tensor([seq], device=states.device)
            lv = torch.tensor([lvls], device=states.device)
            with torch.no_grad():
                h = self.nib.encode(inp, lv, states, None)[0, -1]
                nxt = int(self.nib.head(h[None])[0].argmax())
            if nxt == END_ID:
                level += 1
                if level > 4:
                    seq.append(nxt)
                    break
            seq.append(nxt)
            lvls.append(min(level, 4))
        parts, cur = [], []
        for t in seq[1:]:
            cur.append(t)
            if t == END_ID:
                parts.append(cur[:-1])
                cur = []
        parts += [cur] if cur else []
        while len(parts) < 4:
            parts.append([])
        lv = {"tool": self.tok.decode(parts[0]), "path": self.tok.decode(parts[1]),
              "old": self.tok.decode(parts[2]), "new": self.tok.decode(parts[3])}
        lv["tool"] = lv["tool"].strip()
        return (levels_to_tool_call(lv) if lv["tool"] in TOOLS else None), seq[1:], len(parts[0])

    def _nib_decode_codes(self, states: torch.Tensor, python: str) -> tuple[dict | None, list[int], int]:
        """nib-codes: tool + path as trunk tokens (cosine head), old/new text as codec_v1 symbols written back
        to words by the codebook's decoder. Same loop as scripts/nib_train_codes.free_run."""
        from src.nib_codes import CODE_LEVELS, END_C, NW0, TAIL0, symbols_to_codes, expand
        nib = self.nib
        seq, lvls, level = [END_ID], [1], 1
        for _ in range(MAX_ACTION):
            inp = torch.tensor([seq], device=states.device)
            lv = torch.tensor([lvls], device=states.device)
            with torch.no_grad():
                h = nib.encode(inp, lv, states, None)[0, -1]
                if level < CODE_LEVELS[0]:
                    nxt = int(nib.head(h[None])[0].argmax())
                    if nxt == END_ID:
                        level += 1
                        nxt = END_C if level >= CODE_LEVELS[0] else END_ID
                else:
                    slot = torch.tensor([sum(1 for x in lvls if x == level)], device=states.device)  # raw slot in level
                    nxt = int(nib.code_head(h[None], slot)[0].argmax())
                    if nxt == END_C:
                        level += 1
                        if level > 4:
                            seq.append(nxt)
                            break
            seq.append(nxt)
            lvls.append(level)
        parts = {1: [], 2: [], 3: [], 4: []}
        for s, l in zip(seq[1:], lvls[1:]):
            parts[l].append(s)
        lv = {"tool": self.tok.decode([x for x in parts[1] if x != END_ID]).strip(),
              "path": self.tok.decode([x for x in parts[2] if x not in (END_ID, END_C)]).strip()}
        for k, name in ((3, "old"), (4, "new")):
            sym = [x for x in parts[k] if x != END_C]
            ok = len(sym) >= 2 and NW0 <= sym[0] < TAIL0 and TAIL0 <= sym[1] < END_C
            nw = sym[0] - NW0 + 1 if ok else 0
            if ok and nw >= 1 and len(sym) >= 2 + 200 * nw:
                codes, tail = symbols_to_codes(sym[:2 + 200 * nw] + [END_C])
                lv[name] = self.codec.decode_codes(codes, tail) if nw else ""
            else:
                lv[name] = ""
        if lv["tool"] == "bash":
            lv["new"] = expand(lv["new"], python)
        return (levels_to_tool_call(lv) if lv["tool"] in TOOLS else None), seq[1:], len(parts[1])

    def _do_post(self):                                          # noqa: C901  (one straight path)
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        messages = req.get("messages") or []
        tools = req.get("tools") or None
        system, task, turns = messages_to_turns(messages)
        context = render_context(system, task, turns)
        t0 = time.time()
        invalid = None
        with self.lock, torch.no_grad():
            if self.mode in ("nib", "nib-codes"):
                states = self._trunk_states(context)
                if self.mode == "nib-codes":
                    call, seq, n_tool_tok = self._nib_decode_codes(states, python_from_task(task))
                else:
                    call, seq, n_tool_tok = self._nib_decode(states)
                prompt_len = int(min(MAX_CTX_TOKENS, len(self.tok(context, add_special_tokens=False).input_ids)))
                content = "" if call is not None else "[nib] stop"
                if call is None and n_tool_tok == 0:
                    content = "[nib] invalid tool"
                calls = ([{"id": f"call_0_{uuid.uuid4().hex[:8]}", "type": "function",
                           "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}]
                         if call else [])
                gen_len = len(seq)
                del states
            else:
                if self.mode == "trunk-sft":                       # same window as in training: task statement + tail
                    from scripts.ar_sft import context_ids
                    ids, _ = context_ids(self.tok, context, self.max_ctx, HEAD_CAP)
                    x = torch.tensor([ids], device=self.lm.device)
                else:
                    x = self.tok(context, add_special_tokens=False, return_tensors="pt").to(self.lm.device)
                    x = x.input_ids[:, -MAX_CTX_TOKENS:]
                o = self.lm.generate(x, max_new_tokens=int(req.get("max_tokens") or 512), do_sample=False,
                                     eos_token_id=[END_ID, CHAT_END_ID], pad_token_id=CHAT_END_ID)
                gen = o[0, x.shape[1]:]
                raw = self.tok.decode(gen, skip_special_tokens=True)
                cut = raw.find("</tool_call>")
                if cut >= 0:
                    raw = raw[:cut + len("</tool_call>")]
                _, calls = parse_tool_calls(raw)
                if not calls:
                    calls = parse_qwen_tool_calls(raw)
                content = "" if calls else raw.strip()[:400]
                prompt_len, gen_len = int(x.shape[1]), int(gen.shape[0])
                del o, x
        calls = coerce_args(calls, tools)
        torch.cuda.empty_cache()
        usage = {"prompt_tokens": prompt_len, "completion_tokens": gen_len, "total_tokens": prompt_len + gen_len}
        finish = "tool_calls" if calls else "stop"
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        print(f"[{self.mode}] {len(messages)} msgs, {prompt_len}+{gen_len} tok, {len(calls)} call(s), "
              f"finish={finish}, {time.time() - t0:.1f}s, content={content[:60]!r}", flush=True)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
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
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--mode", choices=["nib", "nib-codes", "trunk-base", "trunk-sft"], default="nib")
    ap.add_argument("--ckpt", default=str(ROOT / "runs/nib_night/nib_s/ckpt.pt"))
    ap.add_argument("--adapter", default="", help="trunk-sft: LoRA adapter written by scripts/ar_sft.py (merged into the weights)")
    a = ap.parse_args()
    d = trunk_dir()
    NibHandler.tok = AutoTokenizer.from_pretrained(d)
    NibHandler.lm = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map="cuda").eval()
    NibHandler.mode = a.mode                                    # the request path branches on "nib*" vs anything else
    if a.mode in ("nib", "nib-codes"):
        sd = torch.load(a.ckpt, map_location="cuda")
        table = NibHandler.lm.get_input_embeddings().weight.detach().float().cpu()
        nib = Nib(NibConfig(**sd["cfg"]), table).to("cuda").eval()
        nib.load_state_dict(sd["model"])
        NibHandler.nib, NibHandler.model_id = nib, "nib-s"
        print(f"[nib] loaded ckpt step {sd.get('step')} best {sd.get('best')}; "
              f"{sum(p.numel() for p in nib.parameters())/1e6:.1f}M params", flush=True)
        if a.mode == "nib-codes":
            from src.nib_codes import Codec
            NibHandler.codec = Codec("cuda")
            print(f"[nib-codes] codec_v1 on cuda: {sum(p.numel() for p in NibHandler.codec.model.parameters())/1e6:.1f}M params", flush=True)
    else:
        NibHandler.model_id = a.mode
        if a.mode == "trunk-sft":
            from src.lora import inject_lora, merge_adapter
            ck = torch.load(a.adapter, map_location="cpu")
            cfg = ck["cfg"]
            inject_lora(NibHandler.lm, cfg["r"], cfg["alpha"], 0.0)
            n = merge_adapter(NibHandler.lm, ck["sd"])
            NibHandler.max_ctx = int(cfg.get("max_ctx") or MAX_CTX_TOKENS)      # serve at the trained context length
            print(f"[trunk-sft] merged LoRA r={cfg['r']} from {a.adapter} (step {ck.get('step')}, val ce {ck.get('val_ce')}) "
                  f"into {n} projections; context cap {NibHandler.max_ctx}", flush=True)
    print(f"[{a.mode}] serving on :{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), NibHandler).serve_forever()


if __name__ == "__main__":
    main()
