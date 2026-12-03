"""Ollama baseline: the SAME prompt the Dory SR run used (and one with a real problem statement),
text in, text out, raw output kept verbatim. Usage: ollama_text_probe.py <model> <out.json> [timeout_s]"""
import json
import re
import sys
import time
import urllib.request

sys.path.insert(0, '/home/riju279/Documents/code/Chintak')
from scripts.bench_base import hunk_split, _base_file_text  # noqa: E402
from scripts.bench_one import find_episode  # noqa: E402
from scripts.dory_functional_gens import PROMPT_SR  # noqa: E402
from src.miner import TEST_RE  # noqa: E402

model, out = sys.argv[1], sys.argv[2]
NUM_CTX = int(sys.argv[4]) if len(sys.argv) > 4 else None   # None = Ollama defaults
from scripts.gym_agent import ollama_warm  # noqa: E402
print(f'warming {model}: {ollama_warm(model, NUM_CTX)} s', flush=True)
timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 900


def sr_prompt(repo, pr):
    ep = find_episode(repo, pr)
    path, prefix, gold, suffix = hunk_split(ep)
    base = _base_file_text(ep, path)
    per_file = {}
    for hh in ep.hunks:
        per_file[hh.path] = per_file.get(hh.path, 0) + 1
    hh = next(x for x in ep.hunks if x.path == path and not TEST_RE.search(x.path) and per_file[x.path] == 1)
    bl = base.splitlines()
    old_mid = '\n'.join(bl[hh.old_start - 1:hh.old_start - 1 + len(hh.old_lines)])
    before = '\n'.join(prefix.splitlines()[-120:])
    after = '\n'.join(suffix.splitlines()[:40])
    return PROMPT_SR.format(issue=ep.task_text[:1500], path=path, before=before, after=after,
                            old=old_mid, nb=len(before.splitlines()), na=len(after.splitlines())), ep


def chat(model, prompt, timeout):
    req = urllib.request.Request('http://127.0.0.1:11434/api/chat',
                                 data=json.dumps({'model': model, 'stream': False, 'options': {'num_predict': 512, 'temperature': 0, **({'num_ctx': NUM_CTX} if NUM_CTX else {})}}).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    while d.get('done_reason') == 'load' and time.time() - t0 < 600:   # never read an empty 'load' as output
        time.sleep(5)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    return d['message'].get('content', ''), d.get('done_reason'), round(time.time() - t0, 1), d.get('prompt_eval_count'), d.get('eval_count')


results = []
prompt, ep = sr_prompt('pytest', 11308)
print(f'=== {model} on pytest#11308 (issue = merge title, as Dory got it) ===', flush=True)
text, reason, secs, pe, n = chat(model, prompt, timeout)
print(f'[{secs}s, done_reason={reason}, prompt_eval={pe}, eval_count={n}] RAW OUTPUT repr[:600]:')
print(repr(text[:600]))
results.append({'case': 'pytest#11308', 'model': model, 'secs': secs, 'done_reason': reason, 'text': text, 'prompt_eval': pe, 'eval_count': n})
# a DESCRIBED episode: pick the first load-bearing one with a real problem statement
lb = json.load(open('/home/riju279/Documents/code/Chintak/results/load_bearing.json'))
for r in lb['results']:
    if not r['whole']:
        continue
    e = find_episode(r['repo'], int(r['pr']))
    t = e.task_text.strip()
    if len(t) > 300 and not re.match(r'(?i)^merge (pull request|branch|remote)', t):
        prompt2, ep2 = sr_prompt(r['repo'], int(r['pr']))
        print(f'\n=== {model} on {r["repo"]}#{r["pr"]} (issue is DESCRIBED, {len(t)} chars) ===', flush=True)
        print('ISSUE TEXT (first 700 chars):', t[:700])
        text2, reason2, secs2, pe2, n2 = chat(model, prompt2, timeout)
        print(f'[{secs2}s, done_reason={reason2}, prompt_eval={pe2}, eval_count={n2}] RAW OUTPUT repr[:600]:')
        print(repr(text2[:600]))
        results.append({'case': f'{r["repo"]}#{r["pr"]}', 'model': model, 'secs': secs2, 'done_reason': reason2, 'text': text2, 'issue': t})
        break
json.dump(results, open(out, 'w'), indent=1)
print('OLLAMA_PROBE_DONE', flush=True)
