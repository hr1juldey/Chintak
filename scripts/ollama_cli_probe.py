"""Ollama baseline through Ollama's own CLI (default settings, text in, text out).
Usage: ollama_cli_probe.py <model> <out.json> [timeout_s]"""
import json
import re
import subprocess
import sys
import time

sys.path.insert(0, '/home/riju279/Documents/code/Chintak')
from scripts.bench_one import find_episode  # noqa: E402
from scripts.dory_functional_gens import PROMPT_SR  # noqa: E402
from scripts.bench_base import hunk_split, _base_file_text  # noqa: E402
from src.miner import TEST_RE  # noqa: E402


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


model, out = sys.argv[1], sys.argv[2]
timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
results = []
cases = [('pytest', 11308, 'issue = merge title, exactly as Dory got it')]
lb = json.load(open('/home/riju279/Documents/code/Chintak/results/load_bearing.json'))
for r in lb['results']:
    if r['whole']:
        e = find_episode(r['repo'], int(r['pr']))
        if len(e.task_text.strip()) > 300 and not re.match(r'(?i)^merge (pull request|branch|remote)', e.task_text.strip()):
            cases.append((r['repo'], int(r['pr']), 'issue is DESCRIBED'))
            break
for repo, pr, note in cases:
    prompt, ep = sr_prompt(repo, pr)
    print(f'=== {model} on {repo}#{pr} ({note}) ===', flush=True)
    t0 = time.time()
    p = subprocess.run(['ollama', 'run', model, '--keepalive', '30m', '--nowordwrap', '--verbose', prompt],
                       capture_output=True, text=True, timeout=timeout)
    text = p.stdout
    timing = '\n'.join(l for l in p.stderr.splitlines() if 'duration' in l or 'rate' in l or 'count' in l)
    secs = round(time.time() - t0, 1)
    print(f'[{secs}s, rc={p.returncode}] RAW OUTPUT (stdout, nothing stripped):', flush=True)
    print(text[:900], flush=True)
    print('TIMING:', timing.replace('\n', ' | ')[:400], flush=True)
    results.append({'case': f'{repo}#{pr}', 'note': note, 'model': model, 'secs': secs, 'rc': p.returncode,
                    'stdout': text, 'stderr_tail': p.stderr[-600:]})
json.dump(results, open(out, 'w'), indent=1)
print('OLLAMA_CLI_PROBE_DONE', flush=True)
