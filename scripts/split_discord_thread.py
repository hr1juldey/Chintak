#!/usr/bin/env python3
"""Split the Discord research article into paste-ready messages.

Rules: each message <=1900 chars (Discord limit 2000), split only at
paragraph boundaries, each ## section starts a new message, figure
references become attach instructions. Output: thread/msg_NN.md +
thread/ATTACH_ORDER.txt.
"""
import os
import re
import sys

ARTICLE = os.path.expanduser(
    "~/Downloads/chintak_discord_pack/CHINTAK_RESEARCH_ARTICLE.md")
OUT = os.path.expanduser("~/Downloads/chintak_discord_pack/thread")
LIMIT = 1900

os.makedirs(OUT, exist_ok=True)
with open(ARTICLE) as f:
    text = f.read()

# strip the trailing figures-note block (repo-only, not for the thread)
text = text.split("\n---\n")[0].rstrip()

# split into sections on markdown ## headers, keeping the header
parts = re.split(r"(?m)^(## .+)$", text)
sections = []
if parts[0].strip():
    sections.append(("", parts[0]))
for i in range(1, len(parts), 2):
    sections.append((parts[i], parts[i + 1]))

messages = []  # (list_of_paragraphs, [figure_files])


def flush(paras, figs):
    if paras:
        messages.append((paras, figs))


cur, cur_figs = [], []
for header, body in sections:
    if header:
        flush(cur, cur_figs)
        cur, cur_figs = [header], []
    for para in body.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        # figure reference -> attach instruction
        m = re.match(r"!\[.*\]\(figures/([^)]+)\)", para)
        if m:
            cur_figs.append(m.group(1))
            para = f"*(attach {m.group(1)} to this message)*"
        candidate = "\n\n".join(cur + [para])
        if len(candidate) > LIMIT and cur:
            flush(cur, cur_figs)
            cur, cur_figs = [para], [m.group(1)] if m else []
        else:
            cur.append(para)
flush(cur, cur_figs)

attach_order = []
for i, (paras, figs) in enumerate(messages, 1):
    name = f"msg_{i:02d}.md"
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write("\n\n".join(paras))
    for fig in figs:
        attach_order.append(f"{name} -> {fig}")

with open(os.path.join(OUT, "ATTACH_ORDER.txt"), "w") as f:
    f.write("\n".join(attach_order) + "\n")

print(f"{len(messages)} messages written to {OUT}")
for i, (paras, figs) in enumerate(messages, 1):
    size = len("\n\n".join(paras))
    flag = "OK " if size <= LIMIT else "OVER"
    print(f"  {flag} msg_{i:02d}.md  {size:5d} chars  first: {paras[0][:60]!r}")
    for fig in figs:
        print(f"       attach: {fig}")
print("ATTACH_ORDER.txt:")
print("\n".join(attach_order))
over = [i for i, (p, _) in enumerate(messages, 1)
        if len("\n\n".join(p)) > LIMIT]
if over:
    sys.exit(f"FAIL: messages over limit: {over}")
print("ALL UNDER LIMIT")
