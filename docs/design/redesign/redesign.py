"""One-off splice: the visual reading layer onto docs/design/NEXT_ARCHITECTURE.html.
Content is not rewritten: sentences move under 'More detail'; tables stay, beside their pictures."""
import re, pathlib, sys

PAGE = pathlib.Path('/home/riju279/Documents/code/Chintak/docs/design/NEXT_ARCHITECTURE.html')
RD = pathlib.Path('/home/riju279/.hermes/cache/scratch/ncm_study/redesign')
s = PAGE.read_text()
orig_len = len(s)
css = (RD / 'na_css.txt').read_text()
js = (RD / 'na_js.txt').read_text()
report = []

# 1. the style block
a = s.index('<style>'); b = s.index('</style>')
s = s[:a] + '<style>\n' + css + s[b:]
report.append('css replaced')

# 2. the theme is read before the first paint
HEAD = ("<script>(function(){try{if(localStorage.getItem('na-theme')==='cream'){document.documentElement.classList.add('cream');}}"
        "catch(e){}})();</script>\n</head>")
assert s.count('</head>') == 1
s = s.replace('</head>', HEAD, 1)

# 3. the hero: a how-to line, the theme button, the proposal in three numbers
m = re.search(r'(<p class="sub">.*?</p>\n)(<p class="tags">.*?</p>\n)', s, re.S)
assert m, 'hero not found'
HERO = ('<p class="howto">How to read this page. Each section shows a picture first, then one sentence. '
        'The rest waits under <b>More detail</b>. If the dark page tires your eyes, the button below turns it cream.</p>\n')
FACTS = ('<p class="tools"><button class="btn sec" id="theme" type="button" aria-pressed="false">Cream page</button></p>\n'
         '<ul class="facts" aria-label="The proposal in three numbers">\n'
         '<li><b>3.2M</b><span>new weights. The body and the codebook stay frozen.</span></li>\n'
         '<li><b>1,536</b><span>one width, wherever a transformer lives.</span></li>\n'
         '<li><b>0.46 s</b><span>to write a 49-token edit. Computed, not measured.</span></li>\n'
         '</ul>\n')
s = s[:m.start()] + m.group(1) + HERO + m.group(2) + FACTS + s[m.end():]
report.append('hero: how-to, theme button, three numbers')

# 4. the in-picture legend goes: the legend with drawn icons sits under the picture
s, n = re.subn(r'<text[^>]*>orange is new and trained[^<]*</text>\s*', '', s)
report.append(f'in-picture legend removed: {n}')

# 5. sentence case inside every picture (acronyms keep their capitals)
ACR = {'KV', 'EOS', 'CE', 'VQ', 'FFN', 'GRPO', 'NCM', 'AST', 'JSON', 'GPU', 'CPU', 'MB', 'GB', 'IST', 'ID', 'OK', 'CUDA', 'HIP', 'XTX'}
def word(w):
    if len(w) < 2 or not w.isupper():
        return w
    return w if w in ACR else w.lower()
def sentence(seg, cap):
    out = re.sub(r"[A-Za-z][A-Za-z']*", lambda mm: word(mm.group(0)), seg)
    if cap:
        out = re.sub(r'[a-z]', lambda mm: mm.group(0).upper(), out, count=1)
    return out
def label(inner):
    out, cap = [], True
    for mm in re.finditer(r'(<[^>]+>)|([^<]+)', inner):
        if mm.group(1):
            out.append(mm.group(1)); cap = mm.group(1).startswith('<text') or mm.group(1).startswith('<tspan')
        else:
            out.append(sentence(mm.group(2), cap)); cap = False
    return ''.join(out)
svg_count = 0
def fix_svg(mm):
    global svg_count
    svg_count += 1
    return re.sub(r'(<text\b[^>]*>)(.*?)(</text>)', lambda t: t.group(1) + label(t.group(2)) + t.group(3), mm.group(0), flags=re.S)
s = re.sub(r'<svg\b.*?</svg>', fix_svg, s, flags=re.S)
report.append(f'pictures set in sentence case: {svg_count}')

# 6. labels the engine writes in capitals
script_start = s.rindex('<script>'); head_part, script_part = s[:script_start], s[script_start:]
for old, new in [("'LEVEL '", "'Level '"), ("' OF 48'", "' of 48'"), ("'AGAIN · page '", "'Again · page '")]:
    c = script_part.count(old); script_part = script_part.replace(old, new)
    if c: report.append(f'engine label {new}: {c}')
left = sorted(set(re.findall(r"'[^'\n]*\b[A-Z]{3,}[^'\n]*'", script_part)))
report.append('capital strings left in the engine: ' + (str(left) if left else 'none'))
s = head_part + script_part

# 7. every table leaves the main path: its picture first, the table beside it under a summary
TABLES = [
    ('shapes', 'The same parts as a table'),
    ('stages', 'The same stages as a table'),
    ('write', 'The same seconds as a table'),
    ('train', 'The same hours as a table'),
    ('unknown', 'The same questions as a table'),
]
it = list(re.finditer(r'<div class="tbl">\s*<table.*?</table>\s*</div>\n', s, re.S))
assert len(it) == len(TABLES), f'tables found {len(it)}'
out, pos = [], 0
for mm, (v, summary) in zip(it, TABLES):
    out.append(s[pos:mm.start()])
    out.append(f'<div class="visual" data-v="{v}"></div>\n<details class="more wide auto" data-v="{v}" open>\n<summary>{summary}</summary>\n{mm.group(0)}</details>\n')
    pos = mm.end()
out.append(s[pos:]); s = ''.join(out)
report.append(f'tables set beside their pictures: {len(it)}')

# 8. the argument: a headline and one sentence each; the rest on request
m = re.search(r'<ol class="why">(.*?)</ol>', s, re.S)
assert m
def why_item(mm):
    inner = re.match(r'<li>(.*)</li>$', mm.group(0), re.S).group(1)
    mb = re.match(r'.*?</b>', inner, re.S)
    head, rest = inner[:mb.end()], inner[mb.end():]
    ms = re.search(r'<span class="src">.*?</span>\s*$', rest, re.S)
    src = ms.group(0) if ms else ''
    body = rest[:ms.start()] if ms else rest
    mf = re.match(r'(\s*.*?\.\s)(?=\S)', body, re.S)
    if not mf:
        return mm.group(0)
    first, more = mf.group(1), body[mf.end():].strip()
    if not more:
        return '<li>' + head + first + src + '</li>'
    return '<li>' + head + first + '<details class="more"><summary>More detail</summary><p>' + more + '</p>' + src + '</details></li>'
items = re.findall(r'<li>.*?</li>', m.group(1), re.S)
why_new, k = re.subn(r'<li>.*?</li>', why_item, m.group(1), flags=re.S)
s = s[:m.start()] + '<ol class="why">' + why_new + '</ol>' + s[m.end():]
report.append(f'argument items: {len(items)}, folded: ' + str(why_new.count('<details class="more"><summary>More detail</summary>')))

# 9. the decisions, large: the number in the margin, the proposal in orange
m = re.search(r'(<section id="decisions">.*?<ol)(>)(.*?)(</ol>)', s, re.S)
assert m
inner = re.sub(r'<b>D(\d)\.\s*', lambda mm: f'<span class="dn" aria-hidden="true">D{mm.group(1)}</span><b>D{mm.group(1)}. ', m.group(3))
inner = inner.replace('<b>Proposed:</b>', '<b class="pro">Proposed:</b>')
s = s[:m.start()] + m.group(1) + ' class="decisions"' + m.group(2) + inner + m.group(4) + s[m.end():]
report.append('decisions set large: ' + str(inner.count('class="dn"')))

# 10. the layer that draws from the tables
ANCHOR = '<noscript><style>'
assert s.count(ANCHOR) == 1
s = s.replace(ANCHOR, '<script>\n' + js + '</script>\n' + ANCHOR)

assert s.count('<details') == s.count('</details>'), 'details unbalanced'
assert s.count('<svg') == s.count('</svg>'), 'svg unbalanced'
assert s.count('<table') == 5
PAGE.write_text(s)
report.append(f'bytes {orig_len} -> {len(s)}; lines {s.count(chr(10))}')
print('\n'.join(report))
