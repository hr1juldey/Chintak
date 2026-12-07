"""One-off splice, second pass: the page becomes a deck of eleven scenes, one question each.
No number changes; sentences only move between the visible line and 'More detail'."""
import re, pathlib

PAGE = pathlib.Path('/home/riju279/Documents/code/Chintak/docs/design/NEXT_ARCHITECTURE.html')
RD = pathlib.Path('/home/riju279/.hermes/cache/scratch/ncm_study/redesign')
s = PAGE.read_text()
orig = len(s)
css = (RD / 'deck_css.txt').read_text() + '  .scene-foot .where { color: var(--dim); font-variant-numeric: tabular-nums; font-size: 1rem; }\n  .one { font-size: 1.1rem; line-height: 1.5; margin: 0 0 6px; max-width: 46ch; text-wrap: pretty; }\n'
js = (RD / 'deck_js.txt').read_text()
rep = []

TITLES = [('start', 'The promise'), ('model', 'What is the model?'), ('shapes', 'Where does every weight come from?'),
          ('inference', 'How is one edit written?'), ('training', 'How is one page trained?'),
          ('stages', 'In what order, and what must each stage pass?'), ('cost', 'What does an edit cost?'),
          ('why', 'Why these choices?'), ('why2', 'Why these choices, part 2?'), ('unknown', 'What is not known yet?'),
          ('decisions', 'What must you decide?'), ('end', 'What is real today')]
def title(i): return f'{i}. {TITLES[i][1]}'

# 1. the style
assert s.count('<style>') == 2
s = s.replace('</style>', css + '</style>', 1)
rep.append('deck style added')

# 2. the rail lists the questions
m = re.search(r'<nav aria-label="Sections">.*?</nav>', s, re.S)
assert m
nav = '<nav aria-label="Scenes">\n' + ''.join(f'<a href="#{sid}"><span>{i}</span>{t}</a>\n' for i, (sid, t) in enumerate(TITLES)) + '</nav>'
s = s[:m.start()] + nav + s[m.end():]
rep.append('rail: 11 questions')

# 3. the stage and the track
assert s.count('<main>') == 1 and s.count('</main>') == 1
s = s.replace('<main>', '<main>\n<div class="timeline"></div>\n<div class="track">', 1)
s = s.replace('</main>', '</div>\n</main>', 1)

# 4. the promise: the hero becomes scene 0, with the plan of questions
a = s.index('<h1>'); b = s.index('<section id="model">')
hero = s[a:b]
PROMISE = 'Twelve scenes, one model, every shape and every weight named. '
assert hero.count('<p class="sub">') == 1
hero = hero.replace('<p class="sub">', '<p class="sub"><b>' + PROMISE + '</b> ', 1)
mh = re.search(r'<p class="howto">.*?</p>', hero, re.S)
assert mh
hero = hero.replace(mh.group(0), '<p class="howto">On a wide screen this is a deck: one scene is one screen. The right arrow, the wheel or <b>Next</b> moves on, the left arrow goes back, and the rail jumps. On a narrow screen it is one page.</p>')
PLAN = ('<p class="lead"><b>The plan.</b> Each scene asks one question, and its picture answers before the words do.</p>\n<ol class="plan">\n'
        + ''.join(f'<li><a href="#{sid}"><b>{i}</b>{t}</a></li>\n' for i, (sid, t) in enumerate(TITLES) if 1 <= i <= len(TITLES) - 2) + '</ol>\n')
s = s[:a] + '<section class="scene" id="start" data-title="' + title(0) + '">\n' + hero + PLAN + '</section>\n' + s[b:]
rep.append('scene 0: the promise and the plan')

# 5. the stages leave the training scene and become scene 5
a = s.index('<h3>The stages, one gate each</h3>'); b = s.index('</section>', a)
block = s[a:b]; s = s[:a] + s[b:]
assert block.count('<h3>') == 1
block = block.replace('<h3>The stages, one gate each</h3>\n', '', 1)
mp = re.match(r'<p>(.*?)</p>\n', block, re.S)
assert mp
lead_p, det_p = fold = (mp.group(1), None)
mf = re.match(r'(\s*.*?\.\s)(?=\S)', mp.group(1), re.S)
first, rest = (mf.group(1), mp.group(1)[mf.end():].strip()) if mf else (mp.group(1), '')
block = ('<p class="lead"><b>The stages, one gate each.</b> ' + first.strip() + '</p>\n'
         + (f'<details class="more"><summary>More detail</summary><p>{rest}</p></details>\n' if rest else '') + block[mp.end():] + '</section>')
stages = ('</section>\n<section class="scene wide" id="stages" data-title="' + title(5) + '">\n<h2>' + title(5) + '</h2>\n' + block)
k = s.index('<section id="training">'); e = s.index('</section>', k)
s = s[:e] + stages + s[e + len('</section>'):]
rep.append('scene 5: the stages')

# 6. every section: a question for its heading, one visible sentence, the rest on request
SKIP = ('caption', 'legend', 'status', 'tools', 'tags', 'sub', 'howto', 'callout')
def split_first(inner):
    mf = re.match(r'(\s*.*?\.\s)(?=\S)', inner, re.S)
    return (mf.group(1).strip(), inner[mf.end():].strip()) if mf else (inner.strip(), '')
def details_of(html, wide=False):
    if not html:
        return ''
    cls = 'more wide' if wide else 'more'
    return f'<details class="{cls}"><summary>More detail</summary><p>{html}</p></details>'

def section(sid, idx, wide, lead_override=None, statement=True, lead_from=None):
    global s
    m = re.search(rf'<section id="{sid}">.*?\n</section>', s, re.S)
    assert m, sid
    lines = m.group(0).split('\n')
    assert lines[1].startswith('<h2>'), sid
    old = re.match(r'<h2>(.*)</h2>', lines[1]).group(1)
    lines[1] = '<h2>' + title(idx) + '</h2>'
    kind = 'scene wide' if wide else 'scene'
    lines[0] = f'<section class="{kind}" id="{sid}" data-title="{title(idx)}">'
    out, i, first_done, in_h3 = lines[:2], 2, False, None
    STOP = ('<h3>', '<div', '<details', '</section>', '<p class="caption', '<p class="callout', '<table')
    while i < len(lines):
        ln = lines[i]
        if in_h3 is not None:
            if ln.startswith(STOP):
                out.append('</details>'); in_h3 = None
            else:
                out.append(ln); i += 1; continue
        if ln.startswith('<h3>'):
            t = re.match(r'<h3>(.*)</h3>', ln).group(1)
            out.append(f'<details class="more wide"><summary>{t}</summary>'); in_h3 = t; i += 1; continue
        mp = re.match(r'<p( class="([^"]*)")?>(.*)</p>$', ln)
        if mp and (mp.group(2) or '') not in SKIP:
            cls = mp.group(2) or ''
            inner = mp.group(3)
            first, rest = split_first(inner)
            if not first_done:
                first_done = True
                if lead_override is not None:
                    out.append(lead_override)
                    if inner.strip():
                        out.append(details_of(inner))
                else:
                    st = f'<b>{old}.</b> ' if (statement and old != TITLES[idx][1]) else ''
                    out.append(f'<p class="lead">{st}{first}</p>')
                    out.append(details_of(rest))
            elif cls == '':
                out.append(f'<p class="one">{first}</p>')
                out.append(details_of(rest))
            else:
                out.append(ln)
            i += 1; continue
        if ln.startswith('</section>'):
            if in_h3 is not None:
                out.append('</details>'); in_h3 = None
            out.append('</section>'); i += 1; continue
        out.append(ln); i += 1
    if not first_done and statement:
        out.insert(2, f'<p class="lead"><b>{old}.</b></p>')
    s = s[:m.start()] + '\n'.join(out) + s[m.end():]
    return old

# scene 1: the answer line is the rule itself, quoted from the page
m = re.search(r'<p>The rule comes from this morning\.(.*?)</p>', s, re.S)
rule = re.search(r'(The dimensions have to agree.*?resize\.)', m.group(1), re.S).group(1)
section('model', 1, False, lead_override=f'<p class="lead"><b>One width, two small bridges, and the body writes.</b> {rule}</p>')
m = re.search(r'<section id="inference">.*?<p>(.*?)</p>', s, re.S)
loops = re.search(r'(The picture loops[^.]*?\.)', m.group(1), re.S).group(1)
section('inference', 3, False, lead_override=f'<p class="lead"><b>Inference: tokens in, one edit out.</b> {loops}</p>')
for sid, idx, wide, st in (('shapes', 2, True, True), ('training', 4, False, True), ('cost', 6, False, True), ('why', 7, True, False), ('unknown', 9, True, True), ('decisions', 10, True, False)):
    section(sid, idx, wide, statement=st)
rep.append('sections 1 to 10: a question, one visible sentence, the rest under More detail')

# 6b. fourteen reasons do not fit one screen: seven and seven
a = s.index('<section class="scene wide" id="why"'); e = s.index('</section>', a)
w = s[a:e]; o = w.index('<ol class="why">') + len('<ol class="why">\n'); c = w.index('</ol>')
lis = w[o:c].splitlines()
assert len(lis) == 14 and all(x.startswith('<li>') for x in lis), len(lis)
head_w = w[:o]; tail_w = w[c + len('</ol>'):]
second = ('</section>\n<section class="scene wide" id="why2" data-title="' + title(8) + '">\n<h2>' + title(8) + '</h2>\n'
          '<ol class="why" style="counter-reset: why 7">\n' + '\n'.join(lis[7:]) + '\n</ol>' + tail_w)
s = s[:a] + head_w + '\n'.join(lis[:7]) + '\n</ol>' + tail_w + second + s[e:]
rep.append('scenes 7 and 8: the fourteen reasons, seven a screen')

# 7. the last scene: what is real today, then the sources
mf = re.search(r'<footer>(.*?)</footer>', s, re.S)
assert mf
foot = mf.group(1)
mn = re.search(r'<p>Nothing on this page has been trained\. The codebook is the only part that exists\.</p>\n?', foot)
assert mn
foot = foot.replace(mn.group(0), '')
s = s[:mf.start()] + s[mf.end():]
assert s.count('<footer>') == 0
end = ('</section>\n<section class="scene wide" id="end" data-title="' + title(11) + '">\n<h2>' + title(11) + '</h2>\n'
       '<p class="lead">Nothing on this page has been trained. The codebook is the only part that exists.</p>\n<footer>' + foot + '</footer>\n</section>')
k = s.index('id="decisions"'); e = s.index('</section>', k)
s = s[:e] + end + s[e + len('</section>'):]
rep.append('scene 10: what is real today, and the sources')

# 8. the two places where the first pass must follow the new order
old = "{ find: '#training', v: 'stages'"
assert s.count(old) == 1
s = s.replace(old, "{ find: '#stages', v: 'stages'")
old = "    var spy = new IntersectionObserver(function (list) {\n      list.forEach"
assert s.count(old) == 1
s = s.replace(old, "    var spy = new IntersectionObserver(function (list) {\n      if (document.documentElement.classList.contains('deck')) { return; }\n      list.forEach")

# 9. the deck itself
ANCHOR = '<noscript><style>'
assert s.count(ANCHOR) == 1
s = s.replace(ANCHOR, '<script>\n' + js + '</script>\n' + ANCHOR)

assert s.count('<section') == s.count('</section>') == 12, (s.count('<section'), s.count('</section>'))
assert s.count('<details') == s.count('</details>'), (s.count('<details'), s.count('</details>'))
assert s.count('<h2>') == 11 and s.count('<h1>') == 1
PAGE.write_text(s)
rep.append(f'bytes {orig} -> {len(s)}; lines {s.count(chr(10))}; scenes 12')
print('\n'.join(rep))
