# Redesign status: NEXT_ARCHITECTURE.html — two passes, both done (Mon 7 Dec 2026)

Owner (verbatim): "ask harmony or impeccable workflows to improve the design / the content is okk but I
am dislexic so I need better visual learning". No skill named harmony exists on this machine; used
impeccable: context (run), mode-read, distill, typeset, craft-floor. Content must not change.

## Plan (script: ~/.hermes/cache/scratch/ncm_study/redesign.py; snippets in redesign/ beside it)
1. CSS rewritten: body 20px/1.65, tracking .01em, measure 66ch, sans for nav/pills/buttons/labels,
   mono only in shape chips; SVG text 13px; text-wrap pretty. Cream theme toggle (html.cream).
2. SVG labels sentence case (acronyms kept: KV, EOS, CE, LoRA...).
3. Tables leave the main path: visual versions built by JS from the tables themselves
   (stage ladder, cost bars, stacked blocks for shapes and unknowns); tables kept in
   <details class="more" open> and closed by JS.
4. Why-list: headline + first sentence, rest under More detail.
5. Decisions D1-D6 restyled large. Legend icons authored SVG. Nav scrollspy.
6. Verify in browser (1280 + 780), impeccable detect, open in Firefox (env from pid environ), commit.

## Status — DONE 10:41 IST @f6326c9 (pushed; opened in Firefox, visit 10:40:56)
Dark is the default theme; cream is one button away (persisted in localStorage na-theme).
Content unchanged: numbers are drawn from the tables by script; tables kept under "The same ... as a table".

## Pass 2 — DONE 11:20 IST @73bb88d (the scroll law)
Owner: the scroll depth and length is too much; at most 1.5 times the screen height at a time; then go
horizontally, or to other pages, or something more innovative; learn what to say and show from the video.
The video (36 frames of 958 keyframes): one idea a screen, one centred diagram, 5 to 25 words visible,
one highlighted element at a time, number and name top-left, source card top-right.
The page now, on a wide screen (1180 x 620 or more): a deck of 12 scenes moved sideways (right arrow,
wheel, rail, timeline, Next). Every scene: number and question top-left; one sentence under it; the rest
behind "More detail"; picture left, words right; where its numbers come from top-right; Back, n of 12,
Next at the bottom. Heights on 2560 x 970, in screens: 1.00, 1.00, 1.26, 1.12, 1.00, 1.00, 1.02, 1.00,
1.00, 1.25, 1.00, 1.00 (law: 1.5). The fourteen reasons are two scenes of seven; the stages are their own
scene. Narrow screen: the page, one column. No script: all five tables open.
Built by redesign/redesign2.py from the committed page (no number retyped); re-run = git checkout the
page, then the script. Verified: keys, wheel both ways, rail, timeline, Next; no horizontal overflow;
scripting off; three scripts pass node --check.
