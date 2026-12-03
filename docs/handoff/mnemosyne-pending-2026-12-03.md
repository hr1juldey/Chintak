# Mnemosyne pending sync — 2026-12-03 (written after the power cut, before the Hermes restart)

The tools venv was rebuilt at boot (14:49), severing the plugin's pinned link;
`mnemosyne-hermes==0.7.7` + `mnemosyne-memory==4.0.0` were reinstalled into the
pinned tools-python and `hermes plugins doctor mnemosyne` passes (42 tools).
Re-registration needs a Hermes restart; THIS session could not call the tools.
Task progress for `chintak-functional-judge` is stale at 14:00. Apply the text
below with mnemosyne_task_progress(action="set") in the first session where the
tools respond, then delete this file.

## state

DEC 3 15:30. POWER CUT ~14:35-14:49 (machine rebooted 14:49:48; tmux verify_full died, relaunched 15:25 resumable). FAIR LM REFERENCE DONE on the 49 load-bearing: Dory F (fill-middle, head's information) 0/49, parse_ok 0.061; Dory SR (sees the buggy region) 0/49, parse_ok 0.061; JUDGE_VALID. pl006 0/3 greedy, 0/3 pass@4 (no sample parses). Honest functional picture: head emits non-code; Dory emits non-spliceable middles 94% of the time even when shown the bug -> the FRAGMENT SPLICE protocol itself is shape-hostile to LMs (boundary lines, fences, indentation); next: read the 94% parse failures' rows, decide whether a search/replace BLOCK protocol (apply by exact-match search text, not splice) is the fair LM reference before ruling on the head's objective. Verifier v10 full run: 942 done / 403 pass at the cut (43%); relaunch under way; arena 625 follows. Ruling 0d written (e3873d6); chronicle 009 through 13:40.

## metadata

{"honest_numbers": "load-bearing 49/72; held-out LB = click#2369, click#1934, pytest#11308; pl006 greedy 0/3 (parse 0), T0.8 pass@4 0/3 (0/12 parse); Dory F 0/49 (parse .061), SR 0/49 (parse .061); Dory whole-file and cond A retired as budget artifacts", "commits": "e3873d6 ruling 0d; ceb5c98 uncalibrated results; 524fd61 chronicle 009; 9a6b839 verifier v10; lb_dory_F/SR results committed 15:25", "infra": "Mnemosyne provider repaired 15:20 (pinned tools-python rebuilt at boot); verify_full tmux relaunched 15:25; dory_mid finished before the cut; GPU idle", "next": "1) read lb_dory_F/SR rows: classify parse failures (fences/prose/boundary lines/indent) 2) if shape-hostile: build SR-BLOCK protocol (search/replace block applied by exact match) and rerun Dory 3) pl007 decision memo to user 4) overnight corpus summary + arena 625"}
