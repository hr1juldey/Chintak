"""Writer experiment W1 (Chintak): a head on a frozen body that authors codebook codes level by level.

Design: docs/handoff/WRITER_EXP_DESIGN.md. Operator's document: docs/handoff/WRITER_EXPERIMENT_V2.md.
Modules: release.py (the frozen codebook release), data.py (pages, spans, context arms), targets.py
(teacher codes through the codebook), body.py (the frozen body and its feature cache), writer.py (the
head, the loss, the optimizers), train.py (the trainer), g0_loop.py and g1_ceiling.py (the gates),
dryrun.py (the processor-only dry run).
"""
