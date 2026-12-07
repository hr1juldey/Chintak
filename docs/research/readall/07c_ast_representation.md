# 07c. AST_REPRESENTATION.md (109 ln, 2026-11-26), first-hand

- Status: analysis; adoption is a GATE decision (G1a-AST), not a preference.
- What an AST conversion does (L6-30): tokens split into STRUCTURE tokens (node types, field roles, depth
  markers: closed vocabulary, tiny, extremely low entropy) and VALUE tokens (identifiers, string literals,
  numbers: open vocabulary, high entropy, the class that failed on named entities). "The codec's entropy
  budget becomes explicit: structure is nearly free to compress, values are the real cost."
- Relations move from implied-in-text to explicit-in-structure: parent/child, sibling order, and after symbol
  resolution definition-usage edges: the 3-site context (implemented here, encapsulated elsewhere, consumed
  there) becomes an exact graph query instead of approximate text retrieval. Lost: lexical adjacency,
  comments (Python `ast` drops them), formatting and layout (tree-sitter and libcst keep them).
- "AST depth is a coarse-to-fine ladder": truncating the tree at depth k is a syntactically valid coarsening
  of the program.
- The NCM correspondence (L32-47): NCM's ladder is a TOKEN-COUNT schedule; an AST offers a SEMANTIC grounding:
  level = grammar completeness (module outline -> function skeletons -> statement sequence -> full
  expressions). "Write the skeleton, then fill in" becomes the level schedule itself; the concept refined by
  the layers is a subtree; refinement = expanding or repairing that subtree.
- Division of labour (maps onto the loop -> NCM two-stage design): LOOP PASSES (reason) = structural decisions
  (which subtree, which edit action: insert/delete/update/move, which anchor); NCM REFINEMENT (propose) =
  content generation (the value tokens of the new or edited subtree; per-subtree canvases).
- What the gym gains (L49-62): tree edits with node-path anchors that survive formatting churn (a rename is
  one node edit instead of 50 lines); diff minimality becomes semantic (tree-edit distance, GumTree lineage:
  reformatting a file is zero tree edit); rule compliance unifies (ast-grep rules are tree patterns); exact
  3-site context via the import graph.
- Costs (L64-77): serialization blow-up (2-3x the tokens for the same code); parse fragility on work-in-progress
  states (tree-sitter is error-tolerant: mandatory for the gym); comments and layout lost with a plain AST;
  mixed modality (issues stay natural language); domain shift for a frozen codebook.
- Gates (L79-91): G1a-AST round trip and codebook utilisation on AST-serialised real code (pass at >= 90%
  token-exact); blow-up measurement per subtree; tree-edit reward sanity (zero on formatting-only commits).
- Prior art: GumTree (2014), tree-sitter, libcst (Meta), GraphCodeBERT, CodeT5. Unverified novelty:
  AST-native discrete-diffusion editing (masked-subtree canvas + remasking) on real repository evolution.
