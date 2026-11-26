# AST representation analysis (2026-11-26) — what happens to tokens, relations, code

Companion to GYM_DESIGN.md. STATUS: analysis; adoption is a GATE decision
(G1a-AST below), not a preference.

## 1. What an AST conversion does — the three answers

**Tokens** stop being the atomic unit and SPLIT INTO TWO CLASSES:
- **structure tokens** — node types, field roles, depth/order markers
  (FunctionDef, Call, arg, depth markers). CLOSED vocabulary, tiny, extremely
  low-entropy.
- **value tokens** — identifiers, string literals, numbers. OPEN vocabulary,
  high-entropy, exactly the class that failed in G0 (named entities).
The codec's entropy budget becomes explicit: structure is nearly free to
compress, values are the real cost.

**Relations** move from implied-in-text to explicit-in-structure:
- gained: parent/child (containment), sibling order, and — after symbol
  resolution — definition↔usage edges. The 3-site context (implemented here /
  encapsulated elsewhere / consumed there) becomes an EXACT graph query
  instead of approximate text retrieval.
- lost: lexical adjacency as signal, comments (Python `ast` drops them),
  formatting/layout, docstring position. tree-sitter and libcst (CST) keep
  layout+comments; plain `ast` does not. Surface style is itself "rules set in
  the codebase" (black, quote style) — a pure-AST pipeline loses that signal.

**The whole code** becomes a typed, hierarchical, multi-language-uniform
object (tree-sitter: Python/JS/Rust → same serialization grammar). The key
structural property: **AST depth is a coarse-to-fine ladder** — truncating the
tree at depth k is a syntactically valid coarsening of the program.

## 2. The NCM correspondence (why this matters for Chintak specifically)

NCM's 9-level ladder [4,6,10,…,48] is a TOKEN-COUNT schedule. An AST offers a
SEMANTIC grounding for the same ladder: level = grammar completeness
(module outline → function skeletons → statement sequence → full expressions).
"Write the skeleton, then fill in" — the human drafting loop — becomes the
LEVEL SCHEDULE itself. The concept being refined by the NCM layers is then a
subtree, and refinement = expanding/repairing that subtree.

Architecture division of labor (maps onto the loop→NCM two-stage design):
- **Loop passes (reason) = structural decisions** — which subtree, which edit
  action (insert/delete/update/move), which anchor.
- **NCM refinement (propose) = content generation** — the actual value tokens
  of the new/edited subtree (fits the 48-token window per subtree: a single
  statement subtree is usually small; a whole function is not → per-subtree
  canvases, even more natural than per-hunk).

## 3. What the gym gains

- **Edit action space upgrades:** line hunks (context/−/+) → tree edits
  {insert-subtree, delete-node, update-value, move-subtree} with node-path
  anchors that SURVIVE formatting churn (line numbers do not). A rename is 1
  node edit instead of 50 lines of churn.
- **Diff minimality reward becomes semantic:** tree-edit distance (GumTree
  lineage) instead of patch size — reformatting a file = ZERO tree edit,
  huge text diff. Fixes a real reward bias.
- **Rule compliance unifies:** ast-grep rules are already tree patterns;
  rules/edit/reward all become structure-native and consistent.
- **Fate mining at node resolution:** did THIS function's subtree survive
  (not just these lines)? Finer than line-level blame.
- **Exact 3-site context** via import graph + symbol resolution.

## 4. What it costs (the honest list)

1. **Serialization blow-up** — explicit structure costs tokens (~2–3× for the
   same code) against the 512-token condition budget and 48-token canvas.
   Mitigation: canvas = one subtree; structure tokens are cheap to compress.
2. **Parse fragility** — WIP/broken intermediate states; `ast.parse` dies,
   tree-sitter is error-tolerant (mandatory for the gym).
3. **Comments/layout** — plain AST loses them; libcst (Python-only) or
   tree-sitter preserve them; lint rewards that check formatting need the
   surface retained.
4. **Mixed modality** — issues/review text stays natural language; the
   condition is NL + AST-serialized context; only the output is pure structure.
5. **Domain shift for the frozen codec** — the XSum-trained VQ codebook has
   never seen structure tokens; G1a must be re-run on AST-serialized code.

## 5. Adoption = gates, not vibes (pre-registered predictions)

- **G1a-AST:** roundtrip + codebook utilization on AST-serialized real code.
  PREDICTION: structure tokens roundtrip ≈ 100% and use few codes (low
  entropy); value tokens reproduce G0's entity-mode failures (~93%).
  PASS ≥ 90% token-exact corpus-level → AST representation viable with the
  frozen codec. FAIL → fresh-codebook branch (G1a-fail(b)) or hybrid
  (structure via tokens, values via text hunks).
- **Blow-up measurement:** tokens(AST-serialized) / tokens(text) per subtree;
  canvas budget check vs 48.
- **Tree-edit reward sanity:** GumTree-style diff base↔merge must be
  non-trivially smaller than text diff on formatting-only commits (=0) and
  proportionate on semantic commits.

## 6. Prior art (honest map; unverified claims flagged)

- GumTree (Falleri et al., 2014): the standard text-diff → tree-diff
  alignment; edit action types (insert/delete/update/move) come from this
  lineage. HIGH confidence.
- tree-sitter: error-tolerant incremental multi-language parsing; GitHub
  syntax stack. HIGH confidence.
- libcst (Meta): concrete syntax tree preserving formatting/comments; Python
  codemod tooling. HIGH confidence.
- GraphCodeBERT (data-flow graph inputs) and CodeT5 (node-type-tagged
  pretraining): AST-augmented code pretraining. HIGH confidence.
- "Learning to Represent Edits" (Gupta et al.): edit vectors from AST diffs —
  MEDIUM confidence, verify before citing in the paper.
- **UNVERIFIED (needs literature check before claiming novelty):**
  AST-native discrete-diffusion editing (masked-subtree canvas + remasking)
  on real repo evolution. If absent, it is a second novelty axis alongside
  the liquid carry.
