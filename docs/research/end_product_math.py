"""Arithmetic for the end-product study (2026-12-05). Pure sums from stated priors; no data files.
Priors: RTX 3060 reaches about 8 to 10 TFLOP/s in our own trainer (205M model, 11k tok/s, fwd+bwd);
Qwen2.5-Coder-1.5B has 28 layers of 46.8M (non-embedding 1.31B), width 1,536; a page is 1,024 tokens
with 5,109 codes; the readout is 10 layers of width 384 plus a 151,936 output layer."""
import math

L, D, PER_LAYER = 28, 1536, 46.8e6
NB = L * PER_LAYER


def prefill(C, tps):
    per_tok = 2 * NB + L * 4 * C * D          # dense + attention (qk and av)
    return per_tok * C / 1e12, per_tok * C / tps


print("A. BODY PREFILL, frozen 1.5B (seconds at 8 and 10 TFLOP/s achieved on a 3060)")
for C in (2048, 4096, 8192, 16384):
    tf, s8 = prefill(C, 8e12)
    print(f"   context {C:5d}: {tf:6.1f} TFLOP -> {s8:4.2f} s at 8, {tf / 10:4.2f} s at 10")

print("B. WRITER, 32 level passes, block-diagonal, only that level's new positions")
for W in (88.6e6, 150e6, 300e6):
    tf = 2 * W * 5109 / 1e12
    print(f"   writer {W / 1e6:5.1f}M: {tf:5.2f} TFLOP total -> {tf / 8 * 1000:5.0f} ms at 8 TFLOP/s, plus about 1.2 ms a pass of launch overhead (paper's table) = {32 * 1.2:4.0f} ms")

ro = (10 * 12 * 384 ** 2 + 2 * 384 * 151936) * 1024 / 1e12
print(f"C. READOUT, one pass over the page: {ro:.3f} TFLOP -> {ro / 8 * 1000:.0f} ms")

suspects = 150
rescore_all = prefill(1024, 8e12)[0]
rescore_suspects = suspects * L * 4 * 4096 * D / 1e12 + suspects * 2 * NB / 1e12
print(f"D. REPAIR ROUND: body rescore of the whole page {rescore_all:.2f} TFLOP -> {rescore_all / 8:.2f} s; "
      f"of {suspects} suspect positions only {rescore_suspects:.3f} TFLOP -> {rescore_suspects / 8 * 1000:.0f} ms")

print("E. ONE BLOCK END TO END on a 3060 (prefill + writer 150M + readout + 2 repair rounds on suspects)")
for C in (2048, 4096, 8192):
    t = prefill(C, 8e12)[1] + (2 * 150e6 * 5109 / 1e12) / 8 + 0.038 + 2 * rescore_suspects / 8 + 0.10
    print(f"   context {C:5d}: about {t:4.2f} s")
print("F. TOKEN BY TOKEN with the same body on the same card: published 31 tok/s at 6k context (llama.cpp, 4-bit)")
print(f"   1,024 tokens -> {1024 / 31:4.0f} s; with 3 blocks -> {3 * 1024 / 31:4.0f} s")

print("G. DIFFUSION CODERS AT LLM SCALE, moved to a 3060 by the dense bf16 ratio H100 / 3060 = 39")
for name, tps_h100 in (("Dream-Base-7B with D2F, 91 tok/s", 91), ("Mercury Coder Mini, 1,109 tok/s (vendor, H100)", 1109), ("BD3-LM block diffusion, 142 tok/s", 142)):
    t3060 = tps_h100 / 39
    print(f"   {name:48s}: about {t3060:5.1f} tok/s on a 3060 -> {1024 / t3060:5.0f} s a block")

print("H. WRITER TRAINING, one example, teacher forced over all levels in one pass (fwd+bwd), body frozen")
for W, C in ((88.6e6, 4096), (150e6, 4096), (150e6, 2048), (300e6, 4096)):
    tf = prefill(C, 8e12)[0] + 3 * 2 * W * 5109 / 1e12
    per = tf / 8
    print(f"   writer {W / 1e6:5.1f}M, context {C}: {tf:5.1f} TFLOP -> {per:4.2f} s an example -> 50,000 examples {per * 50000 / 3600:4.1f} h on a 3060")

print("I. END STATE OF A PAGE: n names per page 624 (measured share, 60.9 of 100 tokens), k of them wrong after readout,")
print("   fix rate rho after all rounds, false-fix rate f on each right name")
n = 624
print("J. WHAT MUST BE WRITTEN. Names are 60.9 of 100 tokens (measured). Ceiling: 2.5 wrong names per")
print("   1,024 tokens, the v1 codebook's level. Today's readout alone: 24.8 of 100 names wrong.")
for label, tok in (("edit, median 49 tokens", 49), ("edit, p90 171 tokens", 171), ("whole page 1,024", 1024)):
    nm = 0.609 * tok
    a, b = nm * 2.5 / 1024 * (1024 / 623.6), nm * 0.248
    a = 2.5 * tok / 1024          # same wrong-name rate per token as the page ceiling
    print(f"   {label:24s}: names {nm:6.1f}; at the ceiling {a:5.2f} wrong -> {100 * math.exp(-a):6.1f}% right unaided;"
          f" today {b:6.1f} wrong -> {100 * math.exp(-b):6.2f}%")
for k in (150, 20, 5, 2.5):
    for rho, f in ((0.9, 0.001), (0.95, 0.0005), (0.99, 0.0002), (0.995, 0.0001)):
        p = math.exp(-k * (1 - rho)) * (1 - f) ** (n - k)
        print(f"   wrong {k:5.1f}, fix {rho:.3f}, false-fix {f:.4f}: page right {100 * p:5.1f}%")
