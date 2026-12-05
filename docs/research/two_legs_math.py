"""Arithmetic for the two legs (2026-12-05 19:55). Pure sums from measured priors; no data files.
Priors measured today: names are 60.9 of 100 tokens; 9 of 10 wrong tokens are names; the teacher's
edit is 49 tokens at the median and 171 at the ninetieth percentile; speed 11,000 tokens a second."""
import math
from datetime import datetime, timedelta

S, SHARE = 0.609, 0.9
now = datetime(2026, 12, 5, 19, 53)


def p_right(T, a, rho=0.0, f=0.0):
    names = S * T
    k = SHARE * T * (1 - a)                 # wrong names
    return math.exp(-k * (1 - rho)) * (1 - f) ** max(0.0, names - k)


def need(T, target, rho, f):
    lo, hi = 0.5, 0.99999
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_right(T, mid, rho, f) < target else (lo, mid)
    return hi


REPAIR = (("no repair", 0.0, 0.0), ("weak loop: fixes 9 of 10, breaks 1 in 1,000", 0.90, 0.001),
          ("strong loop: fixes 19 of 20, breaks 1 in 3,300", 0.95, 0.0003),
          ("near-perfect loop: fixes 99 of 100, breaks 1 in 10,000", 0.99, 0.0001))

print("A. CHANCE THAT A UNIT COMES OUT WHOLE, at dictionary accuracy a, by repair quality")
for T in (49, 171, 1024):
    print(f"   unit of {T} tokens")
    for label, rho, f in REPAIR:
        row = f"      {label:55s}"
        for a in (0.90, 0.93, 0.95, 0.96, 0.98, 0.99):
            row += f" {100 * p_right(T, a, rho, f):5.1f}"
        print(row)
    print("      (columns: dictionary at 90, 93, 95, 96, 98, 99 tokens right)")

print("B. LOWEST DICTIONARY ACCURACY THAT STILL DELIVERS THE RULER, on the median edit of 49 tokens")
for target in (0.80, 0.90, 0.95):
    row = f"   {int(target * 100)} of 100 edits right: "
    for label, rho, f in REPAIR:
        row += f" | {label.split(':')[0]} {100 * need(49, target, rho, f):.2f}"
    print(row)
print("   same, on a whole page of 1,024 tokens:")
for target in (0.80, 0.90):
    row = f"   {int(target * 100)} of 100 pages right: "
    for label, rho, f in REPAIR:
        row += f" | {label.split(':')[0]} {100 * need(1024, target, rho, f):.2f}"
    print(row)

print("C. SEVERAL CANDIDATES AND A TRUE JUDGE (the tests): chance one of K is right, edit right 8 in 10 alone")
for K in (1, 2, 4, 8):
    print(f"   K={K}: {100 * (1 - 0.2 ** K):.1f}%")

print("D. WAITING ALONE: when the generous curve crosses a level, and tokens seen by then (11,000 tok/s)")
cross = (("Rust", 90, "2026-12-06 00:40"), ("Python", 90, "2026-12-07 01:32"), ("C", 90, "2026-12-07 20:39"),
         ("Rust", 92, "2026-12-06 20:58"), ("Python", 92, "2026-12-08 05:46"), ("C", 92, "2026-12-09 06:51"),
         ("Rust", 95, "2026-12-09 14:41"), ("Python", 95, "2026-12-11 08:59"), ("C", 95, "2026-12-12 20:37"))
tok0 = 762e6
for name, lvl, s in cross:
    t = datetime.strptime(s, "%Y-%m-%d %H:%M")
    h = (t - now).total_seconds() / 3600
    print(f"   {name:6s} over {lvl}: {t:%a %H:%M}  = {h:5.1f} h from now, {tok0 / 1e9 + 11000 * 3600 * h / 1e9:4.2f}B tokens")

print("E. EACH E-FOLD OF TIME (x2.72) COSTS 2.72 TIMES LONGER THAN THE ONE BEFORE")
t = tok0
for n in range(1, 6):
    h = t * 1.718 / (11000 * 3600)
    t = t * 2.718
    print(f"   to {t / 1e9:5.1f}B tokens: {h:6.1f} h more  ({(now + timedelta(hours=h)):%a %d %H:%M})")
print(f"   the paper's 61.7B: {(61.7e9 - tok0) / (11000 * 3600) / 24:4.0f} days")
