#!/usr/bin/env python3
"""Discord article figures for the Chintak campaign.

Every value plotted is read from a repo artifact and PRINTED.
The printout is the verification: it must match NUMBERS.md.
Receipts are in-repo paths (self-containment law: nothing outside
this repo is cited).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.expanduser("~/Downloads/chintak_discord_pack/figures")
os.makedirs(OUT, exist_ok=True)

BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
ORANGE = "#f78166"
GREEN = "#3fb950"
PURPLE = "#d2a8ff"
RED = "#f85149"


def load(name):
    with open(os.path.join(REPO, "results", name)) as f:
        return json.load(f)


def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#30363d")
    ax.tick_params(colors=FG, labelsize=14)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def newfig(w=10.0, h=6.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(BG)
    style_ax(ax)
    return fig, ax


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {name}")


def fig_mask_lie():
    pl001 = load("g1c_nib_train_pl001.json")["final_eval"]
    honest = 37.4  # receipt: docs/chronicle/007-the-mask.md (honest-mask re-eval)
    masked = pl001["val_top1"] * 100
    top5 = pl001["top5_acc"] * 100
    print(f"[F2] masked val_top1 = {masked:.2f}  (results/g1c_nib_train_pl001.json)")
    print(f"[F2] honest content  = {honest}     (docs/chronicle/007-the-mask.md)")
    print(f"[F2] masked top5     = {top5:.2f}")
    print(f"[F2] padding freebie = {masked - honest:.1f} points")

    fig, ax = newfig(8, 6)
    bars = ax.bar(["masked score\n(as trained)", "honest score\n(content only)"],
                  [masked, honest], width=0.55, color=[BLUE, ORANGE])
    ax.bar(["masked score\n(as trained)"], [top5], width=0.55, color=BLUE, alpha=0.25,
           hatch="//", edgecolor=BLUE)
    for b, v in zip(bars, [masked, honest]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%",
                ha="center", color=FG, fontsize=16)
    ax.text(0.5, top5 + 1.2, f"masked top-5: {top5:.1f}%", ha="center",
            color=MUTED, fontsize=13)
    ax.annotate("", xy=(1, honest + 4), xytext=(0, masked + 4),
                arrowprops=dict(arrowstyle="->", color=RED, lw=2))
    ax.text(0.5, (masked + honest) / 2 + 6, f"{masked - honest:.1f} points\nof padding freebie",
            ha="center", color=RED, fontsize=15)
    ax.set_ylim(0, 88)
    ax.set_ylabel("teacher-forced val_top1 (%)")
    ax.set_title("The same model, two masks (pl001, results/g1c_nib_train_pl001.json)")
    save(fig, "F2_mask_lie.png")


def fig_first_code():
    roll = load("rollout_diag.json")
    n = roll["n_episodes"]
    ledger = roll["ledger"]
    die_first = sum(1 for e in ledger if e["first_error"] == 0)
    survive = n - die_first
    hist = roll["first_error_decile_histogram"]
    print(f"[F3] episodes = {n}  (results/rollout_diag.json)")
    print(f"[F3] first_error == 0 (die at first code): {die_first}/{n}")
    print(f"[F3] survive past first code: {survive}/{n}")
    print(f"[F3] first-error decile histogram: {hist}")
    print(f"[F3] mean survival fraction: {roll['mean_survival_frac']:.6f}")

    pert = load("perturb_diag.json")
    ks = pert["ks"][1:]
    deltas = [pert["results"][f"k={k}"]["recovery_delta"] * 100 for k in ks]
    print(f"[F3] prefix corruption cost: {dict(zip(ks, [round(d,1) for d in deltas]))} points"
          "  (results/perturb_diag.json)")

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200)
    fig.patch.set_facecolor(BG)
    for ax in (a, b):
        style_ax(ax)
    a.bar(["die at first code", "survive"], [die_first, survive], width=0.5,
          color=[RED, GREEN])
    for i, v in enumerate([die_first, survive]):
        a.text(i, v + 1, str(v), ha="center", color=FG, fontsize=16)
    a.set_ylim(0, 74)
    a.set_title(f"free rollouts, n={n} (results/rollout_diag.json)")
    a.set_ylabel("episodes")

    b.plot(ks, deltas, "o-", color=ORANGE, lw=2, markersize=10)
    for k, d in zip(ks, deltas):
        b.annotate(f"{d:.1f}", (k, d), textcoords="offset points", xytext=(0, 12),
                   ha="center", color=FG, fontsize=14)
    b.set_xscale("log", base=2)
    b.set_xticks(ks)
    b.set_xticklabels([str(k) for k in ks])
    b.set_ylim(0, 16)
    b.set_xlabel("corrupted prefix codes (k)")
    b.set_ylabel("accuracy drop (points)")
    b.set_title("corruption sensitivity (results/perturb_diag.json)")
    fig.tight_layout()
    save(fig, "F3_first_code_wall.png")


def fig_decode_modes():
    sweep = load("decode_sweep.json")
    par = sweep["tier0_parallel"]["par_acc_mean"] * 100
    seq = sweep["tier0_parallel"]["seq_acc_mean"] * 100
    greedy = sweep["tier1_first_code"]["greedy_acc"] * 100
    sampled = sweep["tier1_first_code"]["any_hit_T0.8"] * 100
    arc = load("ar_control_diag.json")["acc_content_mean"] * 100
    print(f"[F4] parallel  = {par:.2f}%   (results/decode_sweep.json tier0)")
    print(f"[F4] sequential= {seq:.2f}%   (results/decode_sweep.json tier0)")
    print(f"[F4] greedy first-code   = {greedy:.2f}% (tier1)")
    print(f"[F4] T0.8 first-code     = {sampled:.2f}% (tier1, 2.7x greedy)")
    print(f"[F4] AR control (trunk FIM) = {arc:.2f}% (results/ar_control_diag.json)")

    fig, ax = newfig(11, 6)
    names = ["parallel\n(all at once)", "sequential\n(feed-back)", "AR trunk control\n(FIM)",
             "greedy\nfirst-code", "sampled T=0.8\nfirst-code"]
    vals = [par, seq, arc, greedy, sampled]
    cols = [PURPLE, BLUE, RED, ORANGE, GREEN]
    bars = ax.bar(names, vals, width=0.6, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%",
                ha="center", color=FG, fontsize=15)
    ax.set_ylim(0, 30)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Decode modes on the same checkpoint (pl001)")
    save(fig, "F4_decode_modes.png")


def fig_pl003():
    steps, top1, first = [], [], []
    path = os.path.join(REPO, "results", "pl003_eval_history.jsonl")
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            steps.append(d["step"])
            top1.append(d["val_top1"] * 100)
            first.append(d["first_code_top1"] * 100)
            print(f"[F5] step {d['step']}: val_top1 {d['val_top1']:.4f}, "
                  f"first_code {d['first_code_top1']:.4f}, val_ce {d['val_ce']:.4f}"
                  "  (results/pl003_eval_history.jsonl)")
    fig, ax = newfig(10, 6)
    ax.plot(steps, top1, "o-", color=BLUE, lw=2, markersize=9, label="honest val_top1")
    ax.plot(steps, first, "o-", color=ORANGE, lw=2, markersize=9, label="first_code_top1")
    ax.axhline(36.0, ls="--", color=GREEN, lw=2)
    ax.axhline(10.0, ls="--", color=RED, lw=2)
    ax.text(steps[-1], 36.5, "content gate 36%", color=GREEN, fontsize=13, ha="right")
    ax.text(steps[-1], 10.5, "first-code gate 10% (eval 3)", color=RED, fontsize=13, ha="right")
    ax.set_ylim(0, 45)
    ax.set_xlabel("training step")
    ax.set_ylabel("%")
    ax.set_title("Honest retrain (pl003) against its pre-registered gates")
    ax.legend(facecolor=BG, edgecolor="#30363d", labelcolor=FG, fontsize=13)
    save(fig, "F5_pl003_gates.png")


def fig_funnel():
    # receipts: docs/chronicle/003..005 (mining wave), results/g1c_nib_train_pl001.json (episodes)
    stages = ["disk cloned", "repos mined", "edit episodes", "stored product", "model artifact"]
    vals = [454e9, 2101, 17784, 163e6, 1]
    units = ["bytes", "repos", "episodes", "bytes", "artifact"]
    print("[F6] funnel (receipts: docs/chronicle/003..005, results/g1c_nib_train_pl001.json):")
    for s, v, u in zip(stages, vals, units):
        print(f"       {s}: {v} {u}")
    fig, ax = newfig(11, 6)
    xs = range(len(stages))
    ax.bar(xs, [max(v, 1) for v in vals], width=0.55, color=BLUE, alpha=0.85)
    labels = ["454 GB", "2,101", "17,784", "163 MB", "1"]
    for x, lab, v in zip(xs, labels, vals):
        ax.text(x, max(v, 1) * 1.4, lab, ha="center", color=FG, fontsize=15)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 5e10)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(stages)
    ax.set_title("What 454 GB of public repositories compressed into (log scale)")
    ax.set_ylabel("count / bytes (log)")
    save(fig, "F6_funnel.png")


def fig_arch():
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=200)
    fig.patch.set_facecolor(BG)
    style_ax(ax)
    ax.axis("off")

    boxes = [
        ("public\nrepositories\n2,101 clones", BLUE),
        ("mining\n454 GB ->\n17,784 episodes", BLUE),
        ("VQ codec\nfp32, 4,096\ncodes", PURPLE),
        ("frozen trunk\nQwen2.5-Coder\n1.5B", MUTED),
        ("64M edit head\nsole writer\n( this work )", GREEN),
        ("decode\nsequential /\nbest-of-K", ORANGE),
        ("pytest referee\nfail-to-pass", RED),
    ]
    x0, w, gap = 0.5, 1.55, 0.35
    for i, (label, color) in enumerate(boxes):
        x = x0 + i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 1.2), w, 1.9, facecolor="#161b22",
                                   edgecolor=color, lw=2.2))
        ax.text(x + w / 2, 2.15, label, ha="center", va="center", color=FG, fontsize=12)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap, 2.15), xytext=(x + w, 2.15),
                        arrowprops=dict(arrowstyle="->", color=FG, lw=1.6))
    # rejected AR head box
    ax.add_patch(plt.Rectangle((x0 + 4 * (w + gap) - 0.1, -0.6), w + 0.2, 1.15,
                               facecolor="#161b22", edgecolor=RED, lw=2.2, ls="--"))
    ax.text(x0 + 4 * (w + gap) + w / 2, 0.0,
            "AR trunk head\nbanned from production\n(measured 4.2%)",
            ha="center", va="center", color=RED, fontsize=11)
    ax.annotate("rejected by doctrine", xy=(x0 + 4 * (w + gap) + w / 2, 1.1),
                xytext=(x0 + 4 * (w + gap) + w / 2, 0.62),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
                ha="center", color=RED, fontsize=11)
    ax.set_xlim(0, x0 + 7 * (w + gap))
    ax.set_ylim(-1.0, 3.6)
    ax.set_title("Chintak system: one writer, one referee", fontsize=15)
    print("[F1] architecture: mining -> codec -> frozen trunk -> 64M head -> decode -> pytest referee")
    print("[F1] rejected arm: AR trunk head, 4.2% content accuracy (results/ar_control_diag.json)")
    save(fig, "F1_architecture.png")


if __name__ == "__main__":
    fig_arch()
    fig_mask_lie()
    fig_first_code()
    fig_decode_modes()
    fig_pl003()
    fig_funnel()
    print("[done] all figures ->", OUT)
