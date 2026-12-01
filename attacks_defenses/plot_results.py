"""Figures for the attack/defense section, from results/accuracy.csv.

    python -m attacks_defenses.plot_results --model baseline

Writes to results/figures/:
  transforms_acc_vs_eps_{model}.png         accuracy vs eps per defense, strongest (adaptive) attack
  transforms_oblivious_vs_adaptive_{model}.png   how much plain PGD overstates each transform's robustness
  smoothing_acc_vs_eps.png                  randomized smoothing accuracy vs eps for each N
If an experiment was run more than once, the latest row wins.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_latest(path):
    latest = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["exp"], r["model"], r["defense"], r["attack"], int(r["eps"]), r["n_rs"])
            latest[key] = r
    return list(latest.values())


def strongest(rows, model, defense, eps):
    """Accuracy under the strongest attack recorded for (model, defense, eps)."""
    accs = [float(r["acc"]) for r in rows if r["exp"] == "transforms" and r["model"] == model
            and r["defense"] == defense and int(r["eps"]) == eps and r["attack"] != "clean"]
    return min(accs) if accs else None


def reference_curve(rows, model="fast_at"):
    """(eps, acc%) for an undefended model under its strongest PGD run, e.g. fast_at as a comparison line."""
    best = {}
    for r in rows:
        if r["exp"] == "transforms" and r["model"] == model and r["defense"] == "none":
            e, acc = int(r["eps"]), float(r["acc"]) * 100
            best[e] = min(best.get(e, acc), acc)
    return sorted(best.items())


REFERENCE_STYLES = {"fast_at": ("k--", "s"), "robustbench": ("k:", "^")}


def plot_reference(ax, rows):
    """Adversarially trained models under PGD, drawn as black comparison lines."""
    for model, (style, marker) in REFERENCE_STYLES.items():
        pts = reference_curve(rows, model)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], style, marker=marker, label=f"{model} (PGD)")


def plot_transforms(rows, model, out):
    t = [r for r in rows if r["exp"] == "transforms" and r["model"] == model]
    if not t:
        print(f"no transforms rows for {model}")
        return
    defenses = list(dict.fromkeys(r["defense"] for r in t))
    eps_list = sorted({int(r["eps"]) for r in t if int(r["eps"]) > 0})

    fig, ax = plt.subplots(figsize=(7.2, 4))
    for d in defenses:
        clean = [float(r["acc"]) for r in t if r["defense"] == d and r["attack"] == "clean"]
        xs, ys = [0], [clean[-1] if clean else None]
        for e in eps_list:
            xs.append(e)
            ys.append(strongest(rows, model, d, e))
        ax.plot(xs, [v * 100 if v is not None else float("nan") for v in ys], marker="o", label=d)
    plot_reference(ax, rows)
    ax.set_xlabel("L-inf eps (/255)")
    ax.set_ylabel("accuracy (%)")
    n_img = t[-1]["n_images"]
    ax.set_title(f"{model}: accuracy under the strongest attack (n = {n_img})")
    ax.set_xticks([0] + eps_list)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"transforms_acc_vs_eps_{model}.png"), dpi=200)
    plt.close(fig)

    defs = [d for d in defenses if d != "none"]
    fig, axes = plt.subplots(1, len(eps_list), figsize=(max(4.2 * len(eps_list), 6), 4.2), sharey=True, squeeze=False)
    def last(d, attacks, e=None):
        v = [float(r["acc"]) * 100 for r in t if r["defense"] == d and r["attack"] in attacks
             and (e is None or int(r["eps"]) == e)]
        return v[-1] if v else 0

    def strongest_prefix(d, e, prefixes):
        """Lowest accuracy over attacks whose name starts with a prefix (default and e.g. _s50 runs)."""
        v = [float(r["acc"]) * 100 for r in t if r["defense"] == d and int(r["eps"]) == e
             and r["attack"].startswith(prefixes)]
        return min(v) if v else 0

    def strongest_adaptive(d, e):
        return strongest_prefix(d, e, ("bpda_pgd", "pgd_true_grad"))

    w = 0.27
    for ax, e in zip(axes[0], eps_list):
        xs = list(range(len(defs)))
        groups = [("clean", [last(d, ("clean",)) for d in defs], "#9e9e9e"),
                  ("plain PGD (oblivious)", [strongest_prefix(d, e, ("pgd_oblivious",)) for d in defs], "#1f77b4"),
                  ("adaptive (BPDA / true grad)", [strongest_adaptive(d, e) for d in defs], "#ff7f0e")]
        for k, (label, vals, color) in enumerate(groups):
            bars = ax.bar([i + (k - 1) * w for i in xs], vals, w, label=label, color=color)
            ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], fontsize=7, padding=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(defs, rotation=30, fontsize=8)
        ax.set_title(f"eps = {e}/255")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{model}: plain vs adaptive attack (n = {t[-1]['n_images']})", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, f"transforms_oblivious_vs_adaptive_{model}.png"), dpi=200)
    plt.close(fig)


def plot_smoothing(rows, out):
    s = [r for r in rows if r["exp"] == "smoothing"]
    if not s:
        print("no smoothing rows")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in sorted({int(r["n_rs"]) for r in s}):
        # clean at eps 0; for eps > 0 the strongest EOT-PGD run (default or e.g. eot_pgd_s50)
        best = {}
        for r in s:
            if int(r["n_rs"]) != n or not (r["attack"] == "clean" or r["attack"].startswith("eot_pgd")):
                continue
            e, acc = int(r["eps"]), float(r["acc"]) * 100
            best[e] = min(best.get(e, acc), acc)
        pts = sorted(best.items())
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"N = {n}")
    plot_reference(ax, rows)
    ax.set_xlabel("L-inf eps (/255), EOT-PGD")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Randomized smoothing (sigma = 0.25)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "smoothing_acc_vs_eps.png"), dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/accuracy.csv")
    p.add_argument("--model", nargs="+", default=["baseline"])
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load_latest(args.csv)
    for m in args.model:
        plot_transforms(rows, m, args.out)
    plot_smoothing(rows, args.out)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
