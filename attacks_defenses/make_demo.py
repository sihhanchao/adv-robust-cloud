"""Demo images: clean vs adversarial CIFAR-10 examples and what each defense predicts.

    python -m attacks_defenses.make_demo                  # 4 examples, written to results/demo/
    python -m attacks_defenses.make_demo --k 6 --scan 200

For each chosen test image it builds three L-inf attacks (eps = 8/255, 50-step PGD):
  adv_baseline   PGD on the undefended baseline
  adv_jpeg_bpda  adaptive (BPDA) PGD through baseline + jpeg50
  adv_fast_at    PGD on the adversarially trained fast_at model
and keeps images that tell the story of the talk:
  baseline is fooled; jpeg50 resists the plain attack but not the adaptive one; fast_at holds.

Outputs (results/demo/):
  raw/       32x32 lossless PNGs, ready to upload to POST /predict in the live demo
  big/       the same images enlarged to 256x256, plus the amplified perturbation
  demo_panel.png   one row per example, for the slides
  predictions.csv  every image x model/defense prediction (what the API should return)
  README.md        curl commands for the live demo
"""
import argparse
import csv
import os

import torch
import torch.nn.functional as F
from PIL import Image

from attacks_defenses.adaptive import DefendedModel, pgd
from attacks_defenses.defenses import DEFENSES
from attacks_defenses.model_zoo import get_model
from common.attack_config import PGD_ALPHA_RATIO, PGD_STEPS
from common.io import encode_png, load_cifar10_subset, quantize, requantize

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# (column name, attacked image key, model, defense) shown in the panel and the predictions file
CHECKS = [
    ("baseline", "clean", "baseline", "none"),
    ("baseline", "adv_baseline", "baseline", "none"),
    ("baseline + jpeg50", "clean", "baseline", "jpeg50"),
    ("baseline + jpeg50 (plain attack)", "adv_baseline", "baseline", "jpeg50"),
    ("baseline + jpeg50 (adaptive)", "adv_jpeg_bpda", "baseline", "jpeg50"),
    ("fast_at", "clean", "fast_at", "none"),
    ("fast_at", "adv_fast_at", "fast_at", "none"),
]


@torch.no_grad()
def predict(model, defense, x):
    p = F.softmax(model(DEFENSES[defense](x)), dim=1)
    conf, pred = p.max(1)
    return pred, conf


def attack(model, x, y, eps, steps):
    alpha = eps * PGD_ALPHA_RATIO * PGD_STEPS / steps          # 2.5 * eps / steps, as in evaluate.py
    torch.manual_seed(0)
    return requantize(pgd(model, x, y, eps, alpha=alpha, steps=steps))


def to_pil(img, size=None):
    arr = quantize(img).permute(1, 2, 0).cpu().numpy()
    im = Image.fromarray(arr, "RGB")
    return im.resize((size, size), Image.NEAREST) if size else im


def perturbation_image(adv, clean, eps):
    """Map delta in [-eps, eps] to [0, 1] (grey = no change) so the noise is visible."""
    return (0.5 + (adv - clean) / (2 * eps)).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="number of examples to keep")
    ap.add_argument("--scan", type=int, default=100, help="test images to search through")
    ap.add_argument("--eps", type=int, default=8, help="L-inf budget in /255")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    eps = args.eps / 255

    models = {m: get_model(m, args.device) for m in ("baseline", "fast_at")}
    x, y, idx = load_cifar10_subset(args.scan, args.data)
    x, y = x.to(args.device), y.to(args.device)

    print(f"attacking {len(x)} images (eps = {args.eps}/255, {args.steps} steps) ...")
    imgs = {
        "clean": x,
        "adv_baseline": attack(models["baseline"], x, y, eps, args.steps),
        "adv_jpeg_bpda": attack(DefendedModel(models["baseline"], "jpeg50", bpda_on=True), x, y, eps, args.steps),
        "adv_fast_at": attack(models["fast_at"], x, y, eps, args.steps),
    }
    preds = {}
    for _, key, m, d in CHECKS:
        preds[(key, m, d)] = predict(models[m], d, imgs[key])

    def ok(key, m, d):
        return preds[(key, m, d)][0] == y

    clean_ok = ok("clean", "baseline", "none") & ok("clean", "baseline", "jpeg50") & ok("clean", "fast_at", "none")
    core = (clean_ok & ~ok("adv_baseline", "baseline", "none") & ~ok("adv_jpeg_bpda", "baseline", "jpeg50")
            & ok("adv_fast_at", "fast_at", "none"))
    story = core & ok("adv_baseline", "baseline", "jpeg50")          # jpeg also survives the plain attack
    # prefer images that fit the full story, and one image per class so the examples vary
    ranked = story.nonzero().flatten().tolist() + [i for i in core.nonzero().flatten().tolist() if not story[i]]
    chosen, seen = [], set()
    for i in ranked:
        if int(y[i]) not in seen:
            chosen.append(i)
            seen.add(int(y[i]))
    chosen += [i for i in ranked if i not in chosen]
    chosen = chosen[:args.k]
    print(f"{int(story.sum())} images fit the full story, {int(core.sum())} the core story; keeping {len(chosen)}")
    if not chosen:
        raise SystemExit("no image fits; try a larger --scan")

    for sub in ("raw", "big"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    rows = []
    for n, i in enumerate(chosen):
        tag = f"ex{n + 1}_{CLASSES[int(y[i])]}"
        for key in imgs:
            with open(os.path.join(args.out, "raw", f"{tag}_{key}.png"), "wb") as f:
                f.write(encode_png(imgs[key][i]))
            to_pil(imgs[key][i], 256).save(os.path.join(args.out, "big", f"{tag}_{key}.png"))
        to_pil(perturbation_image(imgs["adv_baseline"][i], x[i], eps), 256).save(
            os.path.join(args.out, "big", f"{tag}_perturbation.png"))
        for name, key, m, d in CHECKS:
            pred, conf = preds[(key, m, d)]
            rows.append(dict(example=tag, test_index=int(idx[i]), label=CLASSES[int(y[i])],
                             file=f"raw/{tag}_{key}.png", model=m, defense=d, shown_as=name,
                             prediction=CLASSES[int(pred[i])], confidence=round(float(conf[i]), 3),
                             correct=int(pred[i] == y[i])))
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    make_panel(chosen, imgs, preds, y, x, eps, args)
    write_readme(rows, args)
    print(f"written to {args.out}/ (demo_panel.png, raw/, big/, predictions.csv, README.md)")


def make_panel(chosen, imgs, preds, y, x, eps, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def label(key, m, d, i, who):
        pred, conf = preds[(key, m, d)]
        c = int(pred[i])
        return f"{who}: {CLASSES[c]} ({float(conf[i]) * 100:.0f}%)", ("#1a7f37" if c == int(y[i]) else "#cf222e")

    cols = ["Original", f"Attack on baseline\n(PGD, eps={args.eps}/255)", "Perturbation\n(amplified)",
            "Adaptive attack\nthrough JPEG-50", "Attack on\nfast_at"]
    fig, axes = plt.subplots(len(chosen), 5, figsize=(13, 3.6 * len(chosen)), squeeze=False)
    for r, i in enumerate(chosen):
        cells = [
            (imgs["clean"][i], [label("clean", "baseline", "none", i, "baseline")]),
            (imgs["adv_baseline"][i], [label("adv_baseline", "baseline", "none", i, "baseline"),
                                       label("adv_baseline", "baseline", "jpeg50", i, "+jpeg50")]),
            (perturbation_image(imgs["adv_baseline"][i], x[i], eps), [(f"|delta| <= {args.eps}/255", "#57606a")]),
            (imgs["adv_jpeg_bpda"][i], [label("adv_jpeg_bpda", "baseline", "jpeg50", i, "+jpeg50")]),
            (imgs["adv_fast_at"][i], [label("adv_fast_at", "fast_at", "none", i, "fast_at")]),
        ]
        for c, (img, lines) in enumerate(cells):
            ax = axes[r][c]
            ax.imshow(quantize(img).permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=10, pad=8)
            for k, (text, color) in enumerate(lines):
                ax.text(0.5, -0.08 - 0.12 * k, text, transform=ax.transAxes, ha="center", va="top",
                        fontsize=9, color=color)
        axes[r][0].set_ylabel(f"true: {CLASSES[int(y[i])]}", fontsize=10)
    fig.tight_layout(h_pad=5.0, rect=(0, 0.03, 1, 1))
    fig.text(0.5, 0.005, "Green = correct prediction, red = fooled", ha="center", fontsize=10, color="#57606a")
    fig.savefig(os.path.join(args.out, "demo_panel.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_readme(rows, args):
    first = rows[0]["example"]
    lines = [
        "# Demo images",
        "",
        f"Generated by `python -m attacks_defenses.make_demo` (eps = {args.eps}/255, {args.steps}-step PGD).",
        "`raw/` holds 32x32 lossless PNGs for the API; `big/` holds 256x256 copies for slides;",
        "`predictions.csv` lists what each model/defense predicts (the API returns the same, see consistency_results.csv).",
        "",
        "## Live demo (replace API with the service address)",
        "",
        "```bash",
        "API=http://34.23.78.118:8080",
        f"curl -s -F file=@raw/{first}_clean.png        \"$API/predict?model=baseline&defense=none\"     # correct",
        f"curl -s -F file=@raw/{first}_adv_baseline.png \"$API/predict?model=baseline&defense=none\"     # fooled",
        f"curl -s -F file=@raw/{first}_adv_baseline.png \"$API/predict?model=baseline&defense=jpeg50\"   # JPEG seems to help",
        f"curl -s -F file=@raw/{first}_adv_jpeg_bpda.png \"$API/predict?model=baseline&defense=jpeg50\"  # adaptive attack breaks it",
        f"curl -s -F file=@raw/{first}_adv_fast_at.png  \"$API/predict?model=fast_at&defense=none\"      # adversarial training holds",
        "```",
        "",
        "Each response includes `label` (class index), `probs`, and the timing fields.",
        "Class indices: " + ", ".join(f"{i}={c}" for i, c in enumerate(CLASSES)) + ".",
    ]
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
