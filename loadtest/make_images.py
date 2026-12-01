"""Save the first CIFAR-10 test images of the team's fixed subset as PNG files.

The load test sends these real images instead of random noise.
Run once from the repo root (needs torchvision, which the project venv has):

    python -m loadtest.make_images            # 20 images -> loadtest/images/
"""
import argparse
from pathlib import Path

from common.io import encode_png, load_cifar10_subset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="loadtest/images")
    args = ap.parse_args()

    x, y, idx = load_cifar10_subset(args.n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        (out / f"{i:02d}_test{int(idx[i]):05d}_class{int(y[i])}.png").write_bytes(encode_png(x[i]))
    print(f"wrote {args.n} PNG files to {out}/")


if __name__ == "__main__":
    main()
