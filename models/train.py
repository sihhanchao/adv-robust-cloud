import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, ToTensor

from attacks_defenses.adaptive import pgd
from models.load import CHECKPOINT_DIR, load_model
from service.stubs import PreActResNet18


@torch.no_grad()
def validation_metrics(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y, reduction="sum")
        total_correct += (logits.argmax(1) == y).sum()
    n = len(loader.dataset)
    return total_loss.item() / n, total_correct.item() / n


def pgd_accuracy(model, loader, device, eps):
    model.eval()
    correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd(model, x, y, eps)
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == y).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "gaussian", "fast_at"), default="baseline")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--smoke", action="store_true", help="Run a short training and reload check")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.smoke:
        cfg.update(cfg["smoke"])
    checkpoint_dir = args.checkpoint_dir or (CHECKPOINT_DIR / "smoke" if args.smoke else CHECKPOINT_DIR)
    mode = args.mode

    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_transform = Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), ToTensor()])
    train_dataset = CIFAR10(args.data_dir, train=True, download=True, transform=train_transform)
    val_samples = cfg["val_samples"]
    if not 0 < val_samples < len(train_dataset):
        parser.error("val_samples must leave at least one training and one validation image")
    indices = torch.randperm(len(train_dataset)).tolist()
    split = len(train_dataset) - val_samples
    train_samples = cfg["train_samples"]
    if type(train_samples) is not int or not 1 <= train_samples <= split:
        parser.error(f"train_samples must be an integer between 1 and {split}")
    train_indices = indices[:train_samples]
    val_dataset = CIFAR10(args.data_dir, train=True, transform=ToTensor())
    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(val_dataset, indices[split:])
    shuffle = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, generator=shuffle)
    val_generator = torch.Generator().manual_seed(cfg["seed"])
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], generator=val_generator)

    # Normalization runs inside the model, after noise or perturbation is added.
    model = PreActResNet18().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg["max_lr"], momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["max_lr"], epochs=cfg["epochs"], steps_per_epoch=len(loader),
        pct_start=float(cfg["warmup_fraction"]), anneal_strategy="linear", cycle_momentum=False
    )
    amp = cfg["amp"] and device == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    if mode == "fast_at":
        pgd_loader = DataLoader(val_set, batch_size=cfg["batch_size"])
        eps = cfg["fast_at"]["eps_pixels"] / 255
        step = cfg["fast_at"]["step_pixels"] / 255
        collapse_score = cfg["fast_at"].get("collapse_score", 0.05)
        collapse_drop = cfg["fast_at"].get("collapse_drop", 0.10)
        if not 0 <= collapse_score <= 1 or not 0 < collapse_drop <= 1:
            parser.error("collapse_score must be in [0,1] and collapse_drop in (0,1]")
        tracked_bn = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d) and m.track_running_stats]
        previous_score = None
        best_pgd = -1.0
    checkpoint = checkpoint_dir / f"{mode}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{mode}-", dir=checkpoint.parent))
    print(f"Training {mode} on {device}, {len(train_set)} images")

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        total_correct = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if mode == "gaussian":
                x = x + cfg["gaussian"]["sigma"] * torch.randn_like(x)
            elif mode == "fast_at":
                # Use batch statistics for PGD, updating the running buffers only for training.
                for bn in tracked_bn:
                    bn.track_running_stats = False
                try:
                    x = pgd(model, x, y, eps, alpha=step, steps=1, random_start=True)
                finally:
                    for bn in tracked_bn:
                        bn.track_running_stats = True
            optimizer.zero_grad()
            with torch.autocast(device_type=device, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scale = scaler.get_scale() if amp else None
            scaler.step(optimizer)
            scaler.update()
            if not amp or scaler.get_scale() >= scale:
                scheduler.step()
            total_loss += loss.detach() * x.size(0)
            total_correct += (logits.detach().argmax(1) == y).sum()
        val_loss, val_acc = validation_metrics(model, val_loader, device)
        print(
            f"Epoch {epoch + 1}: loss={total_loss.item() / len(train_set):.4f}, "
            f"acc={total_correct.item() / len(train_set):.2%}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2%}"
        )
        epoch_path = run_dir / f"epoch-{epoch + 1}.pt"
        torch.save(model.state_dict(), epoch_path)
        if mode == "fast_at":
            score = pgd_accuracy(model, pgd_loader, device, eps)
            print(f"  PGD validation accuracy: {score:.1%}")
            if previous_score is not None and score <= collapse_score and previous_score - score >= collapse_drop:
                print(f"  PGD accuracy collapsed. Stopping with the best checkpoint ({best_pgd:.1%}).")
                break
            previous_score = score
            if score <= best_pgd:
                continue
            best_pgd = score
        # Publish the selected weights only after serialization completes.
        pending = run_dir / "selected.tmp"
        copyfile(epoch_path, pending)
        pending.replace(checkpoint)

    print(f"Saved to {checkpoint}")

    model = load_model(mode, checkpoint_dir).to(device)
    x = val_set[0][0].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    print(f"Reload check: output shape={tuple(logits.shape)}")


if __name__ == "__main__":
    main()
