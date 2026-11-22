import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from attacks_defenses.adaptive import pgd
from service.stubs import PreActResNet18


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
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    mode = args.mode

    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = CIFAR10("data", train=True, download=True, transform=ToTensor())
    val_samples = cfg["val_samples"]
    if not 0 < val_samples < len(dataset):
        parser.error("val_samples must leave at least one training and one validation image")
    indices = torch.randperm(len(dataset)).tolist()
    split = len(dataset) - val_samples
    train_indices = indices[:split][:cfg["train_samples"]]
    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, indices[split:])
    shuffle = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, generator=shuffle)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"])

    # Normalization runs inside the model, after noise or perturbation is added.
    model = PreActResNet18().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg["max_lr"], momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["max_lr"], epochs=cfg["epochs"], steps_per_epoch=len(loader),
        pct_start=cfg["warmup_fraction"], anneal_strategy="linear", cycle_momentum=False
    )
    amp = cfg["amp"] and device == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    eps = cfg["fast_at"]["eps_pixels"] / 255
    step = cfg["fast_at"]["step_pixels"] / 255
    checkpoint = Path("checkpoints") / f"{mode}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    best_pgd = -1.0
    print(f"Training {mode} on {device}, {len(train_set)} images")

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if mode == "gaussian":
                x = x + cfg["gaussian"]["sigma"] * torch.randn_like(x)
            elif mode == "fast_at":
                x = pgd(model, x, y, eps, alpha=step, steps=1, random_start=True)
            optimizer.zero_grad()
            with torch.autocast(device_type=device, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * x.size(0)
        print(f"Epoch {epoch + 1}: loss={total_loss / len(train_set):.4f}")
        if mode == "fast_at":
            score = pgd_accuracy(model, val_loader, device, eps)
            print(f"  PGD validation accuracy: {score:.1%}")
            if score <= best_pgd:
                continue
            best_pgd = score
        torch.save(model.state_dict(), checkpoint)

    print(f"Saved to {checkpoint}")

    model = PreActResNet18().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    x = val_set[0][0].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    print(f"Reload check: output shape={tuple(logits.shape)}")


if __name__ == "__main__":
    main()
