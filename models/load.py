from pathlib import Path

import torch

from service.stubs import MODEL_NAMES, PreActResNet18


CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def load_model(name, checkpoint_dir=CHECKPOINT_DIR):
    """Load a CIFAR-10 classifier in eval mode on CPU, accepting raw [0,1] images."""
    if name not in MODEL_NAMES:
        raise KeyError(f"Unknown model: {name}")
    if name == "robustbench":
        from robustbench.utils import load_model as load_public_model

        return load_public_model(
            model_name="Sehwag2021Proxy_R18", dataset="cifar10",
            threat_model="Linf", model_dir=str(checkpoint_dir),
        ).eval()

    weights = torch.load(Path(checkpoint_dir) / f"{name}.pt", map_location="cpu", weights_only=True)
    model = PreActResNet18()
    model.load_state_dict(weights)
    return model.eval()
