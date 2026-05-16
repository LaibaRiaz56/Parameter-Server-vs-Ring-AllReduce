"""
models.py — Model definitions for both workloads.

Workload 1: LogisticRegression  — |G| ~ 3 KB,  compute-light
Workload 2: CIFAR10_CNN         — |G| ~ 240 MB, communication-heavy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

''
''
class LogisticRegression(nn.Module):
    """
    Linear classifier on CIFAR-10 (3072-dim → 10 classes).
    Gradient size: (3072 * 10 + 10) * 4 bytes = ~122 KB
    Used as the 'compute-light, small-gradient' workload.
    """
    def __init__(self, input_dim: int = 3072, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, 32, 32] → flatten → [B, 3072]
        x = x.view(x.size(0), -1)
        return self.fc(x)

    @property
    def gradient_size_bytes(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        return total * 4  # float32

    @property
    def gradient_size_str(self) -> str:
        b = self.gradient_size_bytes
        if b < 1024:
            return f"{b} B"
        elif b < 1024 ** 2:
            return f"{b/1024:.1f} KB"
        else:
            return f"{b/1024**2:.1f} MB"


class CIFAR10_CNN(nn.Module):
    """
    4-layer CNN on CIFAR-10.
    Architecture: Conv-BN-ReLU-Pool x2 → FC x2
    Gradient size: ~240 MB (all parameters, float32)
    Used as the 'communication-heavy' workload.

    We inflate the FC layers to reach ~240 MB gradient size
    as specified in the design document.
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Convolutional feature extractor
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)
        self.pool  = nn.MaxPool2d(2, 2)  # 32→16→8

        # Large fully-connected layers to reach ~240 MB gradient
        # After 2x pool: 128 * 8 * 8 = 8192
        self.fc1 = nn.Linear(8192, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1: [B,3,32,32] → [B,64,16,16]
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # Block 2: [B,64,16,16] → [B,128,8,8]
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # Flatten: [B,8192]
        x = x.view(x.size(0), -1)
        # FC layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)

    @property
    def gradient_size_bytes(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        return total * 4

    @property
    def gradient_size_str(self) -> str:
        b = self.gradient_size_bytes
        if b < 1024:
            return f"{b} B"
        elif b < 1024 ** 2:
            return f"{b/1024:.1f} KB"
        elif b < 1024 ** 3:
            return f"{b/1024**2:.1f} MB"
        else:
            return f"{b/1024**3:.1f} GB"


def get_model(workload: str) -> nn.Module:
    """Factory: returns model for the given workload name."""
    if workload == "logistic":
        return LogisticRegression()
    elif workload == "cnn":
        return CIFAR10_CNN()
    else:
        raise ValueError(f"Unknown workload: {workload!r}. Use 'logistic' or 'cnn'.")


def print_model_info(model: nn.Module, workload: str):
    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*50}")
    print(f"Workload     : {workload}")
    print(f"Model        : {model.__class__.__name__}")
    print(f"Total params : {total_params:,}")
    print(f"Trainable    : {trainable:,}")
    print(f"Gradient |G| : {model.gradient_size_str}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    for wl in ["logistic", "cnn"]:
        m = get_model(wl)
        print_model_info(m, wl)
        x = torch.randn(4, 3, 32, 32)
        y = m(x)
        print(f"  Output shape: {y.shape}")