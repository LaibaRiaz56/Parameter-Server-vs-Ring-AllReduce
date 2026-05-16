"""
metrics.py — Per-iteration timing logger, workload characterization,
             CSV writer, and experimental setup documenter.

Used by ALL training scripts to produce consistent, comparable results.
"""

import os
import time
import csv
import json
import platform
import socket
import subprocess
from dataclasses import dataclass, asdict
from typing import List, Optional
import torch


# ─── Workload Characterization ──────────────────────────────────────────────────
@dataclass
class WorkloadProfile:
    """Characterizes the compute vs communication profile of a training workload."""
    workload: str
    model_class: str
    gradient_bytes: int
    local_batch_size: int
    world_size: int
    dataset_size: int

    # Derived
    @property
    def gradient_kb(self) -> float:
        return self.gradient_bytes / 1024

    @property
    def gradient_mb(self) -> float:
        return self.gradient_bytes / 1024 ** 2

    @property
    def global_batch_size(self) -> int:
        return self.local_batch_size * self.world_size

    @property
    def samples_per_worker(self) -> int:
        return self.dataset_size // self.world_size

    def v_ps_bytes(self) -> int:
        """Total bytes handled by PS server per iteration: 2 * N * |G|"""
        return 2 * self.world_size * self.gradient_bytes

    def v_ra_per_node_bytes(self) -> int:
        """Per-node bytes in Ring AllReduce per iteration: 2*(N-1)/N * |G|"""
        n = self.world_size
        return int(2 * (n - 1) / n * self.gradient_bytes)

    def bandwidth_ratio(self) -> float:
        """PS server load / RA per-node load  (should be ~4.5× at N=3)"""
        return self.v_ps_bytes() / max(self.v_ra_per_node_bytes(), 1)

    def amdahl_ceiling(self, p_parallel: float, n: int) -> float:
        """Theoretical max speedup: S(N) = 1 / ((1-P) + P/N)"""
        return 1.0 / ((1 - p_parallel) + p_parallel / n)

    def gustafson_speedup(self, p_parallel: float, n: int) -> float:
        """Gustafson weak-scaling speedup: S_G(N) = N - (1-P)*(N-1)"""
        return n - (1 - p_parallel) * (n - 1)

    def print_summary(self):
        n = self.world_size
        print(f"\n{'─'*60}")
        print(f"  WORKLOAD PROFILE: {self.workload.upper()}")
        print(f"{'─'*60}")
        print(f"  Model              : {self.model_class}")
        print(f"  Gradient |G|       : {self.gradient_mb:.1f} MB  ({self.gradient_bytes:,} bytes)")
        print(f"  Local batch size   : {self.local_batch_size}")
        print(f"  Global batch size  : {self.global_batch_size}  ({n} workers × {self.local_batch_size})")
        print(f"  Samples/worker     : {self.samples_per_worker:,}")
        print(f"  V_PS (server/iter) : {self.v_ps_bytes()/1024**2:.1f} MB  (2 × {n} × |G|)")
        print(f"  V_RA (node/iter)   : {self.v_ra_per_node_bytes()/1024**2:.2f} MB  (2(N-1)/N × |G|)")
        print(f"  Bandwidth ratio    : {self.bandwidth_ratio():.2f}×  (PS server vs RA node)")
        print(f"  Amdahl S(N={n})    : {self.amdahl_ceiling(0.90, n):.2f}× (P=0.90)")
        print(f"  Amdahl S(N={n})    : {self.amdahl_ceiling(0.95, n):.2f}× (P=0.95)")
        print(f"{'─'*60}\n")


# ─── Timing Logger ──────────────────────────────────────────────────────────────
class IterationTimer:
    """
    Records wall-clock time for each training iteration.

    Usage:
        timer = IterationTimer(rank=0, arch="ring_allreduce", workload="cnn")
        for batch in loader:
            timer.start()
            # ... forward + backward + sync ...
            timer.stop(loss=loss.item())
        timer.save("results/ring_cnn_rank0.csv")
    """

    def __init__(self, rank: int, arch: str, workload: str, world_size: int):
        self.rank = rank
        self.arch = arch
        self.workload = workload
        self.world_size = world_size
        self.records: List[dict] = []
        self._t_start: Optional[float] = None
        self._epoch: int = 0
        self._iter: int = 0
        self._warmup_done: bool = False  # skip iteration 0 (JIT/cache warmup)

    def set_epoch(self, epoch: int):
        self._epoch = epoch
        self._iter = 0

    def start(self):
        self._t_start = time.perf_counter()

    def stop(self, loss: float, accuracy: Optional[float] = None):
        elapsed = time.perf_counter() - self._t_start
        # Skip first iteration of first epoch (warmup)
        if not self._warmup_done and self._epoch == 0 and self._iter == 0:
            self._warmup_done = True
            self._iter += 1
            return
        self.records.append({
            "epoch":      self._epoch,
            "iteration":  self._iter,
            "rank":       self.rank,
            "arch":       self.arch,
            "workload":   self.workload,
            "world_size": self.world_size,
            "iter_time_s": round(elapsed, 6),
            "loss":       round(loss, 6),
            "accuracy":   round(accuracy, 4) if accuracy is not None else None,
        })
        self._iter += 1

    def epoch_summary(self, test_acc: Optional[float] = None) -> dict:
        epoch_records = [r for r in self.records if r["epoch"] == self._epoch]
        if not epoch_records:
            return {}
        times = [r["iter_time_s"] for r in epoch_records]
        losses = [r["loss"] for r in epoch_records]
        import statistics
        return {
            "epoch": self._epoch,
            "rank": self.rank,
            "arch": self.arch,
            "workload": self.workload,
            "world_size": self.world_size,
            "n_iters": len(times),
            "median_iter_time_s": round(statistics.median(times), 6),
            "mean_iter_time_s":   round(sum(times)/len(times), 6),
            "total_epoch_time_s": round(sum(times), 4),
            "final_loss":         round(losses[-1], 6),
            "test_accuracy":      round(test_acc, 4) if test_acc is not None else None,
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not self.records:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)

    def save_epoch_summary(self, path: str, rows: List[dict]):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not rows:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


# ─── Accuracy Computation ───────────────────────────────────────────────────────
@torch.no_grad()
def compute_accuracy(model: torch.nn.Module, loader, device: str = "cpu") -> float:
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return correct / total


# ─── Hardware / Environment Info ────────────────────────────────────────────────
def get_node_info() -> dict:
    info = {
        "hostname": socket.gethostname(),
        "ip": socket.gethostbyname(socket.gethostname()),
        "os": platform.system() + " " + platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
    }
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if "MemTotal" in line:
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / 1024 ** 2, 1)
                    break
    except Exception:
        info["ram_gb"] = "unknown"
    try:
        result = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5)
        for line in result.stdout.splitlines():
            if "Model name" in line:
                info["cpu_model"] = line.split(":")[1].strip()
                break
    except Exception:
        info["cpu_model"] = platform.processor()
    return info


def print_node_info():
    info = get_node_info()
    print(f"\n{'='*50}")
    print("  NODE HARDWARE INFO")
    print(f"{'='*50}")
    for k, v in info.items():
        print(f"  {k:<15}: {v}")
    print(f"{'='*50}\n")


def save_node_info(path: str):
    info = get_node_info()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    print_node_info()
    from models import get_model
    for wl in ["logistic", "cnn"]:
        m = get_model(wl)
        g = sum(p.numel() for p in m.parameters()) * 4
        profile = WorkloadProfile(
            workload=wl, model_class=m.__class__.__name__,
            gradient_bytes=g, local_batch_size=32,
            world_size=3, dataset_size=50000
        )
        profile.print_summary()