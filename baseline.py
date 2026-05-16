"""
baseline.py — Single-machine baseline (Phase 2).

Runs standard SGD on a single machine for both workloads.
Records per-iteration time, training loss, and test accuracy.
These become the speedup denominator for all distributed experiments.

Usage:
    python baseline.py --workload logistic --epochs 10 --batch_size 32
    python baseline.py --workload cnn      --epochs 10 --batch_size 32
"""

import argparse
import os
import time
import statistics
import torch
import torch.nn as nn
import torch.optim as optim

from models import get_model, print_model_info
from data_utils import get_single_machine_loaders
from metrics import IterationTimer, WorkloadProfile, compute_accuracy, print_node_info, save_node_info


def train_one_epoch(model, loader, optimizer, criterion, device, timer, epoch):
    model.train()
    timer.set_epoch(epoch)
    total_loss = 0.0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        timer.start()

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        timer.stop(loss=loss.item())
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    parser = argparse.ArgumentParser(description="Single-machine baseline")
    parser.add_argument("--workload",   type=str, default="cnn",
                        choices=["logistic", "cnn"],
                        help="Which workload to run")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cpu"

    # ── Node info ────────────────────────────────────────────────────────────
    print_node_info()
    save_node_info(os.path.join(args.output_dir, "node_info_baseline.json"))

    # ── Model + data ─────────────────────────────────────────────────────────
    model = get_model(args.workload).to(device)
    print_model_info(model, args.workload)

    # ── Workload profile ─────────────────────────────────────────────────────
    gradient_bytes = sum(p.numel() for p in model.parameters()) * 4
    profile = WorkloadProfile(
        workload=args.workload,
        model_class=model.__class__.__name__,
        gradient_bytes=gradient_bytes,
        local_batch_size=args.batch_size,
        world_size=1,
        dataset_size=50000,
    )
    profile.print_summary()

    train_loader, test_loader = get_single_machine_loaders(
        batch_size=args.batch_size
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    timer = IterationTimer(rank=0, arch="baseline", workload=args.workload, world_size=1)

    epoch_summaries = []
    total_train_start = time.perf_counter()

    print(f"\n{'─'*60}")
    print(f"  BASELINE TRAINING  |  workload={args.workload}  |  epochs={args.epochs}")
    print(f"{'─'*60}")

    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, timer, epoch
        )
        epoch_wall = time.perf_counter() - t0
        test_acc = compute_accuracy(model, test_loader, device)
        scheduler.step()

        summary = timer.epoch_summary(test_acc)
        summary["epoch_wall_time_s"] = round(epoch_wall, 4)
        epoch_summaries.append(summary)

        print(
            f"  Epoch {epoch+1:02d}/{args.epochs} | "
            f"loss={avg_loss:.4f} | "
            f"acc={test_acc*100:.2f}% | "
            f"epoch_time={epoch_wall:.2f}s | "
            f"median_iter={summary.get('median_iter_time_s', 0)*1000:.1f}ms"
        )

    total_train_time = time.perf_counter() - total_train_start

    # ── Compute speedup metrics ───────────────────────────────────────────────
    all_iter_times = [r["iter_time_s"] for r in timer.records]
    median_iter    = statistics.median(all_iter_times) if all_iter_times else 0
    throughput     = args.batch_size / median_iter if median_iter > 0 else 0

    print(f"\n{'─'*60}")
    print(f"  BASELINE SUMMARY")
    print(f"{'─'*60}")
    print(f"  Total training time  : {total_train_time:.2f}s")
    print(f"  Median iter time     : {median_iter*1000:.2f} ms")
    print(f"  Throughput           : {throughput:.1f} samples/sec")
    print(f"  Final test accuracy  : {epoch_summaries[-1].get('test_accuracy', 0)*100:.2f}%")
    print(f"  Final training loss  : {epoch_summaries[-1].get('final_loss', 0):.4f}")
    print(f"{'─'*60}\n")

    # ── Save results ─────────────────────────────────────────────────────────
    prefix = os.path.join(args.output_dir, f"baseline_{args.workload}")
    timer.save(f"{prefix}_iterations.csv")
    timer.save_epoch_summary(f"{prefix}_epochs.csv", epoch_summaries)

    # Save summary JSON for analyze_results.py
    import json
    summary_data = {
        "arch": "baseline",
        "workload": args.workload,
        "world_size": 1,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "total_train_time_s": round(total_train_time, 4),
        "median_iter_time_s": round(median_iter, 6),
        "throughput_samples_per_sec": round(throughput, 2),
        "final_test_accuracy": round(epoch_summaries[-1].get("test_accuracy", 0), 4),
        "final_loss": round(epoch_summaries[-1].get("final_loss", 0), 6),
        "gradient_bytes": gradient_bytes,
        "gradient_str": profile.v_ps_bytes().__class__.__name__,  # just reuse
    }
    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"Results saved to {prefix}_*.csv  and  {prefix}_summary.json")


if __name__ == "__main__":
    main()