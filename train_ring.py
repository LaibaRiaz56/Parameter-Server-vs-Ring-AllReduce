import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

from models import get_model, print_model_info
from data_utils import get_data_loaders
from metrics import (
    IterationTimer,
    compute_accuracy,
    WorkloadProfile,
)


# ─────────────────────────────────────────────────────────────
# Distributed setup
# ─────────────────────────────────────────────────────────────
def setup(rank, world_size, master_addr, master_port):

    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
    )

    print(f"Rank {rank}: process group initialized")


def cleanup():

    dist.destroy_process_group()


# ─────────────────────────────────────────────────────────────
# Ring AllReduce gradient averaging
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def average_gradients(model):

    for param in model.parameters():

        if param.grad is None:
            continue

        dist.all_reduce(
            param.grad.data,
            op=dist.ReduceOp.SUM
        )

        param.grad.data /= dist.get_world_size()


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────
def train(args):

    setup(
        args.rank,
        args.world_size,
        args.master_addr,
        args.master_port
    )

    device = "cpu"

    # ─────────────────────────────────────────────────────────
    # Model
    # ─────────────────────────────────────────────────────────
    model = get_model(args.workload).to(device)

    if args.rank == 0:
        print_model_info(model, args.workload)

    # ─────────────────────────────────────────────────────────
    # Workload profile
    # ─────────────────────────────────────────────────────────
    gradient_bytes = (
        sum(p.numel() for p in model.parameters()) * 4
    )

    profile = WorkloadProfile(
        workload=args.workload,
        model_class=model.__class__.__name__,
        gradient_bytes=gradient_bytes,
        local_batch_size=args.batch_size,
        world_size=args.world_size,
        dataset_size=50000,
    )

    if args.rank == 0:
        profile.print_summary()

    # ─────────────────────────────────────────────────────────
    # Data loaders
    # ─────────────────────────────────────────────────────────
    train_loader, test_loader = get_data_loaders(
        workload=args.workload,
        rank=args.rank,
        world_size=args.world_size,
        batch_size=args.batch_size,
    )

    # ─────────────────────────────────────────────────────────
    # Loss + optimizer
    # ─────────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4
    )

    # ─────────────────────────────────────────────────────────
    # Timer
    # ─────────────────────────────────────────────────────────
    timer = IterationTimer(
        rank=args.rank,
        arch="ring_allreduce",
        workload=args.workload,
        world_size=args.world_size,
    )

    # ─────────────────────────────────────────────────────────
    # Start training
    # ─────────────────────────────────────────────────────────
    if args.rank == 0:

        print("\n" + "─" * 60)
        print(
            f"  RING ALLREDUCE TRAINING | "
            f"workers={args.world_size} | "
            f"workload={args.workload}"
        )
        print("─" * 60 + "\n")

    total_start = time.perf_counter()

    # ─────────────────────────────────────────────────────────
    # Epoch loop
    # ─────────────────────────────────────────────────────────
    for epoch in range(args.epochs):

        model.train()

        timer.set_epoch(epoch)

        epoch_loss = 0.0

        epoch_start = time.perf_counter()

        # ─────────────────────────────────────────────────────
        # Batch loop
        # ─────────────────────────────────────────────────────
        for batch_idx, (imgs, labels) in enumerate(train_loader):

            imgs = imgs.to(device)
            labels = labels.to(device)

            timer.start()

            optimizer.zero_grad()

            outputs = model(imgs)

            loss = criterion(outputs, labels)

            loss.backward()

            # ─────────────────────────────────────────────────
            # Gradient synchronization
            # ─────────────────────────────────────────────────
            average_gradients(model)

            optimizer.step()

            timer.stop(loss.item())

            epoch_loss += loss.item()

            # Print every 100 batches only
            if (
                batch_idx % 100 == 0
                and args.rank == 0
            ):
                print(
                    f"Epoch {epoch+1} | "
                    f"Batch {batch_idx}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}"
                )

        # ─────────────────────────────────────────────────────
        # Accuracy
        # ─────────────────────────────────────────────────────
        acc = compute_accuracy(
            model,
            test_loader,
            device
        )

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        summary = timer.epoch_summary(acc)

        if args.rank == 0:

            median_iter = (
                summary.get(
                    "median_iter_time_s",
                    0
                ) * 1000
            )

            print(
                f"\nEpoch {epoch+1}/{args.epochs} | "
                f"loss={epoch_loss/len(train_loader):.4f} | "
                f"acc={acc*100:.2f}% | "
                f"epoch_time={epoch_time:.2f}s | "
                f"median_iter={median_iter:.2f}ms\n"
            )

    # ─────────────────────────────────────────────────────────
    # Final summary
    # ─────────────────────────────────────────────────────────
    total_time = (
        time.perf_counter() - total_start
    )

    all_iter_times = [
        r["iter_time_s"]
        for r in timer.records
    ]

    median_iter = (
        statistics.median(all_iter_times)
        if all_iter_times else 0
    )

    throughput = (
        args.batch_size / median_iter
        if median_iter > 0 else 0
    )

    # ─────────────────────────────────────────────────────────
    # Save results
    # ─────────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)

    prefix = (
        f"results/ring_{args.workload}"
        f"_rank{args.rank}"
    )

    timer.save(f"{prefix}_iterations.csv")

    if args.rank == 0:

        print("\n" + "─" * 60)
        print("  FINAL SUMMARY")
        print("─" * 60)

        print(
            f"Total training time : "
            f"{total_time:.2f}s"
        )

        print(
            f"Median iter time    : "
            f"{median_iter*1000:.2f} ms"
        )

        print(
            f"Throughput          : "
            f"{throughput:.2f} samples/sec"
        )

        print(
            f"Final accuracy      : "
            f"{acc*100:.2f}%"
        )

        print("─" * 60)

        print("\nTraining complete.")
        print("Results saved to results/\n")

    cleanup()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workload",
        type=str,
        default="logistic",
        choices=["logistic", "cnn"]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--rank",
        type=int,
        required=True
    )

    parser.add_argument(
        "--world_size",
        type=int,
        required=True
    )

    parser.add_argument(
        "--master_addr",
        type=str,
        default="127.0.0.1"
    )

    parser.add_argument(
        "--master_port",
        type=int,
        default=29500
    )

    args = parser.parse_args()

    train(args)