import argparse
import pickle
import socket

import torch
import torch.nn as nn
import torch.optim as optim
from models import get_model
from data_utils import get_data_loaders
from metrics import IterationTimer, compute_accuracy


class PSClient:
    def __init__(self, host, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))

    def exchange_gradients(self, gradients):
        self.sock.sendall(pickle.dumps(gradients))

        data = b""
        while True:
            packet = self.sock.recv(4096)
            if not packet:
                break
            data += packet
            if len(packet) < 4096:
                break

        return pickle.loads(data)
    
def main(args):
    device = "cpu"

    model = get_model(args.workload).to(device)

    train_loader, test_loader = get_data_loaders(
        workload=args.workload,
        rank=args.rank,
        world_size=args.world_size,
        batch_size=args.batch_size,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    client = PSClient(args.ps_host, args.ps_port)

    timer = IterationTimer(
        rank=args.rank,
        arch="parameter_server",
        workload=args.workload,
        world_size=args.world_size,
    )
    for epoch in range(args.epochs):
        timer.set_epoch(epoch)
        model.train()

        epoch_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            timer.start()

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()

            gradients = [p.grad.data for p in model.parameters()]

            avg_gradients = client.exchange_gradients(gradients)

            for param, avg_grad in zip(model.parameters(), avg_gradients):
                param.grad.data = avg_grad

            optimizer.step()

            timer.stop(loss.item())
            epoch_loss += loss.item()

        acc = compute_accuracy(model, test_loader, device)
        summary = timer.epoch_summary(acc)

        if args.rank == 0:
            print(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"loss={epoch_loss/len(train_loader):.4f} | "
                f"acc={acc*100:.2f}% | "
                f"median_iter={summary['median_iter_time_s']*1000:.2f}ms"
            )

    timer.save(f"results/ps_rank{args.rank}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--workload", type=str, default="cnn")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)

    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world_size", type=int, required=True)

    parser.add_argument("--ps_host", type=str, default="127.0.0.1")
    parser.add_argument("--ps_port", type=int, default=30000)

    args = parser.parse_args()

    main(args)