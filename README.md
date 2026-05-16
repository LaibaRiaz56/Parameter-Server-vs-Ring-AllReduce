# Distributed SGD: Parameter Server vs Ring AllReduce
## Assignment 3 — Complete Runnable Code
### BSCS-13E | Laiba Riaz (464486) | Zaynab Shahid (458224) | Rameen Arshad (461136)

---

## Quick Start

### 1. Install dependencies (run once on every node)
```bash
pip install torch torchvision numpy pandas matplotlib tqdm
```

### 2. Single-machine baseline (run this FIRST)
```bash
python baseline.py --workload logistic
python baseline.py --workload cnn
```

### 3. Ring AllReduce — N=3 cluster
**On Node 0 (192.168.1.10):**
```bash
torchrun --nproc_per_node=1 --nnodes=3 --node_rank=0 \
  --master_addr=192.168.1.10 --master_port=29500 \
  train_ring.py --workload cnn --epochs 10
```
**On Node 1 (192.168.1.11):**
```bash
torchrun --nproc_per_node=1 --nnodes=3 --node_rank=1 \
  --master_addr=192.168.1.10 --master_port=29500 \
  train_ring.py --workload cnn --epochs 10
```
**On Node 2 (192.168.1.12):**
```bash
torchrun --nproc_per_node=1 --nnodes=3 --node_rank=2 \
  --master_addr=192.168.1.10 --master_port=29500 \
  train_ring.py --workload cnn --epochs 10
```

### 4. Parameter Server — N=3 cluster
**On Node 0 — start PS server FIRST:**
```bash
python ps_server.py --host 0.0.0.0 --port 30000 --num_workers 3
```
**On all 3 nodes (in new terminals):**
```bash
python train_ps.py --workload cnn --rank 0 --world_size 3 \
  --ps_host 192.168.1.10 --ps_port 30000 --epochs 10

python train_ps.py --workload cnn --rank 1 --world_size 3 \
  --ps_host 192.168.1.10 --ps_port 30000 --epochs 10

python train_ps.py --workload cnn --rank 2 --world_size 3 \
  --ps_host 192.168.1.10 --ps_port 30000 --epochs 10
```

### 5. Adaptive Switching (C-6 Novel Contribution)
**On Node 0 — start adaptive coordinator + PS server:**
```bash
python adaptive_coordinator.py --host 0.0.0.0 --port 30000 --num_workers 3
```
**On all 3 nodes:**
```bash
python train_adaptive.py --workload cnn --rank 0 --world_size 3 \
  --coordinator_host 192.168.1.10 --coordinator_port 30000 --epochs 10
```

### 6. Failure injection experiments
```bash
python failure_experiments.py --scenario ps_crash
python failure_experiments.py --scenario ring_dropout
python failure_experiments.py --scenario latency_spike
```

### 7. Generate all analysis plots and tables
```bash
python analyze_results.py
```

---

## File Structure
```
dist_sgd/
├── README.md                    # This file
├── models.py                    # Logistic regression + CNN model definitions
├── data_utils.py                # CIFAR-10 loading + dataset sharding
├── baseline.py                  # Single-machine baseline (Person 1)
├── train_ring.py                # Ring AllReduce training (Person 1 & 2)
├── ps_server.py                 # Parameter Server process (Person 1 & 2)
├── train_ps.py                  # PS worker training (Person 1 & 2)
├── adaptive_coordinator.py      # C-6 adaptive switching coordinator (Person 3)
├── train_adaptive.py            # Adaptive worker training (Person 3)
├── failure_experiments.py       # Failure scenario evaluation (Person 2)
├── sensitivity_analysis.py      # Sensitivity experiments (Person 3)
├── analyze_results.py           # All plots + tables + improvement gains
├── metrics.py                   # Timing logger, CSV writer, workload modeler
└── results/                     # Auto-created, stores all CSVs and plots
```