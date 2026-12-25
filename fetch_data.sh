#!/usr/bin/env bash
# MNIST, fetched through torchvision into ./data (about 11 MB).
set -e
python3 - <<'PY'
from torchvision.datasets import MNIST
MNIST(root="./data", train=True, download=True)
MNIST(root="./data", train=False, download=True)
print("MNIST ready in ./data")
PY
