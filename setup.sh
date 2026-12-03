#!/bin/bash
set -euo pipefail

# Exact verified binary sizes (cmix_orig = 158,432 B, S1 = 3,188,314 B) were built
# with Clang 18.1.8, LLD 18.1.8, and UPX 5.3.0 (--ultra-brute). Ubuntu's apt
# upx-ucl produces a slightly larger UPX stub (~1-2 KB), still well below the
# 1% prize threshold.

sudo apt-get update
sudo apt-get install -y upx-ucl make binutils wget unzip

wget -qO llvm.sh https://apt.llvm.org/llvm.sh
chmod +x llvm.sh
sudo ./llvm.sh 18
sudo apt-get install -y lld-18
rm -f llvm.sh
