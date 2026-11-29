#!/usr/bin/env bash
# Build and run every Question 2 program; each run's output is saved to outputs/.
# Usage (Linux / WSL with OpenMPI):  bash run_q2.sh
set -e
cd "$(dirname "$0")"
mkdir -p bin outputs
MPIRUN="mpirun --oversubscribe"

for f in program2A_scatter_reduce program2B_prime_counter program2C_matvec; do
  mpicc -Wall -O2 -o bin/$f $f.c
done

run () {  # run <outfile> <np> <binary> [args...]
  out=$1; np=$2; bin=$3; shift 3
  echo "\$ mpirun -np $np ./$bin $*" | tee outputs/$out
  $MPIRUN -np $np bin/$bin "$@" 2>&1 | tee -a outputs/$out
}

run 2A_np1.txt 1 program2A_scatter_reduce
run 2A_np2.txt 2 program2A_scatter_reduce
run 2A_np4.txt 4 program2A_scatter_reduce
run 2B_np4.txt 4 program2B_prime_counter 2 100000
run 2C_np2.txt 2 program2C_matvec
run 2C_np4.txt 4 program2C_matvec
