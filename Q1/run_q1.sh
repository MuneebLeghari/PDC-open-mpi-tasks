#!/usr/bin/env bash
# Build and run every Question 1 program; each run's output is saved to outputs/.
# Usage (Linux / WSL with OpenMPI):  bash run_q1.sh
set -e
cd "$(dirname "$0")"
mkdir -p bin outputs
rm -f outputs/1B_compare.txt   # recreated at the end (the script appends to it)
MPIRUN="mpirun --oversubscribe"   # allows -np above the core count (e.g. 6 on a 4-thread laptop)

for f in program1A_chain program1B_v1_blocking program1B_v2_nonblocking program1C_alltoall; do
  mpicc -Wall -O2 -o bin/$f $f.c
done

run () {  # run <outfile> <np> <binary>
  echo "\$ mpirun -np $2 ./$3" | tee outputs/$1
  $MPIRUN -np $2 bin/$3 2>&1 | tee -a outputs/$1
}

run 1A_np4.txt             4 program1A_chain
run 1B_v1_blocking_np4.txt     4 program1B_v1_blocking
run 1B_v1_blocking_np6.txt     6 program1B_v1_blocking
run 1B_v2_nonblocking_np4.txt  4 program1B_v2_nonblocking
run 1B_v2_nonblocking_np6.txt  6 program1B_v2_nonblocking
run 1C_np3.txt             3 program1C_alltoall

# The two 1B versions must print the same lines (MPI may print them in a different order).
for p in 4 6; do
  if diff <(tail -n +2 outputs/1B_v1_blocking_np$p.txt | sort -V) \
          <(tail -n +2 outputs/1B_v2_nonblocking_np$p.txt | sort -V) >/dev/null; then
    echo "p=$p: blocking and non-blocking outputs are IDENTICAL (after sorting lines)" | tee -a outputs/1B_compare.txt
  else
    echo "p=$p: outputs DIFFER" | tee -a outputs/1B_compare.txt
  fi
done
