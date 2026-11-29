# PDC-open-mpi-tasks: PDC Assignment 4

**Programming Using the Message-Passing Paradigm (Chapter 6)**
Muhammad Muneeb Ahmad | Roll No. 23F-0663

| Folder | Contents |
|---|---|
| [`Q1/`](Q1/) | Q1: point-to-point MPI in C: 1A message chain, 1B ring (blocking with odd/even ordering, and non-blocking), 1C deadlock-free all-to-all |
| [`Q2/`](Q2/) | Q2: MPI collectives in C: 2A Scatter+Reduce array sum, 2B Bcast+Gather prime counter, 2C Bcast+Scatter+Gather matrix-vector multiply |
| [`PDC-A4-23F-0663/`](PDC-A4-23F-0663/) | Q3: Parallel Performance Analyzer (Monte-Carlo π, Python multiprocessing): timings, metrics, plots, analysis |
| [`Report_23F-0663.pdf`](Report_23F-0663.pdf) | Full submission report: code, output screenshots, results and analysis |
| [`tools/`](tools/) | Scripts that render the output screenshots and build the PDF report |

Each `Q*/` folder contains the C sources, a `run_q*.sh` script that compiles and runs every
program, the captured program output (`outputs/`) and screenshots (`screenshots/`).

## How to run

**Q1 / Q2** (Linux or WSL with OpenMPI):

```
sudo apt install build-essential openmpi-bin libopenmpi-dev
bash Q1/run_q1.sh
bash Q2/run_q2.sh
```

**Q3** (Python 3.10+):

```
cd PDC-A4-23F-0663
pip install -r requirements.txt
python src/main.py
```

## Verified results

| Program | Result |
|---|---|
| 1A | 42 → 84 → 94, printed by P3 |
| 1B | Blocking and non-blocking rings give identical output for p = 4 and p = 6 |
| 1C | recv_buf[i] = i·10 + j on every process j (p = 3): ALL PASS |
| 2A | Sum = 500000500000 = N(N+1)/2: PASS for p = 1, 2, 4 |
| 2B | 9592 primes in [2, 100000] (matches π(100000)) |
| 2C | y = [168, 204, 240, 276, 312, 348, 384, 420], same as the serial result for p = 2, 4 |
| Q3 | Best speedup 1.66× at p = 4, n = 10⁸ on a 2-core / 4-thread i5-7300U (see Q3 README) |

Environment: Intel Core i5-7300U (2C/4T), 8 GB RAM, Windows 10 Pro; the MPI programs run under OpenMPI on Ubuntu (WSL2).
