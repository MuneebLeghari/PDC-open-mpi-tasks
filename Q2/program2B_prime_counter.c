/*
 * PDC Assignment - Question 2, Program 2B: Distributed Prime Counter (Bcast + Gather)
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Root reads a and b from the command line and packs them into range[2]; ONE
 * MPI_Bcast sends both to every process. Process r checks
 *     [a + r*chunk, a + (r+1)*chunk - 1]   (upper end clipped to b)
 * where chunk = ceil((b - a + 1) / p). MPI_Gather collects the local counts
 * into counts[p] on root, which prints each count and the total.
 *
 * Build : mpicc -Wall -O2 -o program2B_prime_counter program2B_prime_counter.c
 * Run   : mpirun -np 4 ./program2B_prime_counter 2 100000
 * Known answer: there are 9592 primes <= 100000.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        int rc_ = (call);                                                  \
        if (rc_ != MPI_SUCCESS) {                                          \
            char msg_[MPI_MAX_ERROR_STRING]; int len_ = 0;                 \
            MPI_Error_string(rc_, msg_, &len_);                            \
            fprintf(stderr, "[rank %d] MPI error at %s:%d: %s\n",          \
                    world_rank, __FILE__, __LINE__, msg_);                 \
            MPI_Abort(MPI_COMM_WORLD, rc_);                                \
        }                                                                  \
    } while (0)

#define ROOT 0
static int world_rank = -1;

/* Trial division with the 6k +/- 1 trick: O(sqrt(n)) per number. */
static int is_prime(long n)
{
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0 || n % 3 == 0) return 0;
    for (long d = 5; d * d <= n; d += 6)
        if (n % d == 0 || n % (d + 2) == 0) return 0;
    return 1;
}

/* Parse a whole decimal integer; returns 0 on success. */
static int parse_long(const char *s, long *out)
{
    char *end; errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0') return -1;
    *out = v; return 0;
}

int main(int argc, char *argv[])
{
    int p;
    long range[2] = {0, 0};   /* range[0] = a, range[1] = b (packed for one Bcast) */

    /* MPI_Init: start the MPI runtime. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* MPI_Comm_set_errhandler: return error codes so CHECK() can catch them. */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    /* MPI_Comm_rank / MPI_Comm_size: our rank and the number of processes. */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    /* Only root reads and checks the command-line arguments. */
    if (world_rank == ROOT) {
        if (argc != 3 || parse_long(argv[1], &range[0]) || parse_long(argv[2], &range[1])
            || range[0] > range[1]) {
            fprintf(stderr, "Usage: mpirun -np <p> %s <a> <b>   (integers, a <= b)\n", argv[0]);
            /* MPI_Abort: bad input; stop every process (the others would
             * otherwise wait forever in MPI_Bcast). */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* MPI_Bcast: ONE call sends the packed 2-element array {a, b} from
     * ROOT to every process. */
    CHECK(MPI_Bcast(range, 2, MPI_LONG, ROOT, MPI_COMM_WORLD));

    long a = range[0], b = range[1];
    long total_len = b - a + 1;
    long chunk = (total_len + p - 1) / p;           /* ceiling division */
    long lo = a + (long)world_rank * chunk;         /* a + r*chunk       */
    long hi = a + (long)(world_rank + 1) * chunk - 1;
    if (hi > b) hi = b;                             /* last chunk may be shorter */

    int local_count = 0;
    for (long n = lo; n <= hi; n++) local_count += is_prime(n);

    int *counts = NULL;
    if (world_rank == ROOT) {
        counts = malloc((size_t)p * sizeof(int));
        if (!counts) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* MPI_Gather: each process sends 1 int (local_count); root stores the
     * value from rank r in counts[r]. */
    CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, ROOT, MPI_COMM_WORLD));

    if (world_rank == ROOT) {
        long total = 0;
        printf("Range [%ld, %ld], p = %d, chunk = %ld\n", a, b, p, chunk);
        for (int r = 0; r < p; r++) {
            long rlo = a + (long)r * chunk, rhi = a + (long)(r + 1) * chunk - 1;
            if (rhi > b) rhi = b;
            printf("  Process %d: sub-range [%ld, %ld] -> local prime count = %d\n",
                   r, rlo, rhi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %ld and %ld: %ld\n", a, b, total);
        if (a <= 2 && b == 100000)
            printf("Verification against known pi(100000) = 9592: %s\n",
                   total == 9592 ? "PASS" : "FAIL");
        free(counts);
    }

    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
