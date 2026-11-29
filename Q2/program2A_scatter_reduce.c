/*
 * PDC Assignment - Question 2, Program 2A: Parallel Array Sum (Scatter + Reduce)
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Root builds arr[i] = i + 1 for i = 0..N-1 (N = 1,000,000). MPI_Scatter
 * gives each process an equal chunk, each process sums its chunk, and
 * MPI_Reduce(MPI_SUM) adds the partial sums at root. Root checks the total
 * against N*(N+1)/2 and prints PASS/FAIL plus the MPI_Wtime elapsed time.
 *
 * Build : mpicc -Wall -O2 -o program2A_scatter_reduce program2A_scatter_reduce.c
 * Run   : mpirun -np 1 ./program2A_scatter_reduce
 *         mpirun -np 2 ./program2A_scatter_reduce
 *         mpirun -np 4 ./program2A_scatter_reduce
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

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

#define N    1000000
#define ROOT 0

static int world_rank = -1;

int main(int argc, char *argv[])
{
    int p;
    int *arr = NULL;           /* full array, root only        */
    int *chunk = NULL;         /* this process's piece          */
    long long local_sum = 0, global_sum = 0;
    double t_start, t_end;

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

    /* MPI_Scatter needs equal chunks, so N must divide evenly by p. */
    if (N % p != 0) {
        if (world_rank == ROOT)
            fprintf(stderr, "Error: N=%d is not divisible by p=%d\n", N, p);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int chunk_size = N / p;

    /* Root allocates and fills the full array (outside the timed region). */
    if (world_rank == ROOT) {
        arr = malloc((size_t)N * sizeof(int));
        if (!arr) { fprintf(stderr, "root: malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int i = 0; i < N; i++) arr[i] = i + 1;
    }
    chunk = malloc((size_t)chunk_size * sizeof(int));
    if (!chunk) { fprintf(stderr, "[rank %d] malloc failed\n", world_rank); MPI_Abort(MPI_COMM_WORLD, 1); }

    /* MPI_Barrier: line up all processes so the timer starts together. */
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* MPI_Wtime: wall-clock time in seconds; start of the parallel section. */
    t_start = MPI_Wtime();

    /* MPI_Scatter: root splits arr into p blocks of chunk_size ints;
     * block k goes to rank k's 'chunk' (root keeps block 0). */
    CHECK(MPI_Scatter(arr, chunk_size, MPI_INT,
                      chunk, chunk_size, MPI_INT,
                      ROOT, MPI_COMM_WORLD));

    /* Local computation: sum this chunk. 64-bit because the total
     * (5.0e11) does not fit in a 32-bit int. */
    for (int i = 0; i < chunk_size; i++) local_sum += chunk[i];

    /* MPI_Reduce: add all local_sum values with MPI_SUM; the result
     * arrives in global_sum on ROOT only. */
    CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG,
                     MPI_SUM, ROOT, MPI_COMM_WORLD));

    /* MPI_Wtime: end of the parallel section (root's reduce is complete). */
    t_end = MPI_Wtime();

    /* Display only (outside the timed region): MPI_Gather brings every local
     * sum to root, so root can print them in rank order. The answer itself
     * comes from MPI_Reduce above. */
    long long *all_local = NULL;
    if (world_rank == ROOT) {
        all_local = malloc((size_t)p * sizeof(long long));
        if (!all_local) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* MPI_Gather: one long long per process into all_local[] on root. */
    CHECK(MPI_Gather(&local_sum, 1, MPI_LONG_LONG, all_local, 1, MPI_LONG_LONG,
                     ROOT, MPI_COMM_WORLD));

    if (world_rank == ROOT) {
        long long expected = (long long)N * (N + 1) / 2;
        for (int r = 0; r < p; r++)
            printf("Process %d: chunk [%d .. %d], local sum = %lld\n",
                   r, r * chunk_size + 1, (r + 1) * chunk_size, all_local[r]);
        free(all_local);
        printf("----------------------------------------------\n");
        printf("p = %d, N = %d, chunk size = %d\n", p, N, chunk_size);
        printf("Global sum (MPI_Reduce) = %lld\n", global_sum);
        printf("Expected N*(N+1)/2      = %lld\n", expected);
        printf("Verification: %s\n", global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed parallel time (Scatter+compute+Reduce) = %.6f s\n", t_end - t_start);
        free(arr);
    }
    free(chunk);

    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
