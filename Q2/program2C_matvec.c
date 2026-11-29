/*
 * PDC Assignment - Question 2, Program 2C: Matrix-Vector Multiply (Bcast + Scatter + Gather)
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * y = A * x with M = 8, A[i][j] = i + j, x[i] = i + 1.
 * Root sends x to everyone with MPI_Bcast and splits the rows of A with
 * MPI_Scatter (M/p rows each). Each process computes its part of y, and
 * MPI_Gather assembles y on root. Root also computes y serially and
 * compares the two.
 *
 * Build : mpicc -Wall -O2 -o program2C_matvec program2C_matvec.c
 * Run   : mpirun -np 2 ./program2C_matvec
 *         mpirun -np 4 ./program2C_matvec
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

#define M    8
#define ROOT 0
static int world_rank = -1;

int main(int argc, char *argv[])
{
    int p, i, j;
    double A[M * M];          /* row-major M x M matrix (filled on root only) */
    double x[M];              /* input vector (sent to everyone)              */
    double y[M];              /* parallel result (root)                       */
    double y_serial[M];       /* serial reference (root)                      */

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

    if (M % p != 0) {
        if (world_rank == ROOT)
            fprintf(stderr, "Error: M=%d rows cannot be split equally over p=%d processes\n", M, p);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int rows = M / p;                         /* rows per process */
    double *local_A = malloc((size_t)rows * M * sizeof(double));
    double *local_y = malloc((size_t)rows * sizeof(double));
    if (!local_A || !local_y) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

    if (world_rank == ROOT) {
        for (i = 0; i < M; i++) {
            for (j = 0; j < M; j++) A[i * M + j] = i + j;
            x[i] = i + 1;
        }
    }

    /* MPI_Bcast: root sends the whole vector x (M doubles) to every process. */
    CHECK(MPI_Bcast(x, M, MPI_DOUBLE, ROOT, MPI_COMM_WORLD));

    /* MPI_Scatter: root splits A (row-major) into p blocks of rows*M doubles
     * (= 'rows' full rows); block k goes to rank k's local_A. */
    CHECK(MPI_Scatter(A, rows * M, MPI_DOUBLE,
                      local_A, rows * M, MPI_DOUBLE,
                      ROOT, MPI_COMM_WORLD));

    /* Local multiply: local_y[r] = sum_j local_A[r][j] * x[j]. */
    for (i = 0; i < rows; i++) {
        double s = 0.0;
        for (j = 0; j < M; j++) s += local_A[i * M + j] * x[j];
        local_y[i] = s;
    }

    /* MPI_Gather: each process sends its 'rows' results; root puts rank k's
     * block at y[k*rows .. k*rows + rows - 1], in rank order. */
    CHECK(MPI_Gather(local_y, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE, ROOT, MPI_COMM_WORLD));

    if (world_rank == ROOT) {
        int match = 1;
        /* Root prints each process's block from the gathered y, so the lines
         * come out in rank order (stdout from different ranks can interleave). */
        for (int r = 0; r < p; r++) {
            printf("Process %d: computed rows %d..%d -> [", r, r * rows, r * rows + rows - 1);
            for (i = 0; i < rows; i++) printf("%s%.0f", i ? ", " : "", y[r * rows + i]);
            printf("]\n");
        }
        for (i = 0; i < M; i++) {          /* serial reference */
            y_serial[i] = 0.0;
            for (j = 0; j < M; j++) y_serial[i] += A[i * M + j] * x[j];
            if (y_serial[i] != y[i]) match = 0;
        }
        printf("-------------------------------------------\n");
        printf("p = %d, M = %d, rows per process = %d\n", p, M, rows);
        printf("Parallel y = [");
        for (i = 0; i < M; i++) printf("%s%.0f", i ? ", " : "", y[i]);
        printf("]\nSerial   y = [");
        for (i = 0; i < M; i++) printf("%s%.0f", i ? ", " : "", y_serial[i]);
        printf("]\nVerification (parallel == serial): %s\n", match ? "PASS" : "FAIL");
    }

    free(local_A);
    free(local_y);
    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
