/*
 * PDC Assignment - Question 1, Program 1C: Bidirectional (All-to-All) Exchange
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Every process r has local_data[i] = r*10 + i  (i = 0..p-1).
 * Process r sends local_data[j] to process j, for every j != r.
 * Process r stores the integer it gets from process j in recv_buf[j].
 * Expected result: on process j, recv_buf[i] == i*10 + j.
 *
 * DEADLOCK-FREE STRATEGY (only MPI_Send / MPI_Recv):
 *   1. Each process handles its partners in increasing rank order
 *      j = 0, 1, ..., p-1 (skipping itself).
 *   2. Within a pair (r, j) the LOWER rank sends first and then receives;
 *      the HIGHER rank receives first and then sends. So the two partners
 *      never both sit in a blocking MPI_Send waiting for each other.
 *   Why no cycle of waits can form: suppose process a is blocked on partner
 *   b, and b is busy with some other partner c. Because b goes through its
 *   partners in increasing order and has not reached a yet, c < a. Following
 *   a chain of waits, every second process has a strictly smaller rank. A
 *   cycle would bring us back to a and give a < a, which is impossible. So
 *   the exchange always finishes, even if MPI_Send is fully synchronous
 *   (no buffering).
 *
 * Build : mpicc -Wall -O2 -o program1C_alltoall program1C_alltoall.c
 * Run   : mpirun -np 3 ./program1C_alltoall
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

#define TAG_EXCHANGE 300   /* tag for the all-to-all data       */
#define TAG_REPORT   301   /* tag for sending results to rank 0 */
#define TAG_STATUS   302   /* tag for sending PASS/FAIL to 0    */

static int world_rank = -1;

int main(int argc, char *argv[])
{
    int p, i, j;

    /* MPI_Init: start the MPI runtime. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* MPI_Comm_set_errhandler: return error codes so CHECK() can catch them. */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* MPI_Comm_rank: this process's rank r. */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    /* MPI_Comm_size: number of processes p. */
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    int *local_data = malloc((size_t)p * sizeof(int));
    int *recv_buf   = malloc((size_t)p * sizeof(int));
    if (!local_data || !recv_buf) {
        fprintf(stderr, "[rank %d] malloc failed\n", world_rank);
        /* MPI_Abort: kill every process in the job on a fatal local error. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (i = 0; i < p; i++)
        local_data[i] = world_rank * 10 + i;

    /* A process keeps its own element (no message needed). */
    recv_buf[world_rank] = local_data[world_rank];

    /* -------- all-to-all exchange: pairwise, ordered (see header) ------- */
    for (j = 0; j < p; j++) {
        if (j == world_rank) continue;

        if (world_rank < j) {
            /* Lower rank of the pair: SEND first ... */
            /* MPI_Send: give local_data[j] to process j. */
            CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_EXCHANGE, MPI_COMM_WORLD));
            /* ... then RECEIVE. */
            /* MPI_Recv: take j's element meant for us and store it in recv_buf[j]. */
            CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_EXCHANGE, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        } else {
            /* Higher rank of the pair: RECEIVE first ... */
            /* MPI_Recv: matches the lower rank's MPI_Send that was issued first. */
            CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_EXCHANGE, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            /* ... then SEND. */
            /* MPI_Send: the partner is now waiting in MPI_Recv, so this completes. */
            CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_EXCHANGE, MPI_COMM_WORLD));
        }
    }

    /* -------- local verification: recv_buf[i] must equal i*10 + rank ----- */
    int ok = 1;
    for (i = 0; i < p; i++)
        if (recv_buf[i] != i * 10 + world_rank) ok = 0;

    /* -------- ordered printing: rank 0 collects with point-to-point ------
     * stdout from different ranks can interleave. To print in a clean
     * order, ranks 1..p-1 send their recv_buf (and PASS flag) to rank 0,
     * which prints everything. */
    if (world_rank == 0) {
        int *tmp = malloc((size_t)p * sizeof(int));
        int all_ok = ok, src_ok;
        if (!tmp) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        for (int src = 0; src < p; src++) {
            int src_ok_flag;
            if (src == 0) {
                for (i = 0; i < p; i++) tmp[i] = recv_buf[i];
                src_ok_flag = ok;
            } else {
                /* MPI_Recv: get recv_buf[] from process 'src'. */
                CHECK(MPI_Recv(tmp, p, MPI_INT, src, TAG_REPORT, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
                /* MPI_Recv: get that process's verification flag. */
                CHECK(MPI_Recv(&src_ok, 1, MPI_INT, src, TAG_STATUS, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
                src_ok_flag = src_ok;
                all_ok &= src_ok;
            }
            printf("Process %d recv_buf = [", src);
            for (i = 0; i < p; i++) printf("%s%d", i ? ", " : "", tmp[i]);
            printf("]   expected [");
            for (i = 0; i < p; i++) printf("%s%d", i ? ", " : "", i * 10 + src);
            printf("]  -> %s\n", src_ok_flag ? "PASS" : "FAIL");
        }
        printf("Verification (recv_buf[i] == i*10 + j on every process j): %s\n",
               all_ok ? "ALL PASS" : "FAIL");
        free(tmp);
    } else {
        /* MPI_Send: send our recv_buf[] to rank 0 for printing. */
        CHECK(MPI_Send(recv_buf, p, MPI_INT, 0, TAG_REPORT, MPI_COMM_WORLD));
        /* MPI_Send: send our PASS/FAIL flag to rank 0. */
        CHECK(MPI_Send(&ok, 1, MPI_INT, 0, TAG_STATUS, MPI_COMM_WORLD));
    }

    free(local_data);
    free(recv_buf);

    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
