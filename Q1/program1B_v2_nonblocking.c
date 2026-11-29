/*
 * PDC Assignment - Question 1, Program 1B (Version 2): Ring with NON-BLOCKING ops
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Same ring as Version 1, but with MPI_Irecv + MPI_Isend + MPI_Waitall.
 * Why it is safe: MPI_Isend and MPI_Irecv return at once without waiting
 * for a partner, so every process can post both operations before any of
 * them blocks. The only blocking call is MPI_Waitall, and by then every
 * matching receive is already posted, so no cycle of waits can form. No
 * odd/even ordering is needed, and it works for any p, including p = 1.
 *
 * Build : mpicc -Wall -O2 -o program1B_v2_nonblocking program1B_v2_nonblocking.c
 * Run   : mpirun -np 4 ./program1B_v2_nonblocking
 *         mpirun -np 6 ./program1B_v2_nonblocking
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

#define RING_TAG 200

static int world_rank = -1;

int main(int argc, char *argv[])
{
    int p, next, prev, sent, val = -1;
    MPI_Request reqs[2];
    MPI_Status  stats[2];

    /* MPI_Init: start the MPI runtime. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* MPI_Comm_set_errhandler: return error codes so CHECK() can catch them. */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* MPI_Comm_rank: this process's rank. */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    /* MPI_Comm_size: number of processes p in the ring. */
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &p));

    next = (world_rank + 1) % p;
    prev = (world_rank - 1 + p) % p;
    sent = world_rank;

    /* MPI_Irecv: post a non-blocking receive from prev; returns at once.
     * 'val' must not be read until the request completes. */
    CHECK(MPI_Irecv(&val, 1, MPI_INT, prev, RING_TAG, MPI_COMM_WORLD, &reqs[0]));

    /* MPI_Isend: start a non-blocking send of our rank to next; returns at
     * once. 'sent' must not be modified until the request completes. */
    CHECK(MPI_Isend(&sent, 1, MPI_INT, next, RING_TAG, MPI_COMM_WORLD, &reqs[1]));

    /* (Independent computation could overlap with communication here.) */

    /* MPI_Waitall: block until BOTH requests are finished. After this, 'val'
     * holds the received data and 'sent' may be reused. */
    CHECK(MPI_Waitall(2, reqs, stats));

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           world_rank, sent, next, val, prev);

    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
