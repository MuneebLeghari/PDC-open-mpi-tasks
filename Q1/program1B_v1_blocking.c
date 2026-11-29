/*
 * PDC Assignment - Question 1, Program 1B (Version 1): Ring with BLOCKING sends
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Each process sends its rank to next = (rank+1)%p and receives from
 * prev = (rank-1+p)%p, using only MPI_Send / MPI_Recv.
 *
 * Why the naive version is unsafe: if EVERY process calls MPI_Send first,
 * each send may block until the matching receive is posted (MPI is allowed
 * to use synchronous mode / no buffering). All p processes then wait on each
 * other in a cycle -> deadlock.
 *
 * Fix (odd/even ordering): even ranks SEND then RECEIVE, odd ranks RECEIVE
 * then SEND. Every even sender is matched by an odd receiver, so the cycle is
 * broken.
 * Odd p (e.g. p = 5): rank p-1 and rank 0 are both even, so P(p-1) sends to
 * P0 while P0 is also sending. That is still safe: P0's send to P1 is matched
 * by odd P1, then P0 posts its receive and P(p-1)'s send completes. The wait
 * chain ends at an odd rank, so there is no cycle.
 * p = 1: the process sends to itself. A blocking self-send could hang, so
 * that case uses MPI_Sendrecv.
 *
 * Build : mpicc -Wall -O2 -o program1B_v1_blocking program1B_v1_blocking.c
 * Run   : mpirun -np 4 ./program1B_v1_blocking
 *         mpirun -np 6 ./program1B_v1_blocking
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

    next = (world_rank + 1) % p;       /* neighbour we send to      */
    prev = (world_rank - 1 + p) % p;   /* neighbour we receive from */
    sent = world_rank;                 /* the data is our own rank  */

    if (p == 1) {
        /* MPI_Sendrecv: send and receive in one call (safe self-send). */
        CHECK(MPI_Sendrecv(&sent, 1, MPI_INT, next, RING_TAG,
                           &val,  1, MPI_INT, prev, RING_TAG,
                           MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    }
    else if (world_rank % 2 == 0) {
        /* EVEN rank: send first ... */
        /* MPI_Send: blocking send of our rank to the next process. */
        CHECK(MPI_Send(&sent, 1, MPI_INT, next, RING_TAG, MPI_COMM_WORLD));
        /* ... then receive. */
        /* MPI_Recv: blocking receive of the previous process's rank. */
        CHECK(MPI_Recv(&val, 1, MPI_INT, prev, RING_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    }
    else {
        /* ODD rank: receive first ... */
        /* MPI_Recv: blocking receive from prev (matches an even sender). */
        CHECK(MPI_Recv(&val, 1, MPI_INT, prev, RING_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        /* ... then send. */
        /* MPI_Send: blocking send of our rank to next (an even receiver,
         * which has already finished its own send). */
        CHECK(MPI_Send(&sent, 1, MPI_INT, next, RING_TAG, MPI_COMM_WORLD));
    }

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           world_rank, sent, next, val, prev);

    /* MPI_Finalize: shut down MPI. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
