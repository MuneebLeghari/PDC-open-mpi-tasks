/*
 * PDC Assignment - Question 1, Program 1A: Point-to-Point Message Chain
 * Name : Muhammad Muneeb Ahmad
 * Roll : 23F-0663
 *
 * Chain:  P0 (x = 42) --> P1 (*2 = 84) --> P2 (+10 = 94) --> P3 (prints 94)
 *
 * Build : mpicc -Wall -O2 -o program1A_chain program1A_chain.c
 * Run   : mpirun -np 4 ./program1A_chain
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Every MPI call is wrapped in CHECK(): on failure the error string is
 * printed with the rank and line number, then the whole job is aborted. */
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

/* One distinct tag per hop so each message can be identified. */
#define TAG_0_TO_1 101
#define TAG_1_TO_2 102
#define TAG_2_TO_3 103

static int world_rank = -1;

int main(int argc, char *argv[])
{
    int size, x;
    MPI_Status status;

    /* MPI_Init: start the MPI runtime. Must come before any other MPI call. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }

    /* MPI_Comm_set_errhandler: make MPI return error codes instead of
     * aborting silently, so CHECK() can report them. */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* MPI_Comm_rank: get this process's id (0..size-1) in MPI_COMM_WORLD. */
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    /* MPI_Comm_size: get the total number of processes in the job. */
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* The program is specified for exactly 4 processes. */
    if (size != 4) {
        if (world_rank == 0)
            fprintf(stderr, "Error: run with exactly 4 processes (mpirun -np 4). Got %d.\n", size);
        /* MPI_Finalize: shut down MPI cleanly before exiting with an error. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (world_rank == 0) {
        x = 42;
        /* MPI_Send: blocking send of 1 int (x) to rank 1 with tag TAG_0_TO_1. */
        CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_0_TO_1, MPI_COMM_WORLD));
        printf("Process 0: initialized x = %d, sent %d to P1\n", x, x);
    }
    else if (world_rank == 1) {
        /* MPI_Recv: blocking receive of 1 int from rank 0 with tag TAG_0_TO_1. */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 0, TAG_0_TO_1, MPI_COMM_WORLD, &status));
        int recvd = x;
        x = x * 2;
        /* MPI_Send: forward the doubled value to rank 2 with tag TAG_1_TO_2. */
        CHECK(MPI_Send(&x, 1, MPI_INT, 2, TAG_1_TO_2, MPI_COMM_WORLD));
        printf("Process 1: received %d from P0, multiplied by 2, sent %d to P2\n", recvd, x);
    }
    else if (world_rank == 2) {
        /* MPI_Recv: blocking receive of 1 int from rank 1 with tag TAG_1_TO_2. */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 1, TAG_1_TO_2, MPI_COMM_WORLD, &status));
        int recvd = x;
        x = x + 10;
        /* MPI_Send: forward the value (+10) to rank 3 with tag TAG_2_TO_3. */
        CHECK(MPI_Send(&x, 1, MPI_INT, 3, TAG_2_TO_3, MPI_COMM_WORLD));
        printf("Process 2: received %d from P1, added 10, sent %d to P3\n", recvd, x);
    }
    else { /* world_rank == 3 */
        /* MPI_Recv: blocking receive of the final value from rank 2, tag TAG_2_TO_3. */
        CHECK(MPI_Recv(&x, 1, MPI_INT, 2, TAG_2_TO_3, MPI_COMM_WORLD, &status));
        printf("Process 3: received %d from P2 (source=%d, tag=%d). FINAL VALUE = %d\n",
               x, status.MPI_SOURCE, status.MPI_TAG, x);
    }

    /* Deadlock-freedom: every MPI_Send has exactly one matching MPI_Recv and
     * the chain is acyclic (0->1->2->3), so each receive is eventually
     * satisfied and no process waits in a cycle. */

    /* MPI_Finalize: release all MPI resources; no MPI calls after this. */
    CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
