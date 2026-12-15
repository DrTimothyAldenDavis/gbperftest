//------------------------------------------------------------------------------
// gbperftest/gbperf_ewise: basic performance tests (eWiseAdd, eWiseMult)
//------------------------------------------------------------------------------

// gbperftest, Timothy A. Davis, (c) 2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// usage:
//     ./build/gbperf_ewise m n nvals
//     ./build/gbperf_ewise m n anvals bnvals mnvals

#include "gbperftest.h"

//------------------------------------------------------------------------------
// TEST_METHOD: test a given method
//------------------------------------------------------------------------------

// FIXME: add a METHOD_INIT and METHOD_FINI

#define TEST_METHOD(description)                                            \
{                                                                           \
    for (int gpu = 0 ; gpu <= ngpus ; gpu++)                                \
    {                                                                       \
        GB_Global_hack_set (2, gpu ? 1:2) ;                                 \
        printf ("\n------ testing with gpu: %s\n", gpu ? "yes" : "no ") ;   \
        double best_ac = -1 ;                                               \
        for (int k = 0 ; k < 3 ; k++)                                       \
        {                                                                   \
            int collect = (k > 0) ;     /* skip the first (warm-up) run */  \
            if (collect) gbperf_um_reset (um) ;                             \
            double t = LAGraph_WallClockTime ( ) ;                          \
            METHOD ;                                                        \
            t = LAGraph_WallClockTime ( ) - t ;                             \
            uint64_t cnvals = 0 ;                                           \
            OK (GrB_Matrix_nvals (&cnvals, C)) ;                            \
            printf ("GPU: %20s, %s, cnvals: %lu, trial %d: %g sec, %s\n",   \
                gpu ? "yes" : "no ", description, cnvals, k, t,             \
                collect ? "" : "  (warm-up)") ;                             \
            if (collect)                                                    \
            {                                                               \
                gbperf_um_sample (um) ;                                     \
                if (best_ac < 0 || t < best_ac)                             \
                {                                                           \
                    best_ac = t ;                                           \
                    gbperf_um_keep (um) ;                                   \
                }                                                           \
            }                                                               \
            if (check && k == 0)                                            \
            {                                                               \
                GrB_free (&R [gpu]) ;                                       \
                OK (GxB_Matrix_dup_arena (&R [gpu], C, arena, arena)) ;     \
            }                                                               \
            /* OK (GxB_print (C, 5)) ; */                                   \
            OK (GrB_free (&C)) ;                                            \
        }                                                                   \
        printf ("GPU: %-20s, %s, fastest: %g sec\n", gpu ? "yes" : "no ",   \
            description, best_ac) ;                                         \
        tt [gpu] = best_ac ;                                                \
        if (gpu > 0) gbperf_um_report (um, "description") ;                 \
    }                                                                       \
    if (check)                                                              \
    {                                                                       \
        printf ("Checking result:\n") ;                                     \
        bool ok = false ;                                                   \
        OK (LAGraph_Matrix_IsEqual (&ok, R [0], R [1], NULL)) ;             \
        CHK (ok) ;                                                          \
        printf ("%s, tests pass\n", description) ;                          \
    }                                                                       \
    if (ngpus > 0)                                                          \
    {                                                                       \
        printf ("%-20s, CPU time: %10.4f, GPU time: %10.4f, speedup: %9.2f\n",\
            description,tt [0], tt [1], tt [0] / tt [1]) ;                  \
    }                                                                       \
    OK (GrB_free (&C)) ;                                                    \
    OK (GrB_free (&R [0])) ;                                                \
    OK (GrB_free (&R [1])) ;                                                \
}

//------------------------------------------------------------------------------
// unary mod function for uint64: z = x % 4
//------------------------------------------------------------------------------

void gbperf_mod4 (void *z, const void *x)
{
    uint64_t a = (*((uint64_t *) x)) ;
    (*((uint64_t *) z)) = a % 4 ;
}

#define MOD4_FUNCTION_DEFN                                          \
"void gbperf_mod4 (void *z, const void *x)                      \n" \
"{                                                              \n" \
    "uint64_t a = (*((uint64_t *) x)) ;                         \n" \
    "(*((uint64_t *) z)) = a % 4 ;                              \n" \
"}"

//------------------------------------------------------------------------------
// main test program
//------------------------------------------------------------------------------

int main (int argc, char **argv)
{

    GrB_Matrix A = NULL, B = NULL, M = NULL, C = NULL ;
    GrB_Matrix R [2] = { NULL, NULL } ;
    GrB_UnaryOp Mod4 = NULL ;

    //--------------------------------------------------------------------------
    // initialize LAGraph and GraphBLAS and create the test problem
    //--------------------------------------------------------------------------

    #ifdef GRAPHBLAS_HAS_CUDA
    int ngpus = 1 ;
    #else
    int ngpus = 0 ;
    #endif

    char msg [LAGRAPH_MSG_LEN] ;
    printf ("%s: argc %d\n", __FILE__, argc) ;

    // enable memory tracking
//  GB_Global_malloc_tracking_set (true) ;

    OK (demo_init (0)) ;
    int device = 0 ;
    int arena = GxB_NARENAS + device ; 
    OK (GrB_set (GrB_GLOBAL, arena, GxB_ARENA_DATA)) ;
    OK (GrB_set (GrB_GLOBAL, arena, GxB_ARENA_HEADER)) ;
    OK (GrB_set (GrB_GLOBAL, (int32_t) 0, GxB_BURBLE)) ;

    // enable per-kernel CPU<->GPU unified-memory traffic stats (no-op if the
    // build has no CUPTI, or if UM profiling is unavailable on this device)
    gbperf_um_t um = gbperf_um_create (device) ;

    int64_t m = 50, n = 50, anvals = 100, bnvals = 100, mnvals = 100 ;
    if (argc >= 2) sscanf (argv [1], "%" PRId64, &m) ;
    if (argc >= 3) sscanf (argv [2], "%" PRId64, &n) ;
    if (argc >= 4) sscanf (argv [3], "%" PRId64, &anvals) ;
    if (argc >= 6)
    {
        if (argc >= 5) sscanf (argv [4], "%" PRId64, &bnvals) ;
        if (argc >= 6) sscanf (argv [5], "%" PRId64, &mnvals) ;
    }
    else
    {
        // use the single anvals argument for all 3 matrices
        bnvals = anvals ;
        mnvals = anvals ;
    }

    printf ("Random problem: m %ld, n %ld, anvals %ld "
        "bnvals %ld, mnvals %ld\n", m, n, anvals, bnvals, mnvals) ;

    uint64_t seed = 1 ;
    OK (gbperf_random (&A, m, n, anvals, seed, msg)) ;
    seed += anvals ;
    OK (gbperf_random (&B, m, n, bnvals, seed, msg)) ;
    seed += bnvals ;
    OK (gbperf_random (&M, m, n, mnvals, seed, msg)) ;

    // M = M mod 4
    OK (GxB_UnaryOp_new (&Mod4, (GxB_unary_function) gbperf_mod4,
        GrB_UINT64, GrB_UINT64, "gbperf_mod4", MOD4_FUNCTION_DEFN)) ;
    OK (GrB_apply (M, NULL, NULL, Mod4, M, NULL)) ;
    OK (GrB_free (&Mod4)) ;

    int sparsity = GxB_SPARSE + GxB_HYPERSPARSE ;
    OK (GrB_Matrix_set_INT32 (A, sparsity, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_set_INT32 (B, sparsity, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_set_INT32 (M, sparsity, GxB_SPARSITY_CONTROL)) ;
    #if 0
    {
        OK (GxB_print (A, 3)) ;
        OK (GxB_print (B, 3)) ;
        OK (GxB_print (M, 3)) ;
    }
    #endif
    uint64_t anvals_actual, bnvals_actual, mnvals_actual ;
    OK (GrB_Matrix_nvals (&anvals_actual, A)) ;
    OK (GrB_Matrix_nvals (&bnvals_actual, B)) ;
    OK (GrB_Matrix_nvals (&mnvals_actual, M)) ;
    printf ("nvals (A): %lu\n", anvals_actual) ;
    printf ("nvals (B): %lu\n", bnvals_actual) ;
    printf ("nvals (M): %lu\n", mnvals_actual) ;

    GrB_Type type ;
    OK (GxB_Matrix_type (&type, A)) ;

    bool check = (m <= 100000 && n <= 100000
        && anvals_actual <= 100000000
        && bnvals_actual <= 100000000
        && mnvals_actual <= 100000000) ;
    printf ("check results: %d\n", check) ;
    double tt [8] ;

    //--------------------------------------------------------------------------
    // test eWiseMult, no mask
    //--------------------------------------------------------------------------

    // Using GrB_MINUS_UINT64 operator to test a non-commutative op.

    printf ("\n======================================== eWiseMult, no mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseMult (C, NULL, NULL, GrB_MINUS_UINT64, A, B, NULL)) ;
    TEST_METHOD ("C=A.*B") ;

    //--------------------------------------------------------------------------
    // test eWiseMult, structural mask
    //--------------------------------------------------------------------------

//  OK (GrB_set (GrB_GLOBAL, (int32_t) 1, GxB_BURBLE)) ;
    printf ("\n=========================== eWiseMult, with structural mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseMult (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_S)) ;
    TEST_METHOD ("C=<M,struct>A.*B") ;
//  OK (GrB_set (GrB_GLOBAL, (int32_t) 0, GxB_BURBLE)) ;

    //--------------------------------------------------------------------------
    // test eWiseMult, valued mask
    //--------------------------------------------------------------------------

    // OK (GrB_set (GrB_GLOBAL, (int32_t) 1, GxB_BURBLE)) ;
    printf ("\n============================== eWiseMult, with valued mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseMult (C, M, NULL, GrB_PLUS_UINT64, A, B, NULL)) ;
    TEST_METHOD ("C=<M,value>A.*B") ;

    //--------------------------------------------------------------------------
    // test eWiseMult, complemented structural mask
    //--------------------------------------------------------------------------

    printf ("\n============== eWiseMult, with complemented structural mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseMult (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_SC)) ;
    TEST_METHOD ("C=<!M,struct>A.*B") ;

    //--------------------------------------------------------------------------
    // test eWiseMult, valued complemented mask
    //--------------------------------------------------------------------------

    printf ("\n================== eWiseMult, with valued complemented mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseMult (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_C)) ;
    TEST_METHOD ("C=<!M,value>A.*B") ;

    //--------------------------------------------------------------------------
    // test eWiseAdd, no mask
    //--------------------------------------------------------------------------

    printf ("\n========================================= eWiseAdd, no mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseAdd (C, NULL, NULL, GrB_PLUS_UINT64, A, B, NULL)) ;
    TEST_METHOD ("C=A+B") ;

    //--------------------------------------------------------------------------
    // test eWiseAdd, with mask
    //--------------------------------------------------------------------------

    printf ("\n============================ eWiseAdd, with structural mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseAdd (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_S)) ;
    TEST_METHOD ("C<M,struct>=A+B") ;

    //--------------------------------------------------------------------------
    // test eWiseAdd, with valued mask
    //--------------------------------------------------------------------------

    printf ("\n================================ eWiseAdd, with valued mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseAdd (C, M, NULL, GrB_PLUS_UINT64, A, B, NULL)) ;
    TEST_METHOD ("C<M,value>=A+B") ;

    //--------------------------------------------------------------------------
    // test eWiseAdd, with complemented mask
    //--------------------------------------------------------------------------

    printf ("\n============== eWiseAdd, with complemented structural mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseAdd (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_SC)) ;
    TEST_METHOD ("C<!M,struct>=A+B") ;

    //--------------------------------------------------------------------------
    // test eWiseAdd, with valued complemented mask
    //--------------------------------------------------------------------------

    printf ("\n================== eWiseAdd, with valued complemented mask\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, type, m, n)) ;                              \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_eWiseAdd (C, M, NULL, GrB_PLUS_UINT64, A, B, GrB_DESC_C)) ;
    TEST_METHOD ("C<!M,value>=A+B") ;

    //--------------------------------------------------------------------------
    // test cast matrix
    //--------------------------------------------------------------------------

//  OK (GrB_set (GrB_GLOBAL, (int32_t) 1, GxB_BURBLE)) ;
    printf ("\n================== cast matrix\n") ;
    #undef  METHOD
    #define METHOD                                                          \
        OK (GrB_Matrix_new (&C, GrB_FP64, m, n)) ;                          \
        OK (GrB_Matrix_set_INT32 (C, sparsity, GxB_SPARSITY_CONTROL)) ;     \
        OK (GrB_assign (C, NULL, NULL, A, GrB_ALL, m, GrB_ALL, n, NULL)) ;
    TEST_METHOD ("C=(double)A") ;

    //--------------------------------------------------------------------------
    // finalize the test
    //--------------------------------------------------------------------------

    OK (GrB_free (&A)) ;
    OK (GrB_free (&B)) ;
    OK (GrB_free (&M)) ;
    gbperf_um_destroy (um) ;
    OK (LAGraph_Finalize (msg)) ;
    return (0) ;
}

