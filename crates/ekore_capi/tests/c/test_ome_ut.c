#include "utils.h"
#include <ekore_capi.h>
#include <stdio.h>
#include <stdlib.h>

static int test_lengths(void)
{
    int fail = 0;

    fail |= check_len("ome_ut_A_singlet_result_len(0)", ome_ut_A_singlet_result_len(0), 0);
    fail |= check_len("ome_ut_A_singlet_result_len(1)", ome_ut_A_singlet_result_len(1), 9);
    fail |= check_len("ome_ut_A_singlet_result_len(2)", ome_ut_A_singlet_result_len(2), 0);

    fail |= check_len("ome_ut_A_non_singlet_result_len(0)", ome_ut_A_non_singlet_result_len(0), 0);
    fail |= check_len("ome_ut_A_non_singlet_result_len(1)", ome_ut_A_non_singlet_result_len(1), 4);
    fail |= check_len("ome_ut_A_non_singlet_result_len(2)", ome_ut_A_non_singlet_result_len(2), 0);

    if (!fail) printf("PASS test_lengths\n");
    return fail;
}

static int test_a_non_singlet(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    const double L = 1.0;
    Cache *c = cache_new(1.0, 1.0);

    const size_t len = ome_ut_A_non_singlet_result_len(1);
    ComplexF64 a[len];

    ome_ut_A_non_singlet(1, c, nf, L, a);

    for (size_t k = 0; k < len; k++)
        fail |= check("a_non_singlet", "NLO", a[k].re, a[k].im, 0., 0., 0., 1e-14);

    cache_delete(c);
    if (!fail) printf("PASS test_a_non_singlet\n");
    return fail;
}

static int test_a_singlet(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    const double L = 1.0;
    Cache *c = cache_new(1.0, 1.0);

    const size_t len = ome_ut_A_singlet_result_len(1);
    ComplexF64 a[len];

    ome_ut_A_singlet(1, c, nf, L, a);

    /* NLO: only [0][0] (index 0) and [2][0] (index 6) are non-zero */
    fail |= check("a_singlet", "NLO [0][0] (A_gg)", a[0].re, a[0].im, -2.0 / 3.0, 0., 0., 1e-12);
    fail |= check("a_singlet", "NLO [2][0] (A_hg)", a[6].re, a[6].im, -752.0 / 75.0, 112.0 / 25.0, 0., 1e-12);
    for (int k = 0; k < 9; k++) {
        if (k == 0 || k == 6) continue;
        fail |= check("a_singlet", "NLO zero slot", a[k].re, a[k].im, 0., 0., 0., 1e-14);
    }

    cache_delete(c);
    if (!fail) printf("PASS test_a_singlet\n");
    return fail;
}

static int test_guards(void)
{
    int fail = 0;
    const uint8_t nf = 4;
    const double L = 0.0;
    const ComplexF64 sentinel = {123.456, -654.321};
    Cache *c = cache_new(1.234, 0.0);

    ComplexF64 a_s[9];
    for (int i = 0; i < 9; i++) a_s[i] = sentinel;
    ome_ut_A_singlet(2, c, nf, L, a_s);
    for (int i = 0; i < 9; i++)
        fail |= check("guards", "A_singlet order2 untouched", a_s[i].re, a_s[i].im, sentinel.re, sentinel.im, 0., 0.);

    ComplexF64 a_ns[4] = {sentinel, sentinel, sentinel, sentinel};
    ome_ut_A_non_singlet(2, c, nf, L, a_ns);
    for (int i = 0; i < 4; i++)
        fail |= check("guards", "A_non_singlet order2 untouched", a_ns[i].re, a_ns[i].im, sentinel.re, sentinel.im, 0., 0.);

    cache_delete(c);
    if (!fail) printf("PASS test_guards\n");
    return fail;
}

int main(void)
{
    int fail = 0;
    fail |= test_lengths();
    fail |= test_a_non_singlet();
    fail |= test_a_singlet();
    fail |= test_guards();
    return fail ? EXIT_FAILURE : EXIT_SUCCESS;
}
