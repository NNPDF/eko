#include "utils.h"
#include <ekore_capi.h>
#include <stdio.h>
#include <stdlib.h>

static int test_lengths(void)
{
    int fail = 0;

    fail |= check_len("ad_ut_gamma_ns_qcd_result_len(0)", ad_ut_gamma_ns_qcd_result_len(0), 0);
    fail |= check_len("ad_ut_gamma_ns_qcd_result_len(1)", ad_ut_gamma_ns_qcd_result_len(1), 1);
    fail |= check_len("ad_ut_gamma_ns_qcd_result_len(2)", ad_ut_gamma_ns_qcd_result_len(2), 2);
    fail |= check_len("ad_ut_gamma_ns_qcd_result_len(3)", ad_ut_gamma_ns_qcd_result_len(3), 3);
    fail |= check_len("ad_ut_gamma_ns_qcd_result_len(4)", ad_ut_gamma_ns_qcd_result_len(4), 0);

    fail |= check_len("ad_ut_gamma_singlet_qcd_result_len(0)", ad_ut_gamma_singlet_qcd_result_len(0), 0);
    fail |= check_len("ad_ut_gamma_singlet_qcd_result_len(1)", ad_ut_gamma_singlet_qcd_result_len(1), 4);
    fail |= check_len("ad_ut_gamma_singlet_qcd_result_len(2)", ad_ut_gamma_singlet_qcd_result_len(2), 8);
    fail |= check_len("ad_ut_gamma_singlet_qcd_result_len(3)", ad_ut_gamma_singlet_qcd_result_len(3), 12);
    fail |= check_len("ad_ut_gamma_singlet_qcd_result_len(4)", ad_ut_gamma_singlet_qcd_result_len(4), 0);

    if (!fail) printf("PASS test_lengths\n");
    return fail;
}

static int test_gamma_ns_qcd(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    Cache *c1 = cache_new(1.0, 0.0);

    const size_t len3 = ad_ut_gamma_ns_qcd_result_len(3);
    ComplexF64 r3[len3], r_nsm[len3];

    /* NSP tower at N = 1 */
    ad_ut_gamma_ns_qcd(3, PID_NSP, c1, nf, r3);
    fail |= check("gamma_ns_qcd", "LO NSP", r3[0].re, r3[0].im, 0., 0., 0., 1e-12);
    fail |= check("gamma_ns_qcd", "NLO NSP", r3[1].re, r3[1].im, 1.278774602, 0., 0., 1e-7);
    fail |= check("gamma_ns_qcd", "NNLO NSP", r3[2].re, r3[2].im, 60.770703587, 0., 0., 1e-7);

    /* NSM tower at N = 1 */
    ad_ut_gamma_ns_qcd(3, PID_NSM, c1, nf, r3);
    fail |= check("gamma_ns_qcd", "LO NSM", r3[0].re, r3[0].im, 0., 0., 0., 1e-12);
    fail |= check("gamma_ns_qcd", "NLO NSM", r3[1].re, r3[1].im, 1.585785642e-06, 0., 0., 1e-7);
    fail |= check("gamma_ns_qcd", "NNLO NSM", r3[2].re, r3[2].im, 0.000593360, 0., 0., 1e-7);

    /* NSV tower at N = 2 (LO and NLO match NSM; NNLO uses gamma_nsv) */
    Cache *c2 = cache_new(2.0, 0.0);
    ad_ut_gamma_ns_qcd(3, PID_NSM, c2, nf, r_nsm);
    ad_ut_gamma_ns_qcd(3, PID_NSV, c2, nf, r3);
    fail |= check("gamma_ns_qcd", "LO NSV", r3[0].re, r3[0].im, r_nsm[0].re, r_nsm[0].im, 0., 1e-12);
    fail |= check("gamma_ns_qcd", "NLO NSV", r3[1].re, r3[1].im, r_nsm[1].re, r_nsm[1].im, 0., 1e-12);
    fail |= check("gamma_ns_qcd", "NNLO NSV", r3[2].re, r3[2].im, 114.338228278, 0., 0., 1e-7);

    cache_delete(c1);
    cache_delete(c2);
    if (!fail) printf("PASS test_gamma_ns_qcd\n");
    return fail;
}

static int test_gamma_singlet_qcd(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    Cache *c = cache_new(2.0, 0.0);

    const size_t len = ad_ut_gamma_singlet_qcd_result_len(3);
    ComplexF64 g[len];

    ad_ut_gamma_singlet_qcd(3, c, nf, g);

    /* LO */
    fail |= check("gamma_singlet_qcd", "LO qg",
                  g[0 * 4 + 1 * 2 + 0].re, g[0 * 4 + 1 * 2 + 0].im,
                  -1.0 / 3.0, 0., 0., 1e-12);
    fail |= check("gamma_singlet_qcd", "LO gg",
                  g[0 * 4 + 1 * 2 + 1].re, g[0 * 4 + 1 * 2 + 1].im,
                  10.0 / 3.0, 0., 0., 1e-12);

    /* NLO */
    fail |= check("gamma_singlet_qcd", "NLO gq",
                  g[1 * 4 + 0 * 2 + 1].re, g[1 * 4 + 0 * 2 + 1].im,
                  -307.172330861, 0., 0., 1e-7);
    fail |= check("gamma_singlet_qcd", "NLO qg",
                  g[1 * 4 + 1 * 2 + 0].re, g[1 * 4 + 1 * 2 + 0].im,
                  4.394040436, 0., 0., 1e-7);
    fail |= check("gamma_singlet_qcd", "NLO gg",
                  g[1 * 4 + 1 * 2 + 1].re, g[1 * 4 + 1 * 2 + 1].im,
                  -43.940429621, 0., 0., 1e-7);

    /* NNLO */
    fail |= check("gamma_singlet_qcd", "NNLO gq",
                  g[2 * 4 + 0 * 2 + 1].re, g[2 * 4 + 0 * 2 + 1].im,
                  2511.568156988, 0., 0., 1e-7);
    fail |= check("gamma_singlet_qcd", "NNLO qg",
                  g[2 * 4 + 1 * 2 + 0].re, g[2 * 4 + 1 * 2 + 0].im,
                  -61.228237020, 0., 0., 1e-7);
    fail |= check("gamma_singlet_qcd", "NNLO gg",
                  g[2 * 4 + 1 * 2 + 1].re, g[2 * 4 + 1 * 2 + 1].im,
                  612.286143736, 0., 0., 1e-7);

    cache_delete(c);
    if (!fail) printf("PASS test_gamma_singlet_qcd\n");
    return fail;
}

static int test_guards(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    const ComplexF64 sentinel = {123.456, -654.321};
    Cache *c = cache_new(1.234, 0.0);

    ComplexF64 r4[4] = {sentinel, sentinel, sentinel, sentinel};
    ad_ut_gamma_ns_qcd(4, PID_NSP, c, nf, r4);
    for (int i = 0; i < 4; i++)
        fail |= check("guards", "ns order_qcd=4 untouched", r4[i].re, r4[i].im, sentinel.re, sentinel.im, 0., 0.);

    ComplexF64 g[16];
    for (int i = 0; i < 16; i++) g[i] = sentinel;
    ad_ut_gamma_singlet_qcd(4, c, nf, g);
    for (int i = 0; i < 16; i++)
        fail |= check("guards", "singlet order_qcd=4 untouched", g[i].re, g[i].im, sentinel.re, sentinel.im, 0., 0.);

    ComplexF64 r2[2] = {sentinel, sentinel};
    ad_ut_gamma_ns_qcd(2, PID_NSM_U, c, nf, r2);
    for (int i = 0; i < 2; i++)
        fail |= check("guards", "unknown mode untouched", r2[i].re, r2[i].im, sentinel.re, sentinel.im, 0., 0.);

    cache_delete(c);
    if (!fail) printf("PASS test_guards\n");
    return fail;
}

int main(void)
{
    int fail = 0;
    fail |= test_lengths();
    fail |= test_gamma_ns_qcd();
    fail |= test_gamma_singlet_qcd();
    fail |= test_guards();
    return fail ? EXIT_FAILURE : EXIT_SUCCESS;
}
