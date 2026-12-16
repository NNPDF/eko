#include "utils.h"
#include <ekore_capi.h>
#include <stdio.h>
#include <stdlib.h>

static int test_lengths(void)
{
    int fail = 0;

    fail |= check_len("ad_ps_gamma_ns_qcd_result_len(0)", ad_ps_gamma_ns_qcd_result_len(0), 0);
    fail |= check_len("ad_ps_gamma_ns_qcd_result_len(1)", ad_ps_gamma_ns_qcd_result_len(1), 1);
    fail |= check_len("ad_ps_gamma_ns_qcd_result_len(2)", ad_ps_gamma_ns_qcd_result_len(2), 2);
    fail |= check_len("ad_ps_gamma_ns_qcd_result_len(3)", ad_ps_gamma_ns_qcd_result_len(3), 3);
    fail |= check_len("ad_ps_gamma_ns_qcd_result_len(4)", ad_ps_gamma_ns_qcd_result_len(4), 0);

    fail |= check_len("ad_ps_gamma_singlet_qcd_result_len(0)", ad_ps_gamma_singlet_qcd_result_len(0), 0);
    fail |= check_len("ad_ps_gamma_singlet_qcd_result_len(1)", ad_ps_gamma_singlet_qcd_result_len(1), 4);
    fail |= check_len("ad_ps_gamma_singlet_qcd_result_len(2)", ad_ps_gamma_singlet_qcd_result_len(2), 8);
    fail |= check_len("ad_ps_gamma_singlet_qcd_result_len(3)", ad_ps_gamma_singlet_qcd_result_len(3), 12);
    fail |= check_len("ad_ps_gamma_singlet_qcd_result_len(4)", ad_ps_gamma_singlet_qcd_result_len(4), 0);

    if (!fail) printf("PASS test_lengths\n");
    return fail;
}

static int test_gamma_ns_qcd(void)
{
    int fail = 0;
    const uint8_t nf = 3;
    Cache *c = cache_new(1.0, 0.0);

    const size_t len2 = ad_ps_gamma_ns_qcd_result_len(2);
    const size_t len3 = ad_ps_gamma_ns_qcd_result_len(3);
    ComplexF64 r2[len2], r3[len3];

    ad_ps_gamma_ns_qcd(2, PID_NSP, c, nf, r2);
    fail |= check("gamma_ns_qcd", "LO [0]", r2[0].re, r2[0].im, 0., 0., 1e-14, 0.);
    for (size_t i = 0; i < len2; i++)
        fail |= check("gamma_ns_qcd", "NLO", r2[i].re, r2[i].im, 0., 0., 2e-6, 0.);

    ad_ps_gamma_ns_qcd(3, PID_NSP, c, nf, r3);
    for (size_t i = 0; i < len3; i++)
        fail |= check("gamma_ns_qcd", "NNLO NSP", r3[i].re, r3[i].im, 0., 0., 2e-4, 0.);

    ad_ps_gamma_ns_qcd(3, PID_NSV, c, nf, r3);
    int any_nonzero = 0;
    for (size_t i = 0; i < len3; i++)
        if (r3[i].re * r3[i].re + r3[i].im * r3[i].im > 1e-12) any_nonzero = 1;
    if (!any_nonzero) {
        fprintf(stderr, "FAIL gamma_ns_qcd [NNLO NSV]: expected a non-trivial NNLO entry\n");
        fail = 1;
    }

    cache_delete(c);
    if (!fail) printf("PASS test_gamma_ns_qcd\n");
    return fail;
}

static int test_gamma_singlet_qcd(void)
{
    int fail = 0;
    const uint8_t nf = 5;
    Cache *c = cache_new(2.0, 0.0);

    const double CF = 4.0 / 3.0;
    const double CA = 3.0;
    const double TR = 1.0 / 2.0;
    const double PI = 3.14159265358979323846;

    const size_t len = ad_ps_gamma_singlet_qcd_result_len(3);
    ComplexF64 g[len];

    ad_ps_gamma_singlet_qcd(3, c, nf, g);

    /* LO */
    fail |= check("gamma_singlet_qcd", "LO qq+gq",
                  g[0 * 4 + 0 * 2 + 0].re + g[0 * 4 + 1 * 2 + 0].re,
                  g[0 * 4 + 0 * 2 + 0].im + g[0 * 4 + 1 * 2 + 0].im,
                  4. * CF / 3., 0., 1e-12, 0.);
    fail |= check("gamma_singlet_qcd", "LO qg+gg",
                  g[0 * 4 + 0 * 2 + 1].re + g[0 * 4 + 1 * 2 + 1].re,
                  g[0 * 4 + 0 * 2 + 1].im + g[0 * 4 + 1 * 2 + 1].im,
                  3. + (double)nf / 3., 0., 1e-12, 0.);

    /* NLO */
    double expected_nlo = 4. * (double)nf *
        (0.574074074 * CF - 2. * CA * (-7. / 18. + 1. / 6. * (5. - PI * PI / 3.))) * TR;
    fail |= check("gamma_singlet_qcd", "NLO",
                  -g[1 * 4 + 0 * 2 + 1].re, -g[1 * 4 + 0 * 2 + 1].im,
                  expected_nlo, 0., 1e-9, 0.);

    /* NNLO */
    fail |= check("gamma_singlet_qcd", "NNLO qg+gg",
                  g[2 * 4 + 0 * 2 + 1].re + g[2 * 4 + 1 * 2 + 1].re,
                  g[2 * 4 + 0 * 2 + 1].im + g[2 * 4 + 1 * 2 + 1].im,
                  9.26335, 0., 0., 7e-4);

    cache_delete(c);
    if (!fail) printf("PASS test_gamma_singlet_qcd\n");
    return fail;
}

static int test_guards(void)
{
    int fail = 0;
    const uint8_t nf = 4;
    const ComplexF64 sentinel = {123.456, -654.321};
    Cache *c = cache_new(1.234, 0.0);

    ComplexF64 r4[4] = {sentinel, sentinel, sentinel, sentinel};
    ad_ps_gamma_ns_qcd(4, PID_NSP, c, nf, r4);
    for (int i = 0; i < 4; i++)
        fail |= check("guards", "ns order_qcd=4 untouched", r4[i].re, r4[i].im, sentinel.re, sentinel.im, 0., 0.);

    ComplexF64 g[16];
    for (int i = 0; i < 16; i++) g[i] = sentinel;
    ad_ps_gamma_singlet_qcd(4, c, nf, g);
    for (int i = 0; i < 16; i++)
        fail |= check("guards", "singlet order_qcd=4 untouched", g[i].re, g[i].im, sentinel.re, sentinel.im, 0., 0.);

    ComplexF64 r2[2] = {sentinel, sentinel};
    ad_ps_gamma_ns_qcd(2, PID_NSM_U, c, nf, r2);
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
