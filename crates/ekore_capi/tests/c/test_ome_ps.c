#include <ekore_capi.h>
#include "utils.h"

static int test_lengths(void)
{
    int fail = 0;
    for (size_t order = 0; order <= 2; ++order) {
        fail |= check_len("singlet", ome_ps_A_singlet_result_len(order), 9 * order);
        fail |= check_len("non-singlet", ome_ps_A_non_singlet_result_len(order), 4 * order);
    }
    fail |= check_len("singlet invalid", ome_ps_A_singlet_result_len(3), 0);
    fail |= check_len("non-singlet invalid", ome_ps_A_non_singlet_result_len(3), 0);
    fail |= check_len("singlet overflow", ome_ps_A_singlet_result_len(SIZE_MAX), 0);
    fail |= check_len("non-singlet overflow", ome_ps_A_non_singlet_result_len(SIZE_MAX), 0);
    return fail;
}

static int test_guards(Cache *cache)
{
    ComplexF64 sentinel = {12.0, -34.0};
    ome_ps_A_singlet(2, NULL, 4, 1.5, &sentinel);
    ome_ps_A_non_singlet(2, NULL, 4, 1.5, &sentinel);
    ome_ps_A_singlet(2, cache, 4, 1.5, NULL);
    ome_ps_A_non_singlet(2, cache, 4, 1.5, NULL);
    ome_ps_A_singlet(0, cache, 4, 1.5, &sentinel);
    ome_ps_A_non_singlet(0, cache, 4, 1.5, &sentinel);
    ome_ps_A_singlet(SIZE_MAX, cache, 4, 1.5, &sentinel);
    ome_ps_A_non_singlet(SIZE_MAX, cache, 4, 1.5, &sentinel);
    return check("guards", "untouched", sentinel.re, sentinel.im, 12., -34., 0.);
}

int main(void)
{
    Cache *cache = cache_new(2.0, 0.75);
    int fail = test_lengths() | test_guards(cache);
    /* Elements 18 and 8 guard the ends of the two caller-owned buffers. */
    ComplexF64 s[19], ns[9];
    s[18] = ns[8] = (ComplexF64){42., -7.};
    ome_ps_A_singlet(2, cache, 4, 1.5, s);
    ome_ps_A_non_singlet(2, cache, 4, 1.5, ns);
    fail |= check("singlet", "one-loop heavy-gluon", s[6].re, s[6].im,
                  0.5672844480257856, 0.02256244963738919, 1e-14);
    fail |= check("singlet", "two-loop heavy-light", s[16].re, s[16].im,
                  -3.2595739300114417, 1.8687132176677461, 1e-13);
    fail |= check("non-singlet", "two-loop light-light", ns[4].re, ns[4].im,
                  s[13].re, s[13].im, 0.);
    for (size_t i = 0; i < 8; ++i) {
        if (i != 4)
            fail |= check("non-singlet", "zero entries", ns[i].re, ns[i].im, 0., 0., 0.);
    }
    fail |= check("singlet", "end", s[18].re, s[18].im, 42., -7., 0.);
    fail |= check("non-singlet", "end", ns[8].re, ns[8].im, 42., -7., 0.);
    cache_delete(cache);
    return fail;
}
