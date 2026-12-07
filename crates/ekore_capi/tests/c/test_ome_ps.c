#include <ekore_capi.h>
#include <math.h>
#include "utils.h"

static int test_tower(const char *name, size_t entries, Cache *cache, ComplexF64 *result,
                      size_t (*result_len)(size_t),
                      void (*write_tower)(size_t, Cache *, uint8_t, double, ComplexF64 *))
{
    int fail = 0;
    for (size_t order = 0; order <= 2; ++order)
        fail |= check_len(name, result_len(order), entries * order);
    fail |= check_len(name, result_len(3), 0);
    fail |= check_len(name, result_len(SIZE_MAX), 0);

    ComplexF64 guard = {12., -34.};
    write_tower(2, NULL, 4, 1.5, &guard);
    write_tower(2, cache, 4, 1.5, NULL);
    write_tower(0, cache, 4, 1.5, &guard);
    write_tower(3, cache, 4, 1.5, &guard);
    write_tower(SIZE_MAX, cache, 4, 1.5, &guard);
    fail |= check(name, "untouched", guard.re, guard.im, 12., -34., 0.);

    size_t end = 2 * entries;
    for (size_t i = 0; i < end; ++i)
        result[i] = (ComplexF64){NAN, NAN};
    result[end] = (ComplexF64){42., -7.};
    write_tower(2, cache, 4, 1.5, result);
    for (size_t i = 0; i < end; ++i)
        fail |= check_val(name, isfinite(result[i].re) && isfinite(result[i].im), 1);
    return fail | check(name, "end", result[end].re, result[end].im, 42., -7., 0.);
}

int main(void)
{
    Cache *cache = cache_new(2., 0.75);
    ComplexF64 s[19], ns[9];  /* Two matrices and an end guard. */
    int fail = test_tower("singlet", 9, cache, s,
                          ome_ps_A_singlet_result_len, ome_ps_A_singlet);
    fail |= test_tower("non-singlet", 4, cache, ns,
                       ome_ps_A_non_singlet_result_len, ome_ps_A_non_singlet);
    fail |= check("singlet", "one-loop heavy-gluon", s[6].re, s[6].im,
                  0.5672844480257856, 0.02256244963738919, 1e-14);
    fail |= check("singlet", "two-loop heavy-light", s[16].re, s[16].im,
                  -3.2595739300114417, 1.8687132176677461, 1e-13);
    for (size_t i = 0; i < 8; ++i) {
        ComplexF64 expected = i == 4 ? s[13] : (ComplexF64){0., 0.};
        fail |= check("non-singlet", "two-loop light-light only",
                      ns[i].re, ns[i].im, expected.re, expected.im, 0.);
    }
    cache_delete(cache);
    return fail;
}
