# Speeding up the EKO computation

Notes on where the time of an EKO computation goes and on what is done about it. All items below are active by default;
`EKO_SHARED_KERNEL=0` goes back to one `scipy.integrate.quad` call per integral (item 1).

Setup of all measurements: 196-point x grid of `evolven3fit`, NNLO, `iterate-exact` with 60 steps, with and without NLL
small-x resummation (`smallx_res = 1`, HELLN through `eko.hell`), Intel Core Ultra 7 265. JIT compilation is *not*
included: it takes minutes with a cold numba cache, i.e. more than the computation itself, so always time a second call.

## What is done

1. **Shared-kernel integration** (`eko/evolution_operator/shared.py`, `EKO_SHARED_KERNEL`). Originally each output
   point needed one `scipy.integrate.quad` per basis function and sector element, each recomputing the kernel at every
   quadrature point. But the kernel does not depend on the basis function, and QAGS only samples the Kronrod nodes of
   intervals obtained by bisection. So the intervals are kept in a tree, and on each of them
   - the kernel is computed once for all elements it provides (4 for the singlet, 9 for the singlet matching);
   - the basis function factor is computed once for all sector elements, and its exponentials once for all basis
     functions.

   QAGS itself is ported to numba, operation by operation, so the integrals are the same: with the same kernels the
   results are bit-identical to the ones of `EKO_SHARED_KERNEL=0` in all cases checked (values and error estimates).
2. **`singlet.eko_iterate`**: 2x2 algebra without allocations, 21 -> 6 us for 60 steps. Equal up to rounding (2e-14).
3. **HELLN shim** (`extras/hell/hell_shim.cc`, to be rebuilt): the tables are evaluated with the Horner scheme and the
   values on the alpha_s nodes are kept until N changes. Checked against exact rational arithmetic: same accuracy as
   HELLN itself. The resummed kernel used to be 6 times slower than the fixed-order one, now the overhead is ~10%.
   It applies to the default damping (2,4); otherwise HELLN is called as before.
4. **`runner.operators._dot4`**: BLAS instead of `einsum`, 10.6 s -> 0.9 s per product (three per join).

## Timings

Seconds per output point, single core. "before" is the branch `smallx`, "memoised" the first version of the
shared kernels (a python dictionary of kernel values per sector element).

| operator | x | before | memoised | now |
|---|---|---|---|---|
| evolution nf=4, NNLO | 1e-9 | 30.8 | 10.1 | 0.70 |
| | 1.8e-7 | 25.4 | 7.6 | 0.61 |
| | 5.1e-3 | 6.8 | 2.4 | 0.34 |
| | 0.23 | 1.05 | 0.19 | 0.009 |
| evolution nf=4, NNLO+NLLx | 1e-9 | 201 | 18.8 | 0.77 |
| | 1.8e-7 | 98 | 14.1 | 0.71 |
| | 5.1e-3 | 26.6 | 4.7 | 0.38 |
| | 0.23 | 5.4 | 0.28 | 0.010 |
| matching nf=4, NNLO | 1e-9 | 24.5 | 8.7 | 0.55 |
| | 1.8e-7 | 21.2 | 8.0 | 0.51 |
| | 5.1e-3 | 8.5 | 2.8 | 0.25 |

Full `eko.solve` from 1.65 GeV (nf=4) to 4.92 GeV (nf=4) and 100 GeV (nf=5), 18 cores:

| theory | before | now with `EKO_SHARED_KERNEL=0` | memoised | now |
|---|---|---|---|---|
| NNLO | 303 s | 228 s | 139 s | 15.7 s |
| NNLO+NLLx | 1597 s | 311 s | 196 s | 16.4 s |

The compilation with a cold cache takes about 6 minutes, 10% more than before: for a single computation it dominates.

The operators agree within 5e-9 of the largest entry of each column (2e-11 without resummation), toy PDFs evolved with
them within 4e-11.

## Possible next steps

- The three non-singlet kernels and the singlet one recompute the same harmonic sums; sharing them needs a change of
  the `ekore` interface.
- At small x 12-16% of the evolution integrals and 4-6% of the matching ones stop at the limit of 100 subdivisions
  without converging (none at x = 5e-3). The basis functions are expanded in powers of ln(x), which is likely to lose
  digits on narrow areas far from x=1; expanding around the area edge would be worth a try. This changes the results at
  the level of the integration error, so it has to be validated separately.
- When the target scales are split over several jobs the common segments are recomputed in each of them. With the
  timings above a single job for all scales is probably preferable.

## Notes

- numba does not notice changes in functions called from other files: after updating the code remove the cached files
  (`src/**/__pycache__/*.nb?`, or use a new `NUMBA_CACHE_DIR`).
- HELLN calls `exit()` for alpha_s outside its tables. Before, the pool then waited forever; now this usually happens
  already in the parent process, which is terminated.
- `extras/hell/check_shim.sh` compares the shim with HELLN: run it after updating either of them.
