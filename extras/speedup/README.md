# Speeding up the EKO computation (notes, smallx-dev)

These notes document where the time of an EKO computation goes, the kernel memoisation implemented on this branch
(opt-in, `EKO_SHARED_KERNEL=1`), and further possible speed-ups. All measurements refer to the 196-point x grid
used by `evolven3fit`, NNLO FONLL-C theory cards with `ModEv: EXA` (iterate-exact, 60 steps), single core on a
batch node, with and without NLL small-x resummation (`smallx_res = 1`, HELLN through `eko.hell`).

## Where the time goes

`Operator.run_op_integration` computes, for each output grid point x_k (196) and each interpolation basis function
j (196), one adaptive `scipy.integrate.quad` per sector element (7 labels for an evolution operator in VFNS, 11 for a
matching operator). Every call of the integrand evaluates the full evolution (or matching) kernel at the Mellin point
N(u), although

* the Mellin path N(u) depends only on (u, x_k, singlet or not) (`mellin.Path`),
* the kernel depends only on N and the sector element,
* only the factor p_j(N) (`QuadKerBase.integrand(areas)`) depends on the basis function.

Measured on one 49000001-like segment (`EKO_SHARED_KERNEL` unset), for three output points:

| operator, nf | x_k | integrals | kernel evaluations | hardest single integral | total / hardest | integrals at `limit=100` | time (resummed / FO) |
|---|---|---|---|---|---|---|---|
| evolution, 4 | 1.8e-7 | 1372 | 1.30 M | 4179 | 311 | 168 | 1101 s / 894 s |
| evolution, 4 | 0.21 | 1372 | 50 k | 147 | 343 | 0 | 10.5 s / 6.3 s |
| evolution, 4 | 0.87 | 1372 | 31 k | 63 | 493 | 0 | 2.1 s / 1.0 s |
| evolution, 5 | 1.8e-7 | 1372 | 1.27 M | 4179 | 304 | 171 | 201 s / 125 s |
| matching, 4 | 1.8e-7 | 2156 | 1.46 M | 4179 | 349 | 89 | 1320 s / 1289 s |
| matching, 4 | 0.21 | 2156 | 194 k | 1365 | 142 | 0 | 23.5 s / 16.5 s |

* The cost is dominated by small output x (minutes per point against seconds at large x).
* The heavy-quark matching operator costs as much as an evolution segment.
* With the HELLN speed-ups (Horner evaluation of the Mellin series, per-N cache of the alpha_s-node values, see
  `extras/hell`) the resummation adds only 20-60% at 60 iterations: it is no longer the bottleneck.
* About 12% of the small-x integrals hit the 100-subinterval limit without converging (`epsabs = 1e-12` cannot be met
  for entries that are numerically ~0); they use ~55% of all kernel evaluations.

## Implemented: kernel memoisation (`EKO_SHARED_KERNEL=1`)

`Operator.run_op_integration_shared` keeps exactly the default integrals (one `quad` per basis function and sector
element, same interval, tolerances and limit) and caches the kernel element at each quadrature point u for the
current output point and sector element. The basis-function factor is computed per call (cheap), the kernel only on
a cache miss, and, as in the default integrand, not at all where the basis-function factor vanishes. The matching
kernel was moved, unchanged, out of `quad_ker_ome` into `ome_ker` so that it can be evaluated without a basis
function (`kernel_ome`); the evolution kernel uses the existing `quad_ker_qcd` / `quad_ker_qed` (`kernel_ad`). The
kernels are compiled in the parent before the worker pool forks (`warmup_shared`).

Validation (full slice of 3 target scales, nf=5, including the Q0 -> m_b segment and the m_b matching, compared with
the same slice computed with the default path):

| theory | default | memoised | speed-up | max relative difference (operator / evolved g, Sigma, V) |
|---|---|---|---|---|
| NNLO (no resummation) | 12.4 h | 3.4 h | 3.7x | 6e-12 / 6e-12 |
| NNLO+NLLx (HELLN) | 9.4 h | 4.6 h | 2.0x | 0 / 0 (bit-identical) |

On the three test points: 19-21x (evolution, nf=4, x=1.8e-7), 26-38x (matching, x=1.8e-7), 2-8x elsewhere; the number
of integrand evaluations is identical to the default path in every case (QUADPACK takes the same steps). The median
kernel reuse factor per output point is 22-29 (min 7). What remains is mostly Python call overhead (~35 us per
integrand call).

## Tried and discarded: one vector integral per output point (`scipy.integrate.quad_vec`)

Integrating all basis functions at once with `quad_vec` evaluates the kernel once per u, but its error control acts on
a norm of the whole vector. With `norm="max"` small entries are only held to ~1e-6 of the row maximum; with a
per-component scaled norm (weights from a coarse pilot integral) the integral does not converge at the smallest output
points (x = 1e-9: every sector element hit `limit=1000`, ~6-7 min each before falling back), because it then demands
accuracies on tiny entries that the oscillatory integrand does not allow in double precision (the default per-entry
`quad` does not reach them either: it silently stops at its limit). `quad_vec` also has no Wynn extrapolation, so
results differ from QAGS at the tolerance level. Not recommended without a carefully designed per-entry floor.

## Further speed-ups (suggested, in order of expected gain / effort)

1. **Compiled memoised integrand.** The remaining cost is the Python layer: `quad` calls a Python function that calls
   two numba dispatchers and a dict lookup (~35 us per call, ~1.3 M calls per small-x output point). Options:
   a numba `cfunc` passed as `scipy.LowLevelCallable` with the kernel cache in a numba typed dict (global state per
   output point / label, reset between labels), or a small C/numba implementation of QAGS that calls the kernel
   directly. Expected: another 5-20x on the small-x points. Keep the default integrals so that results stay identical.
2. **Share the kernel across sector elements.** The 4 singlet labels (and the 2x2/3x3 matching blocks) each recompute
   the full singlet matrix and select one element. Caching the whole matrix per u (key: u, sector) instead of one
   element serves all labels of the sector: up to 4x fewer singlet kernel evaluations (and 9x for the 3x3 singlet
   matching block).
3. **Do not recompute shared segments.** Each target scale is evolved from the threshold through its own recipe; when
   the scales are split over many processes (e.g. one batch job per few scales) the common segments (Q0 -> m_b, the
   matching at m_b, the backward segments below Q0) are recomputed in every process. Computing the shared parts once
   (e.g. `eko.runner.managed.solve` on the full mu grid in one process with many cores, or caching `parts` on disk and
   reusing them across processes) removes a sizeable fraction (20-40% for 3 scales per process).
4. **Integrals at the subdivision limit.** For the ~12% of small-x integrals that never converge, a slightly larger
   `epsabs` (relative to the size of the operator row, e.g. 1e-10 x max|row|) would stop them early: ~2x at small x,
   but it changes the results at the 1e-10 level and has to be validated (operators and evolved PDFs, valence/T3 at
   small x in particular).
5. **Matching operators.** The OMEs at NNLO/N3LO need many harmonic sums per N; caching the harmonic-sum vector per N
   (they are shared by all elements and, for the same N, by evolution and matching) would cut the matching cost
   further. With resummation the backward-exact inverse of the 3x3 matrix is recomputed per element: compute it once
   per N (follows from item 2).
6. **Iterations.** `ev_op_iterations` scales the iterate-exact kernels linearly (60 -> 240 is 4x). At NNLO with HELLN
   60 steps were enough in a single-point check (4e-5 relative on the gg entry between 60 and 240): a systematic check
   would allow a documented default for resummed evolution.
7. **Upstream the HELLN speed-ups.** The Horner evaluation and the per-N node cache (see `extras/hell`) give 5.8x on the
   resummed kernel with identical results; they belong in HELLN itself.
8. **Job layout.** On a batch system single-core jobs are scheduled much faster than multi-core ones, but they repeat
   the shared segments (item 3) and the numba compilation (~10-30 min per job with a fresh cache). A pre-built cache
   per configuration, or fewer jobs with more scales each once item 1 is in, balances the two.

## Notes

* `EKO_SHARED_KERNEL` is read at run time (process environment), like the HELL wiring; the default path is unchanged.
* Editing `quad_ker.py` invalidates numba's on-disk cache; with HELL the first recompilation must happen in a process
  where the bridge is configured (see `eko.hell`): use a dedicated `NUMBA_CACHE_DIR`.
* Tools used for the measurements (in the analysis workspace, not in eko): a script counting `quad` evaluations per
  integral for selected output points, and an EKO-vs-EKO comparison (operators and PDFs evolved from NNPDF4.0).
