//! |NLO| |QCD|.

use num::complex::Complex;

use crate::constants::{CA, CF, ZETA2, ZETA3};
use crate::harmonics::cache::{Cache, K, recursive_harmonic_sum};

/// Compute the |NLO| non-singlet positive anomalous dimension.
pub(super) fn gamma_nsp(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let NS = N * N;
    let NT = NS * N;
    let NFO = NT * N;

    let N1 = N + 1.0;
    let N1S = N1 * N1;
    let N1T = N1S * N1;

    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S1h = c.get(K::S1h);
    let S2h = c.get(K::S2h);
    let S3h = c.get(K::S3h);
    let S1ph = recursive_harmonic_sum(c.get(K::S1mh), (N - 1.0) / 2.0, 1, 1);
    let g3 = c.get(K::G3);

    let SLC = -5.0 / 8.0 * ZETA3;
    let SLV = g3 + S1 / N.powu(2) - (ZETA2 / 2.0) * (-2.0 / (1.0 + N) + 2.0 / N + S1ph - S1h);

    let SSCHLP = SLC + SLV;

    #[rustfmt::skip]
    let PNPA = (
        16.0 * S1 * (2.0 * N + 1.0) / (NS * N1S)
        + 16.0 * (2.0 * S1 - 1.0 / (N * N1)) * (S2 - S2h)
        + 64.0 * SSCHLP
        + 24.0 * S2
        - 3.0
        - 8.0 * S3h
        - 8.0 * (3.0 * NT + NS - 1.0) / (NT * N1T)
        - 16.0 * (2.0 * NS + 2.0 * N + 1.0) / (NT * N1T)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSB = (
        S1 * (536.0 / 9.0 + 8.0 * (2.0 * N + 1.0) / (NS * N1S))
        - (16.0 * S1 + 52.0 / 3.0 - 8.0 / (N * N1)) * S2
        - 43.0 / 6.0
        - (151.0 * NFO + 263.0 * NT + 97.0 * NS + 3.0 * N + 9.0) * 4.0 / (9.0 * NT * N1T)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSC = (
        -160.0 / 9.0 * S1
        + 32.0 / 3.0 * S2
        + 4.0 / 3.0
        + 16.0 * (11.0 * NS + 5.0 * N - 3.0) / (9.0 * NS * N1S)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSTL = (-4.0 * S1 + 3.0 + 2.0 / (N * N1)) * (
        2.0 * S2 - 2.0 * ZETA2 - (2.0 * N + 1.0) / (NS * N1S)
    );

    #[rustfmt::skip]
    let result = CF * (
            (CF - CA / 2.0) * PNPA
            + CA * PNSB
            + (1.0 / 2.0) * (nf as f64) * PNSC
        )
        + CF.powi(2) * PNSTL * 4.0;

    -result
}

/// Compute the |NLO| non-singlet negative anomalous dimension.
pub(super) fn gamma_nsm(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let NS = N * N;
    let NT = NS * N;
    let NFO = NT * N;

    let N1 = N + 1.0;
    let N1S = N1 * N1;
    let N1T = N1S * N1;

    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S1h = c.get(K::S1h);
    let S2mh = c.get(K::S2mh);
    let S3mh = c.get(K::S3mh);
    let S1ph = recursive_harmonic_sum(c.get(K::S1mh), (N - 1.0) / 2.0, 1, 1);
    let g3 = c.get(K::G3);

    let SLC = -5.0 / 8.0 * ZETA3;
    let SLV = g3 + S1 / N.powu(2) - (ZETA2 / 2.0) * (-2.0 / (1.0 + N) + 2.0 / N + S1ph - S1h);
    let SSCHLM = SLC - SLV;

    #[rustfmt::skip]
    let PNMA = (
        16.0 * S1 * (2.0 * N + 1.0) / (NS * N1S)
        + 16.0 * (2.0 * S1 - 1.0 / (N * N1)) * (S2 - S2mh)
        + 64.0 * SSCHLM
        + 24.0 * S2
        - 3.0
        - 8.0 * S3mh
        - 8.0 * (3.0 * NT + NS - 1.0) / (NT * N1T)
        + 16.0 * (2.0 * NS + 2.0 * N + 1.0) / (NT * N1T)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSB = (
        S1 * (536.0 / 9.0 + 8.0 * (2.0 * N + 1.0) / (NS * N1S))
        - (16.0 * S1 + 52.0 / 3.0 - 8.0 / (N * N1)) * S2
        - 43.0 / 6.0
        - (151.0 * NFO + 263.0 * NT + 97.0 * NS + 3.0 * N + 9.0) * 4.0 / (9.0 * NT * N1T)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSC = (
        -160.0 / 9.0 * S1
        + 32.0 / 3.0 * S2
        + 4.0 / 3.0
        + 16.0 * (11.0 * NS + 5.0 * N - 3.0) / (9.0 * NS * N1S)
    ) * (-0.5);

    #[rustfmt::skip]
    let PNSTL = (-4.0 * S1 + 3.0 + 2.0 / (N * N1)) * (
        2.0 * S2 - 2.0 * ZETA2 - (2.0 * N + 1.0) / (NS * N1S)
    );

    #[rustfmt::skip]
    let result = CF * (
            (CF - CA / 2.0) * PNMA
            + CA * PNSB
            + (1.0 / 2.0) * (nf as f64) * PNSC
        )
        + CF.powi(2) * PNSTL * 4.0;

    -result
}
