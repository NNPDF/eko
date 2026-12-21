//! |NLO| |QCD|.

use num::complex::Complex;

use crate::constants::{CA, CF, ZETA2, ZETA3};
use crate::harmonics::cache::{Cache, K, recursive_harmonic_sum};

/// Compute the |NLO| singlet-like non-singlet anomalous dimension.
///
/// Implements Eq. (A6) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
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

/// Compute the |NLO| valence-like non-singlet anomalous dimension.
///
/// Based on [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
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

/// Compute the |NLO| quark-quark singlet anomalous dimension.
///
/// Implements Eq. (B.9) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy].
pub(super) fn gamma_qqs(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();

    #[rustfmt::skip]
    let qqS1 =
        CF
        * (nf as f64)
        * (
            (
                4.0
                * (
                    8.0
                    + 44.0 * N
                    + 46.0 * N.powu(2)
                    + 21.0 * N.powu(3)
                    + 14.0 * N.powu(4)
                    + 15.0 * N.powu(5)
                    + 10.0 * N.powu(6)
                    + 2.0 * N.powu(7)
                )
            )
            / ((-1.0 + N) * N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(2))
        );
    qqS1
}

/// Compute the |NLO| quark-gluon anomalous dimension.
///
/// Implements Eq. (B.10) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// and Eq. (A1) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_qg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let Sm2 = c.get(K::Sm2e);
    let nf = nf as f64;

    #[rustfmt::skip]
    let qg1 =
        nf
        * CF
        * (
            (
                2.0
                * (
                    8.0
                    + 12.0 * N
                    + 18.0 * N.powu(2)
                    + 77.0 * N.powu(3)
                    + 127.0 * N.powu(4)
                    + 104.0 * N.powu(5)
                    + 45.0 * N.powu(6)
                    + 9.0 * N.powu(7)
                )
            )
            / (N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(2))
            - (
                4.0
                * S1
                * (
                    -8.0
                    - 12.0 * N
                    + 22.0 * N.powu(2)
                    + 25.0 * N.powu(3)
                    + 10.0 * N.powu(4)
                    + 3.0 * N.powu(5)
                )
            )
            / (N.powu(2) * (1.0 + N).powu(2) * (2.0 + N).powu(2))
            + (4.0 * S1.powu(2) * (2.0 + N + N.powu(2))) / (N * (1.0 + N) * (2.0 + N))
            - (20.0 * S2 * (2.0 + N + N.powu(2))) / (N * (1.0 + N) * (2.0 + N))
        );

    #[rustfmt::skip]
    let qg2 =
        nf
        * CA
        * (
            (
                4.0
                * (
                    144.0
                    + 600.0 * N
                    + 980.0 * N.powu(2)
                    + 2366.0 * N.powu(3)
                    + 2564.0 * N.powu(4)
                    + 379.0 * N.powu(5)
                    - 1177.0 * N.powu(6)
                    - 1037.0 * N.powu(7)
                    - 423.0 * N.powu(8)
                    - 76.0 * N.powu(9)
                    - 288.0 * ZETA2 * N.powu(2)
                    - 720.0 * ZETA2 * N.powu(3)
                    - 504.0 * ZETA2 * N.powu(4)
                    + 180.0 * ZETA2 * N.powu(5)
                    + 576.0 * ZETA2 * N.powu(6)
                    + 504.0 * ZETA2 * N.powu(7)
                    + 216.0 * ZETA2 * N.powu(8)
                    + 36.0 * ZETA2 * N.powu(9)
                    - 180.0 * N.powu(3)
                    - 72.0 * N.powu(4)
                    + 108.0 * N.powu(5)
                    + 108.0 * N.powu(6)
                    + 36.0 * N.powu(7)
                )
            )
            / (9.0 * (-1.0 + N) * N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(3))
            + (8.0 * Sm2 * (2.0 + N + N.powu(2))) / (N * (1.0 + N) * (2.0 + N))
            + (
                4.0
                * S1
                * (
                    -48.0
                    - 100.0 * N
                    + 40.0 * N.powu(2)
                    + 77.0 * N.powu(3)
                    + 32.0 * N.powu(4)
                    + 11.0 * N.powu(5)
                )
            )
            / (3.0 * N.powu(2) * (1.0 + N).powu(2) * (2.0 + N).powu(2))
            - (4.0 * S1.powu(2) * (2.0 + N + N.powu(2))) / (N * (1.0 + N) * (2.0 + N))
            + (12.0 * S2 * (2.0 + N + N.powu(2))) / (N * (1.0 + N) * (2.0 + N))
        );

    #[rustfmt::skip]
    let qg3 =
        nf
        * nf
        * (
            (
                8.0
                * (
                    -12.0
                    - 16.0 * N
                    + 37.0 * N.powu(2)
                    + 41.0 * N.powu(3)
                    + 17.0 * N.powu(4)
                    + 5.0 * N.powu(5)
                )
            )
            / (9.0 * N.powu(2) * (1.0 + N).powu(2) * (2.0 + N).powu(2))
            - (8.0 * S1 * (2.0 + N + N.powu(2))) / (3.0 * N * (1.0 + N) * (2.0 + N))
        );

    (1.0 / (2.0 * nf)) * (qg1 + qg2 + qg3)
}

/// Compute the |NLO| gluon-quark anomalous dimension.
///
/// Implements Eq. (B.11) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// and Eq. (A1) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_gq(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let Sm2 = c.get(K::Sm2e);

    #[rustfmt::skip]
    let gq1 =
        CF
        * CF
        * (
            (
                2.0
                * (
                    -4.0
                    - 4.0 * N
                    + 41.0 * N.powu(2)
                    + 83.0 * N.powu(3)
                    + 41.0 * N.powu(4)
                    - 11.0 * N.powu(5)
                    - 10.0 * N.powu(6)
                    - 8.0 * N.powu(7)
                    - 16.0 * ZETA2 * N.powu(2)
                    - 24.0 * ZETA2 * N.powu(3)
                    + 16.0 * ZETA2 * N.powu(5)
                    + 16.0 * ZETA2 * N.powu(6)
                    + 8.0 * ZETA2 * N.powu(7)
                )
            )
            / ((-1.0 + N).powu(2) * N.powu(3) * (1.0 + N).powu(3))
            + (
                8.0
                * (4.0 - 2.0 * N - 16.0 * N.powu(2) - N.powu(3) - 2.0 * N.powu(4) + N.powu(5))
                * S1
            )
            / ((-1.0 + N).powu(2) * N.powu(2) * (1.0 + N).powu(2))
            - (4.0 * (2.0 + N + N.powu(2)) * S1.powu(2)) / ((-1.0 + N) * N * (1.0 + N))
            + (12.0 * (2.0 + N + N.powu(2)) * S2) / ((-1.0 + N) * N * (1.0 + N))
        );

    #[rustfmt::skip]
    let gq2 =
        CF
        * CA
        * (
            -(
                4.0
                * (
                    16.0
                    - 144.0 * N.powu(2)
                    - 156.0 * N.powu(3)
                    - 101.0 * N.powu(4)
                    - 77.0 * N.powu(5)
                    - 75.0 * N.powu(6)
                    - 44.0 * N.powu(7)
                    - N.powu(8)
                    + 5.0 * N.powu(9)
                    + N.powu(10)
                    + 16.0 * N
                    + 32.0 * N.powu(2)
                    - 20.0 * N.powu(3)
                    - 44.0 * N.powu(4)
                    - 26.0 * N.powu(5)
                    + 14.0 * N.powu(6)
                    + 22.0 * N.powu(7)
                    + 6.0 * N.powu(8)
                )
            )
            / ((-1.0 + N).powu(3) * N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(2))
            + (8.0 * (2.0 + N + N.powu(2)) * Sm2) / ((-1.0 + N) * N * (1.0 + N))
            - (8.0 * (2.0 - 2.0 * N - 9.0 * N.powu(2) + N.powu(3) - N.powu(4) + N.powu(5)) * S1)
            / ((-1.0 + N).powu(2) * N.powu(2) * (1.0 + N).powu(2))
            + (4.0 * (2.0 + N + N.powu(2)) * S1.powu(2)) / ((-1.0 + N) * N * (1.0 + N))
            - (20.0 * (2.0 + N + N.powu(2)) * S2) / ((-1.0 + N) * N * (1.0 + N))
        );

    (2.0 * (nf as f64)) * (gq1 + gq2)
}

/// Compute the |NLO| gluon-gluon anomalous dimension.
///
/// Implements Eq. (B.12) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy].
pub(super) fn gamma_gg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S3 = c.get(K::S3);
    let Sm2 = c.get(K::Sm2e);
    let Sm3 = c.get(K::Sm3e);
    let Sm21 = c.get(K::Sm21e);
    let nf = nf as f64;

    #[rustfmt::skip]
    let gg1 =
        nf
        * CF
        * (
            (
                2.0
                * (
                    -16.0
                    + 8.0 * N
                    + 108.0 * N.powu(2)
                    + 162.0 * N.powu(3)
                    + 106.0 * N.powu(4)
                    + 11.0 * N.powu(5)
                    - 5.0 * N.powu(6)
                    - 2.0 * N.powu(7)
                    + 6.0 * N.powu(8)
                    + 5.0 * N.powu(9)
                    + N.powu(10)
                )
            )
            / ((-1.0 + N).powu(2) * N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(2))
        );

    #[rustfmt::skip]
    let gg2 =
        CA
        * CA
        * (
            (
                2.0
                * (
                    -576.0
                    + 240.0 * N
                    + 3824.0 * N.powu(2)
                    + 1240.0 * N.powu(3)
                    + 1928.0 * N.powu(4)
                    + 8303.0 * N.powu(5)
                    + 10651.0 * N.powu(6)
                    + 6614.0 * N.powu(7)
                    + 1238.0 * N.powu(8)
                    - 1133.0 * N.powu(9)
                    - 889.0 * N.powu(10)
                    - 288.0 * N.powu(11)
                    - 48.0 * N.powu(12)
                    + 1152.0 * ZETA2 * N.powu(2)
                    + 1248.0 * ZETA2 * N.powu(3)
                    - 1296.0 * ZETA2 * N.powu(4)
                    - 792.0 * ZETA2 * N.powu(5)
                    + 876.0 * ZETA2 * N.powu(6)
                    - 1368.0 * ZETA2 * N.powu(7)
                    - 2340.0 * ZETA2 * N.powu(8)
                    + 120.0 * ZETA2 * N.powu(9)
                    + 1476.0 * ZETA2 * N.powu(10)
                    + 792.0 * ZETA2 * N.powu(11)
                    + 132.0 * ZETA2 * N.powu(12)
                    - 576.0 * N
                    - 1440.0 * N.powu(2)
                    + 216.0 * N.powu(3)
                    + 1800.0 * N.powu(4)
                    + 1800.0 * N.powu(5)
                    - 72.0 * N.powu(6)
                    - 1008.0 * N.powu(7)
                    - 576.0 * N.powu(8)
                    - 144.0 * N.powu(9)
                )
            )
            / (9.0 * (-1.0 + N).powu(3) * N.powu(3) * (1.0 + N).powu(3) * (2.0 + N).powu(3))
            - (8.0 * Sm3)
            + Sm2
            * (
                (32.0 * (1.0 + N + N.powu(2))) / ((-1.0 + N) * N * (1.0 + N) * (2.0 + N))
                - 16.0 * S1
            )
            - (8.0 * S2 * (12.0 - 10.0 * N + N.powu(2) + 22.0 * N.powu(3) + 11.0 * N.powu(4)))
            / (3.0 * (-1.0 + N) * N * (1.0 + N) * (2.0 + N))
            + S1
            * (
                -(
                    4.0
                    * (
                        -144.0
                        - 144.0 * N
                        + 236.0 * N.powu(2)
                        + 308.0 * N.powu(3)
                        + 829.0 * N.powu(4)
                        + 680.0 * N.powu(5)
                        - 134.0 * N.powu(6)
                        - 268.0 * N.powu(7)
                        - 67.0 * N.powu(8)
                        + 288.0 * ZETA2 * N.powu(2)
                        + 288.0 * ZETA2 * N.powu(3)
                        - 504.0 * ZETA2 * N.powu(4)
                        - 576.0 * ZETA2 * N.powu(5)
                        + 144.0 * ZETA2 * N.powu(6)
                        + 288.0 * ZETA2 * N.powu(7)
                        + 72.0 * ZETA2 * N.powu(8)
                    )
                )
                / (9.0 * (-1.0 + N).powu(2) * N.powu(2) * (1.0 + N).powu(2) * (2.0 + N).powu(2))
                + 16.0 * S2
            )
            - (8.0 * S3)
            + (16.0 * Sm21)
        );

    #[rustfmt::skip]
    let gg3 =
        nf
        * CA
        * (
            -(
                8.0
                * (
                    -12.0
                    + 26.0 * N
                    + 132.0 * N.powu(2)
                    + 85.0 * N.powu(3)
                    + 34.0 * N.powu(4)
                    - 9.0 * N.powu(5)
                    - 25.0 * N.powu(6)
                    - 12.0 * N.powu(7)
                    - 3.0 * N.powu(8)
                    + 24.0 * ZETA2 * N.powu(2)
                    + 24.0 * ZETA2 * N.powu(3)
                    - 42.0 * ZETA2 * N.powu(4)
                    - 48.0 * ZETA2 * N.powu(5)
                    + 12.0 * ZETA2 * N.powu(6)
                    + 24.0 * ZETA2 * N.powu(7)
                    + 6.0 * ZETA2 * N.powu(8)
                )
            )
            / (9.0 * (-1.0 + N).powu(2) * N.powu(2) * (1.0 + N).powu(2) * (2.0 + N).powu(2))
            - (S1 * (40.0 / 9.0))
            + (S2 * (16.0 / 3.0))
        );

    gg1 + gg2 + gg3
}

/// Compute the |NLO| singlet anomalous dimension matrix.
///
/// Implements Eq. (2.13) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_singlet(c: &mut Cache, nf: u8) -> [[Complex<f64>; 2]; 2] {
    let gamma_qq = gamma_nsp(c, nf) + gamma_qqs(c, nf);
    [
        [gamma_qq, gamma_gq(c, nf)],
        [gamma_qg(c, nf), gamma_gg(c, nf)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonics::cache::Cache;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};
    use num::complex::Complex;

    const NF: u8 = 5;

    /// Implements 1905.01310 Eq. (A7).
    fn n3(nf: u8) -> [[Complex<f64>; 2]; 2] {
        let nf = nf as f64;
        let gTqq1 = -5453.0 / 1800.0 * CF * nf
            + CF.powi(2) * (-1693.0 / 48.0 + 24.0 * ZETA2 - 16.0 * ZETA3)
            + CA * CF * (459.0 / 8.0 - 86.0 * ZETA2 / 3.0 + 8.0 * ZETA3);
        let gTgq1 = CA * CF * (-39451.0 / 5400.0 - 14.0 * ZETA2 / 3.0)
            + CF.powi(2) * (-2977.0 / 432.0 + 28.0 * ZETA2 / 3.0);
        let gTqg1 = -833.0 / 216.0 * CF * nf - 4.0 / 25.0 * nf.powi(2)
            + CA * nf * (619.0 / 2700.0 + 28.0 * ZETA2 / 15.0);
        let gTgg1 = 12839.0 / 5400.0 * CF * nf
            + CA * nf * (3803.0 / 1350.0 - 16.0 * ZETA2 / 3.0)
            + CA.powi(2) * (2158.0 / 675.0 + 52.0 * ZETA2 / 15.0 - 8.0 * ZETA3);

        [
            [cmplx!(gTqq1, 0.), cmplx!(gTgq1 * 2.0 * nf, 0.)],
            [cmplx!(gTqg1 / (2.0 * nf), 0.), cmplx!(gTgg1, 0.)],
        ]
    }

    #[test]
    fn nsp() {
        let n_list = [cmplx!(1., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(1.278774602, 0.),
            cmplx!(4.904787164, 58.022801851),
            cmplx!(0.910919333, 22.344175662),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_nsp(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn nsm() {
        let n_list = [cmplx!(1., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(1.585785642e-06, 0.),
            cmplx!(1.527559249, 56.736014509),
            cmplx!(1.312189640, 22.270151563),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_nsm(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn qqs() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(15.802469135, 0.),
            cmplx!(-11.199999999, -65.066666666),
            cmplx!(-7.786666666, -0.640000000),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_qqs(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn qg() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(4.394040436, 0.),
            cmplx!(19.069864378, -1.489605936),
            cmplx!(-0.576926260, 1.543864328),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_qg(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn gq() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(-307.172330861, 0.),
            cmplx!(1098.565548102, 120.400835601),
            cmplx!(561.338791208, 1936.775511054),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_gq(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn gg() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(-43.940429621, 0.),
            cmplx!(-168.786803436, -173.884948858),
            cmplx!(130.912306514, 282.257962305),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_gg(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn singlet_n3() {
        // test against 1905.01310
        let mut c = Cache::new(cmplx!(3., 0.));
        for nf in 3..=6 {
            assert_approx_eq_cmplx_2d!(f64, gamma_singlet(&mut c, nf), n3(nf), 2, rel = 1.5e-5);
        }
    }
}
