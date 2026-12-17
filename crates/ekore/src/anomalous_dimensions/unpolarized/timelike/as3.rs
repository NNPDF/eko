//! |NNLO| |QCD|.

use num::complex::Complex;

use crate::cmplx;
use crate::constants::{ZETA2, ZETA3};
use crate::harmonics::cache::{Cache, K};

/// Common Mellin-space building blocks shared by the |NNLO| time-like kernels.
struct Basis {
    N: Complex<f64>,
    N1: Complex<f64>,
    S1: Complex<f64>,
    S2: Complex<f64>,
    S3: Complex<f64>,
    A0: Complex<f64>,
    B1: Complex<f64>,
    B1M: Complex<f64>,
    B11: Complex<f64>,
    B12: Complex<f64>,
    C0: Complex<f64>,
    C1: Complex<f64>,
    C2: Complex<f64>,
    C3: Complex<f64>,
    C4: Complex<f64>,
    D1: Complex<f64>,
    D11: Complex<f64>,
    D2: Complex<f64>,
    D3: Complex<f64>,
    D31: Complex<f64>,
    D4: Complex<f64>,
    D41: Complex<f64>,
    E1: Complex<f64>,
    E11: Complex<f64>,
    E2: Complex<f64>,
    E21: Complex<f64>,
}

impl Basis {
    fn new(c: &mut Cache) -> Self {
        let N = c.n();
        let NI = 1.0 / N;
        let NI2 = NI * NI;
        let NI3 = NI * NI2;
        let N1 = N + 1.0;
        let N1I = 1.0 / N1;
        let N1I2 = N1I * N1I;
        let N1I3 = N1I * N1I2;
        let N2I = 1.0 / (N + 2.0);
        let S1 = c.get(K::S1);
        let S2 = c.get(K::S2);
        let S3 = c.get(K::S3);
        let S1M = S1 - NI;
        let S11 = S1 + N1I;
        let S12 = S11 + N2I;
        let S21 = S2 + N1I2;
        let S31 = S3 + N1I3;
        let B1M = if N.im.abs() < 0.00001 && (N.re - 1.0).abs() < 0.00001 {
            cmplx!(-ZETA2, 0.0)
        } else {
            -S1M / (N - 1.0)
        };
        Self {
            N,
            N1,
            S1,
            S2,
            S3,
            A0: -S1M,
            B1: -S1 * NI,
            B1M,
            B11: -S11 * N1I,
            B12: -S12 * N2I,
            C0: NI,
            C1: N1I,
            C2: N2I,
            C3: 1.0 / (N + 3.0),
            C4: 1.0 / (N + 4.0),
            D1: -NI2,
            D11: -N1I2,
            D2: 2.0 * NI3,
            D3: -6.0 * NI2 * NI2,
            D31: -6.0 * N1I2 * N1I2,
            D4: 24.0 * NI2 * NI3,
            D41: 24.0 * N1I2 * N1I3,
            E1: S1 * NI2 + (S2 - ZETA2) * NI,
            E11: S11 * N1I2 + (S21 - ZETA2) * N1I,
            E2: 2.0 * (-S1 * NI3 + (ZETA2 - S2) * NI2 - (S3 - ZETA3) * NI),
            E21: 2.0 * (-S11 * N1I3 + (ZETA2 - S21) * N1I2 - (S31 - ZETA3) * N1I),
        }
    }

    /// Compute the common $n_f^2$ piece shared by `gamma_nsp` and `gamma_nsm`.
    fn pf2(&self) -> Complex<f64> {
        #[rustfmt::skip]
        let res =
            -(
                17.0 / 72.0
                - 2.0 / 27.0 * self.S1
                - 10.0 / 27.0 * self.S2
                + 2.0 / 9.0 * self.S3
                - (12.0 * self.N.powu(4) + 2.0 * self.N.powu(3) - 12.0 * self.N.powu(2) - 2.0 * self.N + 3.0)
                / (27.0 * self.N.powu(3) * self.N1.powu(3))
            )
            * 32.0
            / 3.0;
        res
    }
}

/// Compute the |NNLO| non-singlet positive anomalous dimension.
pub(super) fn gamma_nsp(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let PP2 =
        1174.898 * b.A0
        + 1295.625
        - 707.67 * b.B1
        + 593.9 * b.C3
        - 1075.3 * b.C2
        - 4249.4 * b.C1
        + 1658.7 * b.C0
        + 1327.5 * b.D1
        - 189.37 * b.D2
        - 352.0 / 9.0 * b.D3
        + 128.0 / 81.0 * b.D4
        - 56.907 * b.E1
        - 559.1 * b.E11
        - 519.37 * b.E2
        + nf
        * (
            -183.187 * b.A0
            - 173.935
            + 5120.0 / 81.0 * b.B1
            - 31.84 * b.C3
            + 181.18 * b.C2
            + 466.29 * b.C1
            - 198.10 * b.C0
            - 168.89 * b.D1
            - 176.0 / 81.0 * b.D2
            + 64.0 / 27.0 * b.D3
            - 50.758 * b.E1
            + 85.72 * b.E11
            + 28.551 * b.E2
            - 23.102 * b.E21
            - 39.113 * b.D11
        );

    -(PP2 + nf.powi(2) * b.pf2())
}

/// Compute the |NNLO| non-singlet negative anomalous dimension.
pub(super) fn gamma_nsm(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let PM2 =
        1174.898 * b.A0
        + 1295.622
        - 707.94 * b.B1
        + 407.89 * b.C3
        - 577.42 * b.C2
        - 4885.7 * b.C1
        + 1981.3 * b.C0
        + 1625.5 * b.D1
        - 38.298 * b.D2
        - 3072.0 / 81.0 * b.D3
        - 140.0 / 81.0 * b.D4
        + 4563.2 * b.E1
        - 5140.6 * b.E11
        + 1905.4 * b.E2
        + 1969.5 * b.E21
        - 437.03 * b.D31
        - 34.683 * b.D41
        + nf
        * (
            -183.187 * b.A0
            - 173.9376
            + 5120.0 / 81.0 * b.B1
            - 85.786 * b.C3
            + 209.19 * b.C2
            + 511.92 * b.C1
            - 217.84 * b.C0
            - 188.99 * b.D1
            - 784.0 / 81.0 * b.D2
            + 128.0 / 81.0 * b.D3
            + 71.428 * b.E1
            - 23.722 * b.E11
            + 30.554 * b.E2
            - 18.975 * b.E21
            + 92.453 * b.D11
        );

    -(PM2 + nf.powi(2) * b.pf2())
}

/// Compute the |NNLO| non-singlet valence anomalous dimension.
pub(super) fn gamma_nsv(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);

    #[rustfmt::skip]
    let PS2 =
        -163.9 * (b.B1M - b.B1)
        - 7.208 * (b.B11 - b.B12)
        + 4.82 * (b.C3 - b.C4)
        - 43.12 * (b.C2 - b.C3)
        + 44.51 * (b.C1 - b.C2)
        + 151.49 * (b.C0 - b.C1)
        + 178.04 * b.D1
        + 6.892 * b.D2
        - 40.0 / 27.0 * (2.0 * b.D3 - b.D4)
        - 173.1 * b.E1
        + 46.18 * b.E2;

    -(gamma_nsm(c, nf) + (nf as f64) * PS2)
}
