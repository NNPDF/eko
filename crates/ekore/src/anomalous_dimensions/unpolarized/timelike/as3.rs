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
    B2: Complex<f64>,
    B21: Complex<f64>,
    B22: Complex<f64>,
    B3: Complex<f64>,
    B31: Complex<f64>,
    CM: Complex<f64>,
    C0: Complex<f64>,
    C1: Complex<f64>,
    C2: Complex<f64>,
    C3: Complex<f64>,
    C4: Complex<f64>,
    C5: Complex<f64>,
    D1: Complex<f64>,
    D1M: Complex<f64>,
    D11: Complex<f64>,
    D12: Complex<f64>,
    D2: Complex<f64>,
    D2M: Complex<f64>,
    D21: Complex<f64>,
    D22: Complex<f64>,
    D3: Complex<f64>,
    D3M: Complex<f64>,
    D31: Complex<f64>,
    D32: Complex<f64>,
    D4: Complex<f64>,
    D4M: Complex<f64>,
    D41: Complex<f64>,
    E1: Complex<f64>,
    E11: Complex<f64>,
    E12: Complex<f64>,
    E2: Complex<f64>,
    E21: Complex<f64>,
    F1: Complex<f64>,
}

impl Basis {
    fn new(c: &mut Cache) -> Self {
        let N = c.n();
        let NI = 1.0 / N;
        let NI2 = NI * NI;
        let NI3 = NI * NI2;
        let NMI = 1.0 / (N - 1.0);
        let NMI2 = NMI * NMI;
        let NMI3 = NMI * NMI2;
        let N1 = N + 1.0;
        let N1I = 1.0 / N1;
        let N1I2 = N1I * N1I;
        let N1I3 = N1I * N1I2;
        let N2I = 1.0 / (N + 2.0);
        let N2I2 = N2I * N2I;
        let N2I3 = N2I * N2I2;
        let S1 = c.get(K::S1);
        let S2 = c.get(K::S2);
        let S3 = c.get(K::S3);
        let S1M = S1 - NI;
        let S11 = S1 + N1I;
        let S12 = S11 + N2I;
        let S21 = S2 + N1I2;
        let S22 = S21 + N2I2;
        let S31 = S3 + N1I3;
        let B1M = if N.im.abs() < 0.00001 && (N.re - 1.0).abs() < 0.00001 {
            cmplx!(-ZETA2, 0.0)
        } else {
            -S1M * NMI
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
            B2: (S1.powu(2) + S2) * NI,
            B21: (S11.powu(2) + S21) * N1I,
            B22: (S12.powu(2) + S22) * N2I,
            B3: -(S1.powu(3) + 3.0 * S1 * S2 + 2.0 * S3) * NI,
            B31: -(S11.powu(3) + 3.0 * S11 * S21 + 2.0 * S31) * N1I,
            CM: NMI,
            C0: NI,
            C1: N1I,
            C2: N2I,
            C3: 1.0 / (N + 3.0),
            C4: 1.0 / (N + 4.0),
            C5: 1.0 / (N + 5.0),
            D1: -NI2,
            D1M: -NMI2,
            D11: -N1I2,
            D12: -N2I2,
            D2: 2.0 * NI3,
            D2M: 2.0 * NMI3,
            D21: 2.0 * N1I3,
            D22: 2.0 * N2I3,
            D3: -6.0 * NI2 * NI2,
            D3M: -6.0 * NMI2 * NMI2,
            D31: -6.0 * N1I2 * N1I2,
            D32: -6.0 * N2I2 * N2I2,
            D4: 24.0 * NI2 * NI3,
            D4M: 24.0 * NMI2 * NMI3,
            D41: 24.0 * N1I2 * N1I3,
            E1: S1 * NI2 + (S2 - ZETA2) * NI,
            E11: S11 * N1I2 + (S21 - ZETA2) * N1I,
            E12: S12 * N2I2 + (S22 - ZETA2) * N2I,
            E2: 2.0 * (-S1 * NI3 + (ZETA2 - S2) * NI2 - (S3 - ZETA3) * NI),
            E21: 2.0 * (-S11 * N1I3 + (ZETA2 - S21) * N1I2 - (S31 - ZETA3) * N1I),
            F1: 2.0 * NI * (ZETA3 + ZETA2 * S1 - 0.5 * NI * (S1 * S1 + S2) - S1 * S2 - S3),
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

    /// Compute the $B_4$ basis element on demand (the only term depending on $S_4$).
    fn B4(&self, c: &mut Cache) -> Complex<f64> {
        let S4 = c.get(K::S4);
        (self.S1.powu(4)
            + 6.0 * self.S1.powu(2) * self.S2
            + 8.0 * self.S1 * self.S3
            + 3.0 * self.S2.powu(2)
            + 6.0 * S4)
            * self.C0
    }
}

/// Compute the |NNLO| singlet-like non-singlet anomalous dimension.
///
/// Implements Eq. (15) of [\[Mitov:2006ic\]][crate::bib::Mitov2006ic] via the
/// N-space translation from A. Vogt.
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

/// Compute the |NNLO| valence-like non-singlet anomalous dimension.
///
/// Implements Eq. (16) of [\[Mitov:2006ic\]][crate::bib::Mitov2006ic] via the
/// N-space translation from A. Vogt.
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
///
/// Implements Eq. (16) of [\[Mitov:2006ic\]][crate::bib::Mitov2006ic] via the
/// N-space translation from A. Vogt.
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

/// Compute the |NNLO| quark-quark pure-singlet anomalous dimension.
///
/// Implements Eq. (11) of [\[Moch:2007tx\]][crate::bib::Moch2007tx] via the
/// N-space translation from A. Vogt.
pub(super) fn gamma_ps(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let PS1 =
        -256.0 / 9.0 * (b.D3M - b.D3)
        - 128.0 / 9.0 * (b.D2M - b.D2)
        + 324.07 * (b.D1M - b.D1)
        + 479.87 * (b.CM - b.C0)
        + 9.072 * (b.D4 - b.D41)
        + 47.322 * (b.D3 - b.D31)
        + 425.14 * (b.D2 - b.D21)
        + 656.49 * (b.D1 - b.D11)
        - 5.926 * (b.B3 - b.B31)
        - 9.751 * (b.B2 - b.B21)
        - 8.650 * (b.B1 - b.B11)
        - 106.65 * (b.C0 - b.C1)
        - 848.97 * (b.C1 - b.C2)
        + 368.79 * (b.C2 - b.C3)
        - 61.284 * (b.C3 - b.C4)
        + 96.171 * (b.E1 - b.E11);

    #[rustfmt::skip]
    let PS2 =
        -128.0 / 81.0 * (b.CM - b.C0)
        + 0.019122 * (b.D4 - b.D41)
        - 1.900 * (b.D3 - b.D31)
        + 9.1682 * (b.D2 - b.D21)
        + 57.713 * (b.D1 - b.D11)
        + 1.778 * (b.B2 - b.B21)
        + 16.611 * (b.B1 - b.B11)
        + 87.795 * (b.C0 - b.C1)
        - 57.688 * (b.C1 - b.C2)
        - 41.827 * (b.C2 - b.C3)
        + 25.628 * (b.C3 - b.C4)
        - 7.9934 * (b.C4 - b.C5)
        - 2.1031 * (b.E1 - b.E11)
        + 26.294 * (b.D11 - b.D12)
        - 7.8645 * (b.D31 - b.D32);

    -(nf * (PS1 + nf * PS2))
}

/// Compute the |NNLO| quark-gluon anomalous dimension.
///
/// Implements Eq. (18) of [\[Almasy:2011eq\]][crate::bib::Almasy2011eq] via the
/// N-space translation from A. Vogt.
pub(super) fn gamma_qg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let QG1 =
        -64.0 * (b.D3M + b.D2M)
        + 675.83 * b.D1M
        + 1141.7 * b.CM
        + 42.328 * b.D4
        + 361.28 * b.D3
        + 1512.0 * b.D2
        + 1864.0 * b.D1
        + 100.0 / 27.0 * b.B4(c)
        + 350.0 / 9.0 * b.B3
        + 263.07 * b.B2
        + 693.84 * b.B1
        + 603.71 * b.C0
        - 882.48 * b.C1
        + 4723.2 * b.C2
        - 4745.8 * b.C3
        - 175.28 * b.C4
        - 1809.4 * b.E1
        - 107.59 * b.E11
        - 885.5 * b.D41;

    #[rustfmt::skip]
    let QG2 =
        -32.0 / 27.0 * b.D2M
        - 3.1752 * b.D1M
        - 2.8986 * b.CM
        + 21.569 * b.D3
        + 255.62 * b.D2
        + 619.75 * b.D1
        - 100.0 / 27.0 * b.B3
        - 35.446 * b.B2
        - 103.609 * b.B1
        - 113.81 * b.C0
        + 341.26 * b.C1
        - 853.35 * b.C2
        + 492.1 * b.C3
        + 14.803 * b.C4
        + 966.96 * b.E1
        - 709.1 * b.E11
        - 1.593 * b.F1
        - 333.8 * b.D31;

    #[rustfmt::skip]
    let QG3 =
        (
            4.0 * b.C0
            + 6.0 * (b.D1 + b.B1)
            + 3.8696 * (b.C0 - 2.0 * b.C1 + 2.0 * b.C2)
            + 4.0 * (b.D1 - 2.0 * b.D11 + 2.0 * b.D12 + b.B1 - 2.0 * b.B11 + 2.0 * b.B12)
            + 3.0 * (b.D2 - 2.0 * b.D21 + 2.0 * b.D22 + b.B2 - 2.0 * b.B21 + 2.0 * b.B22)
            + 6.0 * (b.E1 - 2.0 * b.E11 + 2.0 * b.E12)
        )
        * 4.0
        / 9.0;

    -((QG1 + nf * (QG2 + nf * QG3)) / 2.0)
}

/// Compute the |NNLO| gluon-quark anomalous dimension.
///
/// Implements Eq. (19) of [\[Almasy:2011eq\]][crate::bib::Almasy2011eq] via the
/// N-space translation from A. Vogt.
pub(super) fn gamma_gq(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let GQ0 =
        256.0 * b.D4M
        + 3712.0 / 3.0 * b.D3M
        + 1001.89 * b.D2M
        + 4776.5 * b.D1M
        + 5803.7 * b.CM
        - 30.062 * b.D4
        - 126.38 * b.D3
        - 0.71252 * b.D2
        + 4.4136 * b.D1
        + 400.0 / 81.0 * b.B4(c)
        + 520.0 / 27.0 * b.B3
        - 220.13 * b.B2
        - 152.6 * b.B1
        + 272.85 * b.C0
        - 7188.7 * b.C1
        + 5693.2 * b.C2
        + 146.98 * b.C3
        + 128.19 * b.C4
        - 1300.6 * b.E1
        - 71.23 * b.F1
        + 543.8 * b.D31;

    #[rustfmt::skip]
    let GQ1 =
        1280.0 / 81.0 * b.D3M
        + 2912.0 / 27.0 * b.D2M
        + 141.93 * b.D1M
        + 6.0041 * b.CM
        - 48.60 * b.D3
        - 343.1 * b.D2
        - 492.0 * b.D1
        + 80.0 / 81.0 * b.B3
        + 1040.0 / 81.0 * b.B2
        - 16.914 * b.B1
        - 871.3 * b.C0
        + 790.13 * b.C1
        - 241.23 * b.C2
        + 43.252 * b.C3
        - 4.3465 * b.D31
        + 55.048 * b.E1;

    -(2.0 * nf * (GQ0 + nf * GQ1))
}

/// Compute the |NNLO| gluon-gluon anomalous dimension.
///
/// Implements Eq. (12) of [\[Moch:2007tx\]][crate::bib::Moch2007tx] via the
/// N-space translation from A. Vogt.
pub(super) fn gamma_gg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let b = Basis::new(c);
    let nf = nf as f64;

    #[rustfmt::skip]
    let GG0 =
        576.0 * b.D4M
        + 3168.0 * b.D3M
        + 3651.1 * b.D2M
        + 10233.0 * b.D1M
        + 14214.4 * b.CM
        + 191.99 * b.D4
        + 3281.7 * b.D3
        + 13528.0 * b.D2
        + 12258.0 * b.D1
        - 28489.0 * b.C0
        + 7469.0 * b.C1
        + 30421.0 * b.C2
        - 53017.0 * b.C3
        + 19556.0 * b.C4
        - 186.4 * b.E1
        - 21328.0 * b.E2
        + 5685.8 * b.D31
        - 3590.1 * b.B1
        + 4425.451
        + 2643.521 * b.A0;

    #[rustfmt::skip]
    let GG1 =
        448.0 / 9.0 * b.D3M
        + 2368.0 / 9.0 * b.D2M
        - 5.470 * b.D1M
        - 804.13 * b.CM
        + 18.085 * b.D4
        + 155.10 * b.D3
        + 482.94 * b.D2
        + 4.9934 * b.D1
        + 248.95 * b.C0
        + 260.6 * b.C1
        + 272.79 * b.C2
        + 2133.2 * b.C3
        - 926.87 * b.C4
        + 1266.5 * b.E1
        - 29.709 * b.E2
        + 87.771 * b.F1
        + 485.18 * b.D31
        + 319.97 * b.B1
        - 528.719
        - 412.172 * b.A0;

    #[rustfmt::skip]
    let GG2 =
        32.0 / 27.0 * b.D2M
        + 368.0 / 81.0 * b.D1M
        + 472.0 / 243.0 * b.CM
        - 5.0372 * b.D3
        - 44.80 * b.D2
        - 69.712 * b.D1
        - 77.190 * b.C0
        + 153.27 * b.C1
        - 106.03 * b.C2
        + 11.995 * b.C3
        - 115.01 * b.E1
        + 96.522 * b.E11
        - 62.908 * b.E2
        + 6.4628
        - 16.0 / 9.0 * b.A0;

    -(GG0 + nf * (GG1 + nf * GG2))
}

/// Compute the |NNLO| singlet anomalous dimension matrix.
pub(super) fn gamma_singlet(c: &mut Cache, nf: u8) -> [[Complex<f64>; 2]; 2] {
    [
        [gamma_nsp(c, nf) + gamma_ps(c, nf), gamma_gq(c, nf)],
        [gamma_qg(c, nf), gamma_gg(c, nf)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{CA, CF, ZETA4, ZETA5};
    use crate::harmonics::cache::Cache;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};
    use num::complex::Complex;

    const NF: u8 = 5;

    /// Implements 1905.01310 Eq. (A8).
    fn n3(nf: u8) -> [[Complex<f64>; 2]; 2] {
        let nf = nf as f64;
        let z2 = ZETA2;
        let z3 = ZETA3;
        let z4 = ZETA4;
        let z5 = ZETA5;

        let gTqq2 = (112.0 * z5 + 48.0 * z2 * z3 - 2083.0 / 3.0 * z4 + 16153.0 / 18.0 * z3
            - 13105.0 / 72.0 * z2
            - 3049531.0 / 31104.0)
            * CF
            * CA.powi(2)
            + (-432.0 * z5 - 208.0 * z2 * z3 + 8252.0 / 3.0 * z4
                - 19424.0 / 9.0 * z3
                - 16709.0 / 27.0 * z2
                + 20329835.0 / 15552.0)
                * CF.powi(2)
                * CA
            + (416.0 * z5 + 224.0 * z2 * z3 - 6172.0 / 3.0 * z4
                + 10942.0 / 9.0 * z3
                + 11797.0 / 18.0 * z2
                - 17471825.0 / 15552.0)
                * CF.powi(3)
            + (146971.0 / 2700.0 * z2 - 5803.0 / 45.0 * z3 + 68.0 / 3.0 * z4
                - 25234031.0 / 1944000.0)
                * CA
                * CF
                * nf
            + (-9767.0 / 225.0 * z2 + 8176.0 / 45.0 * z3 - 136.0 / 3.0 * z4 - 4100189.0 / 64800.0)
                * CF.powi(2)
                * nf
            - 105799.0 / 162000.0 * CF * nf.powi(2);

        let gTgq2 = (-17093053.0 / 777600.0 - 50593.0 / 600.0 * z2 - 2791.0 / 90.0 * z3
            + 196.0 / 3.0 * z4)
            * CF
            * CA.powi(2)
            + (63294389.0 / 388800.0 + 123773.0 / 900.0 * z2 - 3029.0 / 9.0 * z3
                + 511.0 / 3.0 * z4)
                * CF.powi(2)
                * CA
            + (-647639.0 / 3888.0 + 3193.0 / 54.0 * z2 + 2533.0 / 9.0 * z3 - 308.0 * z4)
                * CF.powi(3)
            + (-73.0 / 27.0 * z2 + 182.0 / 9.0 * z3 + 246767.0 / 60750.0) * CA * CF * nf
            + (-419593.0 / 81000.0 + 4.0 / 9.0 * z2 - 28.0 / 9.0 * z3) * CF.powi(2) * nf;

        let gTqg2 = (239959.0 / 13500.0 * z2 + 343.0 / 45.0 * z3
            - 252.0 / 5.0 * z4
            - 1795237.0 / 1944000.0)
            * CA.powi(2)
            * nf
            + (34127.0 / 1350.0 * z2 + 6208.0 / 75.0 * z3 - 42.0 / 5.0 * z4 - 3607891.0 / 38880.0)
                * CA
                * CF
                * nf
            + (-2042.0 / 225.0 * z2 - 26102.0 / 225.0 * z3
                + 448.0 / 15.0 * z4
                + 9397651.0 / 97200.0)
                * CF.powi(2)
                * nf
            + (-554.0 / 135.0 * z2 - 28.0 / 9.0 * z3 + 1215691.0 / 121500.0) * CA * nf.powi(2)
            + (2738.0 / 675.0 * z2 - 10657.0 / 4050.0) * CF * nf.powi(2)
            - 172.0 / 1125.0 * nf.powi(3);

        let gTgg2 = (96.0 * z5 + 64.0 * z2 * z3 - 2566.0 / 15.0 * z4 - 23702.0 / 225.0 * z3
            + 66358.0 / 1125.0 * z2
            - 5819653.0 / 486000.0)
            * CA.powi(3)
            + (-12230737.0 / 1944000.0 - 51269.0 / 540.0 * z2 + 239.0 / 9.0 * z3 + 104.0 * z4)
                * CA.powi(2)
                * nf
            + (-1700563.0 / 108000.0 - 16291.0 / 675.0 * z2 + 282.0 / 5.0 * z3) * CA * CF * nf
            + (219077.0 / 194400.0 + 2411.0 / 675.0 * z2 - 28.0 / 9.0 * z3) * CF.powi(2) * nf
            + (-18269.0 / 10125.0 - 64.0 / 9.0 * z3 + 160.0 / 27.0 * z2) * CA * nf.powi(2)
            + (-2611.0 / 162000.0 - 196.0 / 135.0 * z2) * CF * nf.powi(2);

        [
            [cmplx!(gTqq2, 0.), cmplx!(gTgq2 * 2.0 * nf, 0.)],
            [cmplx!(gTqg2 / (2.0 * nf), 0.), cmplx!(gTgg2, 0.)],
        ]
    }

    #[test]
    fn nsp() {
        let n_list = [cmplx!(1., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(60.770703587, 0.),
            cmplx!(-234.850149975, 1093.204118679),
            cmplx!(-266.436691842, 22.506418507),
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
            cmplx!(0.000593360, 0.),
            cmplx!(-400.032246675, 895.182550001),
            cmplx!(-239.655009655, 47.010480494),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_nsm(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn nsv() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(114.338228278, 0.),
            cmplx!(97.529253158, -453.699848424),
            cmplx!(237.589718980, -175.574012201),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_nsv(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn ps() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(-184.274140748, 0.),
            cmplx!(888.259743291, -3850.903826041),
            cmplx!(-521.507856510, 1156.486663262),
        ];
        for (n, expected) in n_list.into_iter().zip(res) {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, gamma_ps(&mut c, NF), expected, epsilon = 1e-7);
        }
    }

    #[test]
    fn qg() {
        let n_list = [cmplx!(2., 0.), cmplx!(0., 1.), cmplx!(1., 1.)];
        let res = [
            cmplx!(-61.228237020, 0.),
            cmplx!(-583.289222276, 122.793826705),
            cmplx!(-194.069551898, 260.313594964),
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
            cmplx!(2511.568156988, 0.),
            cmplx!(-12289.104690583, 30792.411034276),
            cmplx!(41742.218127251, 68362.479056432),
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
            cmplx!(612.286143736, 0.),
            cmplx!(-6040.795385224, -13212.596652169),
            cmplx!(14137.203400417, 9336.761782887),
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
            assert_approx_eq_cmplx_2d!(f64, gamma_singlet(&mut c, nf), n3(nf), 2, rel = 1.5e-4);
        }
    }
}
