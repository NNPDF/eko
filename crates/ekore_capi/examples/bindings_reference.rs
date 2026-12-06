//! Generate the common foreign-language test input using only the native Rust API.
use ekore::anomalous_dimensions::{polarized::spacelike as ps, unpolarized::spacelike as us};
use ekore::constants::*;
use ekore::harmonics::cache::Cache;
use ekore::operator_matrix_elements::unpolarized::spacelike as ome;
use num::complex::Complex64;
use std::fs::File;
use std::io::{self, BufWriter, Write};

const VAR3: [u8; 3] = [1, 2, 0];
const VAR4: [u8; 4] = [2, 0, 1, 2];
const VAR7: [u8; 7] = [2, 0, 1, 2, 1, 2, 0];
const LOG_RATIO: f64 = 0.75;

struct Point {
    n: Complex64,
    nf: u8,
    qcd: usize,
    qed: usize,
}

impl Point {
    fn write(
        &self,
        file: &mut impl Write,
        sector: &str,
        mode: u16,
        values: impl IntoIterator<Item = Complex64>,
    ) -> io::Result<()> {
        let values: Vec<_> = values.into_iter().collect();
        writeln!(
            file,
            "{sector} {} {} {} {} {} {mode} {}",
            self.n.re,
            self.n.im,
            self.nf,
            self.qcd,
            self.qed,
            values.len()
        )?;
        for z in values {
            assert!(z.is_finite(), "nonfinite Rust reference for {sector}");
            writeln!(file, "{:.17e} {:.17e}", z.re, z.im)?;
        }
        Ok(())
    }

    fn qcd_towers(&self, file: &mut impl Write, cache: &mut Cache) -> io::Result<()> {
        let Point { nf, qcd, .. } = *self;
        for mode in [PID_NSP, PID_NSM, PID_NSV] {
            let ns = us::gamma_ns_qcd(qcd, mode, cache, nf, VAR3);
            self.write(file, "ad_us_gamma_ns_qcd", mode, ns.into_iter().take(qcd))?;
            if qcd <= 2 {
                let ns = ps::gamma_ns_qcd(qcd, mode, cache, nf);
                self.write(file, "ad_ps_gamma_ns_qcd", mode, ns.into_iter().take(qcd))?;
            }
        }
        if qcd < 4 || nf != 6 {
            let s = us::gamma_singlet_qcd(qcd, cache, nf, VAR4);
            self.write(
                file,
                "ad_us_gamma_singlet_qcd",
                0,
                s.into_iter().take(qcd).flatten().flatten(),
            )?;
        }
        if qcd <= 2 {
            let s = ps::gamma_singlet_qcd(qcd, cache, nf);
            self.write(
                file,
                "ad_ps_gamma_singlet_qcd",
                0,
                s.into_iter().take(qcd).flatten().flatten(),
            )?;
            let s = ome::A_singlet(qcd, cache, nf, LOG_RATIO);
            self.write(
                file,
                "ome_us_A_singlet",
                0,
                s.into_iter().take(qcd).flatten().flatten(),
            )?;
            let ns = ome::A_non_singlet(qcd, cache, nf, LOG_RATIO);
            self.write(
                file,
                "ome_us_A_non_singlet",
                0,
                ns.into_iter().take(qcd).flatten().flatten(),
            )?;
        }
        Ok(())
    }

    fn grid<T, const R: usize, const C: usize>(
        &self,
        grid: [[T; C]; R],
    ) -> impl Iterator<Item = T> {
        let cols = self.qed + 1;
        grid.into_iter()
            .take(self.qcd + 1)
            .flat_map(move |row| row.into_iter().take(cols))
    }

    fn qed_towers(&self, file: &mut impl Write, cache: &mut Cache) -> io::Result<()> {
        let Point { nf, qcd, qed, .. } = *self;
        for mode in [PID_NSP_U, PID_NSP_D, PID_NSM_U, PID_NSM_D] {
            let ns = us::gamma_ns_qed(qcd, qed, mode, cache, nf, VAR3);
            self.write(file, "ad_us_gamma_ns_qed", mode, self.grid(ns))?;
        }
        if qcd < 4 || nf != 6 {
            let s = us::gamma_singlet_qed(qcd, qed, cache, nf, VAR7);
            self.write(
                file,
                "ad_us_gamma_singlet_qed",
                0,
                self.grid(s).flatten().flatten(),
            )?;
        }
        let v = us::gamma_valence_qed(qcd, qed, cache, nf, VAR3);
        self.write(
            file,
            "ad_us_gamma_valence_qed",
            0,
            self.grid(v).flatten().flatten(),
        )
    }
}

fn main() -> io::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("expected an output file path");
    let mut file = BufWriter::new(File::create(path)?);
    for (re, im) in [(2.3, 1.7), (1.05, 0.1), (15.0, 4.2)] {
        let n = Complex64::new(re, im);
        for nf in 3..=6 {
            let mut cache = Cache::new(n);
            for qcd in 0..=MAX_ORDER_QCD {
                for qed in 0..=MAX_ORDER_QED {
                    let p = Point { n, nf, qcd, qed };
                    if qcd != 0 && qed == 0 {
                        p.qcd_towers(&mut file, &mut cache)?;
                    }
                    p.qed_towers(&mut file, &mut cache)?;
                }
            }
        }
    }
    writeln!(file, "end")?;
    file.flush()
}
