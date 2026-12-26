# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

We may prefix the items to signal the scope:

- py: Python library
- rust: Rust library
- data: Data related changes

Items without prefix refer to a global change.

## [Unreleased](https://github.com/NNPDF/eko/compare/v0.15.8...HEAD)

### Added
- py: QED beta function coefficient `beta_qed((2, 2))` at $\mathcal{O}(a_{em}^2 a_s^2)$ ([#510](https://github.com/NNPDF/eko/issues/510))
- py: Optional fixed-order fallback below given scales, where $\alpha_s$ is above the HELL tables (`smallx_fixed_order_below` in the theory card)

### Changed
- py: Share the evaluations of kernels and interpolation functions among all Mellin inversion integrals of an output point. The integrals are unchanged; set `EKO_SHARED_KERNEL=0` to use `scipy.integrate.quad` for each of them
- py: Speed up the iterated singlet solution and the joining of operators

### Fixed
- py: Refuse small-x resummation for unavailable configurations (polarized, time-like, LO, non-exact backward matching, $\alpha_s$ or $n_f$ outside the HELLN tables) instead of terminating, hanging or ignoring it
- py: Propagate integration errors with the absolute value of the weights in all rotations and products of operators and in the application to PDFs, they could become negative. Errors no longer cancel, so they are in general larger than before
- py: Fix the order of the operators in `ekobox.utils.ekos_product`: the initial EKO now acts before the final one
- Improve tar extraction method. Thank you Dilanka Kaushal Hewage (@r3vpwnx). ([#599](https://github.com/NNPDF/eko/pull/599))
- Support NumPy scalars in runcards and operator headers ([#609](https://github.com/NNPDF/eko/pull/609))

## [0.15.8](https://github.com/NNPDF/eko/compare/v0.15.7...v0.15.8) - 2026-11-10

### Changed
- rust: Move `dekoder` from `yaml-rust2` to `yaml_serde` ([#584](https://github.com/NNPDF/eko/pull/584))

## [0.15.7](https://github.com/NNPDF/eko/compare/v0.15.6...v0.15.7) - 2026-09-16

### Added
- py: Read metadata, theory and operator cards from an EKO archive without extracting operators ([#563](https://github.com/NNPDF/eko/pull/563))

## [0.15.6](https://github.com/NNPDF/eko/compare/v0.15.5...v0.15.6) - 2026-09-08

### Added
- rust: `ekore_py` crate, which exposes `ekore` crate as a Python bindings ([#554](https://github.com/NNPDF/eko/pull/554))

### Fixed
- Fix bug in ad.u.s.as1aem1. Thank you Giovanni Stagnitto (@gstagnit). ([#558](https://github.com/NNPDF/eko/pull/558))

## [0.15.5](https://github.com/NNPDF/eko/compare/v0.15.4...v0.15.5) - 2026-07-22

### Added
- rust: `ekore_capi` crate, which exposes `ekore` crate as a C-ABI for other languages ([#537](https://github.com/NNPDF/eko/pull/537))

### Changed
- rust: Visibility of functions in `ekore` crate changed, `constants.rs` split into 3 files ([#543](https://github.com/NNPDF/eko/pull/543))
- rust: Bumped `rust-version` to 1.85.0, `edition` to 2024 ([#545](https://github.com/NNPDF/eko/pull/545))

## [0.15.4](https://github.com/NNPDF/eko/compare/v0.15.3...v0.15.4) - 2026-06-24

### Changed
- py: Implement support for Python 3.14, dropping Python 3.10 ([#528](https://github.com/NNPDF/eko/pull/528))
- rust: Make maturin a dev-dependency and use it directly for compilation ([#528](https://github.com/NNPDF/eko/pull/528))

### Fixed
- rust: Fix and improve publication of Rust crates ([#522](https://github.com/NNPDF/eko/pull/522))

## [0.15.3](https://github.com/NNPDF/eko/compare/v0.15.2...v0.15.3) - 2026-02-05

### Added
- rust: N3LO unpolarized, space-like anomalous dimensions from FHMRUVV translated ([#443](https://github.com/NNPDF/eko/pull/443))

### Fixed
- py: Fix ad.u.t.as3.singlet. Thank you Yuxun Guo (@yuxunguo). ([#488](https://github.com/NNPDF/eko/pull/488))

### Changed
- py: Drop support for Python 3.9 ([#490](https://github.com/NNPDF/eko/pull/490))

## [0.15.2](https://github.com/NNPDF/eko/compare/v0.15.1...v0.15.2) - 2025-07-14

### Fixed
- py: Remove usage of `ev_op_iterations` from truncated evolution as this is an inconsistent choice ([#459](https://github.com/NNPDF/eko/pull/459))

### Changed
- data: Change version naming for unreleased eko versions from `0.0.0` to `0.0.0-post.{distance}+{commit hash}` ([#448](https://github.com/NNPDF/eko/pull/448)) ([#465](https://github.com/NNPDF/eko/pull/465))
- py: `dump_blocks` and `dump_info` in `ekobox.genpdf.export` now accept paths pointing to the actual output file. The actual output path is now also returned from these functions (soft breaking change) ([#469](https://github.com/NNPDF/eko/pull/469))
- py: Add support for Python 3.13, lift minimum NumPy version to 2 ([#470](https://github.com/NNPDF/eko/pull/470))

## [0.15.1](https://github.com/NNPDF/eko/compare/v0.15.0...v0.15.1) - 2025-03-20

### Fixed
- py: Fix Python release workflow by explicitly downloading the test data
- py: Resolve files in output to actually edit the true file

## [0.15.0](https://github.com/NNPDF/eko/compare/v0.14.6...v0.15.0) - 2025-03-06
