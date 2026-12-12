#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <ekore_capi.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ekore::capi {

// Towers have the same flat, row-major order as the generated C header.
using Result = std::vector<std::complex<double>>;
static_assert(sizeof(ComplexF64) == sizeof(std::complex<double>) &&
              alignof(ComplexF64) == alignof(std::complex<double>));

/// Own the harmonic sums for one complex Mellin moment. A calculation may
/// populate the cache, so use a separate instance for each worker.
class Cache {
  std::unique_ptr<::Cache, decltype(&::cache_delete)> ptr_;

public:
  explicit Cache(std::complex<double> n)
      : ptr_(::cache_new(n.real(), n.imag()), &::cache_delete) {}

  /// Borrow the C handle. Ownership stays with this move-only cache.
  ::Cache *get() {
    if (!ptr_)
      throw std::invalid_argument("empty Mellin cache");
    return ptr_.get();
  }
};

/// Borrow a tower of square matrices. Keep the vector alive while using the
/// view. Indices are zero based: (plane, outgoing flavor, incoming flavor).
/// Omitting the plane selects the first matrix. In a QCD × QED tower the plane
/// index is qcd_power * (order_qed + 1) + qed_power.
class MatrixView {
  const Result &values_;
  std::size_t dim_;

public:
  MatrixView(const Result &values, std::size_t dim)
      : values_(values), dim_(dim) {
    // Check before multiplying so even an oversized dimension cannot wrap.
    if (dim == 0 || dim > values.size() / dim || values.size() % (dim * dim))
      throw std::invalid_argument("incompatible matrix dimensions");
  }
  MatrixView(const Result &&, std::size_t) = delete;
  const std::complex<double> &operator()(std::size_t plane, std::size_t out,
                                         std::size_t in) const {
    if (plane >= values_.size() / (dim_ * dim_) || out >= dim_ || in >= dim_)
      throw std::out_of_range("matrix index");
    return values_[(plane * dim_ + out) * dim_ + in];
  }
  const std::complex<double> &operator()(std::size_t out,
                                         std::size_t in) const {
    return (*this)(0, out, in);
  }
};

namespace detail {
// The largest tower is the 4 by 4 singlet including both zero powers.
// Use C objects for the foreign writes: matching size and alignment alone do
// not permit writing through a ComplexF64* into a vector of std::complex.
constexpr std::size_t max_length =
    4 * 4 * (MAX_ORDER_QCD + 1) * (MAX_ORDER_QED + 1);

template <class Fill> Result evaluate(std::size_t len, int nf, Fill fill) {
  if (len == 0 || len > max_length)
    throw std::invalid_argument("unsupported perturbative order");
  if (nf < 1 || nf > 6)
    throw std::invalid_argument("expected 1 to 6 active flavors");
  std::array<ComplexF64, max_length> raw;
  // Rust borrows the requested prefix as an initialized mutable slice.
  std::fill_n(raw.begin(), len, ComplexF64{});
  fill(raw.data());
  Result values;
  values.reserve(len);
  for (std::size_t i = 0; i < len; ++i)
    values.emplace_back(raw[i].re, raw[i].im);
  return values;
}

// The length queries only validate orders. Check the remaining restrictions
// before calling Rust, where an unsupported mode can abort across the C ABI.
inline void check_qcd_mode(int mode) {
  if (mode != PID_NSP && mode != PID_NSM && mode != PID_NSV)
    throw std::invalid_argument("unknown QCD non-singlet mode");
}

inline void check_qed_mode(int mode) {
  if (mode != PID_NSP_U && mode != PID_NSP_D && mode != PID_NSM_U &&
      mode != PID_NSM_D)
    throw std::invalid_argument(
        "expected a flavor-specific QED non-singlet mode");
}

inline void check_singlet(std::size_t qcd, int nf) {
  if (qcd == 4 && (nf < 3 || nf > 5))
    throw std::invalid_argument("N3LO singlet supports 3 to 5 active flavors");
}
} // namespace detail

// The optional N3LO variation arrays default to the central prediction.
// Their fixed lengths match the number of entries read by each C function.

/// Unpolarized QCD non-singlet for PID_NSP, PID_NSM or PID_NSV.
inline Result
ad_us_gamma_ns_qcd(std::size_t qcd, int mode, Cache &cache, int nf,
                   const std::array<std::uint8_t, 3> &variation = {}) {
  const auto len = ::ad_us_gamma_ns_qcd_result_len(qcd);
  detail::check_qcd_mode(mode);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_ns_qcd(qcd, mode, cache.get(), nf, variation.data(), out);
  });
}

/// Unpolarized QCD singlet in the (quark singlet, gluon) basis.
inline Result
ad_us_gamma_singlet_qcd(std::size_t qcd, Cache &cache, int nf,
                        const std::array<std::uint8_t, 4> &variation = {}) {
  const auto len = ::ad_us_gamma_singlet_qcd_result_len(qcd);
  detail::check_singlet(qcd, nf);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_singlet_qcd(qcd, cache.get(), nf, variation.data(), out);
  });
}

/// Mixed non-singlet. Use a charge-specific PID ending in _U or _D.
inline Result
ad_us_gamma_ns_qed(std::size_t qcd, std::size_t qed, int mode, Cache &cache,
                   int nf, const std::array<std::uint8_t, 3> &variation = {}) {
  const auto len = ::ad_us_gamma_ns_qed_result_len(qcd, qed);
  detail::check_qed_mode(mode);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_ns_qed(qcd, qed, mode, cache.get(), nf, variation.data(),
                         out);
  });
}

/// Mixed 4 by 4 singlet matrices, including the zero powers of QCD and QED.
inline Result
ad_us_gamma_singlet_qed(std::size_t qcd, std::size_t qed, Cache &cache, int nf,
                        const std::array<std::uint8_t, 7> &variation = {}) {
  const auto len = ::ad_us_gamma_singlet_qed_result_len(qcd, qed);
  detail::check_singlet(qcd, nf);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_singlet_qed(qcd, qed, cache.get(), nf, variation.data(), out);
  });
}

/// Mixed 2 by 2 valence matrices, with the QED power varying fastest.
inline Result
ad_us_gamma_valence_qed(std::size_t qcd, std::size_t qed, Cache &cache, int nf,
                        const std::array<std::uint8_t, 3> &variation = {}) {
  const auto len = ::ad_us_gamma_valence_qed_result_len(qcd, qed);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_valence_qed(qcd, qed, cache.get(), nf, variation.data(), out);
  });
}

/// Polarized QCD non-singlet through the requested order (LO or NLO).
inline Result ad_ps_gamma_ns_qcd(std::size_t qcd, int mode, Cache &cache,
                                 int nf) {
  const auto len = ::ad_ps_gamma_ns_qcd_result_len(qcd);
  detail::check_qcd_mode(mode);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_ps_gamma_ns_qcd(qcd, mode, cache.get(), nf, out);
  });
}

/// Polarized 2 by 2 QCD singlet matrices through LO or NLO.
inline Result ad_ps_gamma_singlet_qcd(std::size_t qcd, Cache &cache, int nf) {
  const auto len = ::ad_ps_gamma_singlet_qcd_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_ps_gamma_singlet_qcd(qcd, cache.get(), nf, out);
  });
}

/// Singlet matching (3 by 3) at log_ratio = ln(mu_F² / m²).
inline Result ome_us_A_singlet(std::size_t qcd, Cache &cache, int nf,
                               double log_ratio) {
  const auto len = ::ome_us_A_singlet_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ome_us_A_singlet(qcd, cache.get(), nf, log_ratio, out);
  });
}

/// Non-singlet matching (2 by 2) at log_ratio = ln(mu_F² / m²).
inline Result ome_us_A_non_singlet(std::size_t qcd, Cache &cache, int nf,
                                   double log_ratio) {
  const auto len = ::ome_us_A_non_singlet_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ome_us_A_non_singlet(qcd, cache.get(), nf, log_ratio, out);
  });
}
} // namespace ekore::capi
