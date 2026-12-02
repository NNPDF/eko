#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <ekore_capi.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ekore::capi {
using Result = std::vector<std::complex<double>>;
static_assert(sizeof(ComplexF64) == sizeof(std::complex<double>) &&
              alignof(ComplexF64) == alignof(std::complex<double>));

class Cache {
  std::unique_ptr<::Cache, decltype(&::cache_delete)> ptr_;

public:
  explicit Cache(std::complex<double> n)
      : ptr_(::cache_new(n.real(), n.imag()), &::cache_delete) {}
  Cache(Cache &&) noexcept = default;
  Cache &operator=(Cache &&) noexcept = default;
  Cache(const Cache &) = delete;
  Cache &operator=(const Cache &) = delete;

  ::Cache *get() {
    if (!ptr_)
      throw std::invalid_argument("empty Mellin cache");
    return ptr_.get();
  }
};

// A stack of square row-major matrices. Axis 0 may index flavors or orders.
class MatrixView {
  const Result &values_;
  std::size_t dim_;

public:
  MatrixView(const Result &values, std::size_t dim)
      : values_(values), dim_(dim) {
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
template <class Fill> Result evaluate(std::size_t len, int nf, Fill fill) {
  if (len == 0)
    throw std::invalid_argument("unsupported perturbative order");
  if (nf < 1 || nf > 6)
    throw std::invalid_argument("expected 1 to 6 active flavors");
  // Both types have the same representation but distinct aliasing rules.
  std::vector<ComplexF64> raw(len);
  fill(raw.data());
  Result values;
  values.reserve(len);
  for (auto z : raw)
    values.emplace_back(z.re, z.im);
  return values;
}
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

inline Result
ad_us_gamma_ns_qcd(std::size_t qcd, int mode, Cache &cache, int nf,
                   const std::array<std::uint8_t, 3> &variation = {}) {
  const auto len = ::ad_us_gamma_ns_qcd_result_len(qcd);
  detail::check_qcd_mode(mode);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_ns_qcd(qcd, mode, cache.get(), nf, variation.data(), out);
  });
}

inline Result
ad_us_gamma_singlet_qcd(std::size_t qcd, Cache &cache, int nf,
                        const std::array<std::uint8_t, 4> &variation = {}) {
  const auto len = ::ad_us_gamma_singlet_qcd_result_len(qcd);
  detail::check_singlet(qcd, nf);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_singlet_qcd(qcd, cache.get(), nf, variation.data(), out);
  });
}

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

inline Result
ad_us_gamma_singlet_qed(std::size_t qcd, std::size_t qed, Cache &cache, int nf,
                        const std::array<std::uint8_t, 7> &variation = {}) {
  const auto len = ::ad_us_gamma_singlet_qed_result_len(qcd, qed);
  detail::check_singlet(qcd, nf);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_singlet_qed(qcd, qed, cache.get(), nf, variation.data(), out);
  });
}

inline Result
ad_us_gamma_valence_qed(std::size_t qcd, std::size_t qed, Cache &cache, int nf,
                        const std::array<std::uint8_t, 3> &variation = {}) {
  const auto len = ::ad_us_gamma_valence_qed_result_len(qcd, qed);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_us_gamma_valence_qed(qcd, qed, cache.get(), nf, variation.data(), out);
  });
}

inline Result ad_ps_gamma_ns_qcd(std::size_t qcd, int mode, Cache &cache,
                                 int nf) {
  const auto len = ::ad_ps_gamma_ns_qcd_result_len(qcd);
  detail::check_qcd_mode(mode);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_ps_gamma_ns_qcd(qcd, mode, cache.get(), nf, out);
  });
}

inline Result ad_ps_gamma_singlet_qcd(std::size_t qcd, Cache &cache, int nf) {
  const auto len = ::ad_ps_gamma_singlet_qcd_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ad_ps_gamma_singlet_qcd(qcd, cache.get(), nf, out);
  });
}

inline Result ome_us_A_singlet(std::size_t qcd, Cache &cache, int nf,
                               double log_ratio) {
  const auto len = ::ome_us_A_singlet_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ome_us_A_singlet(qcd, cache.get(), nf, log_ratio, out);
  });
}

inline Result ome_us_A_non_singlet(std::size_t qcd, Cache &cache, int nf,
                                   double log_ratio) {
  const auto len = ::ome_us_A_non_singlet_result_len(qcd);
  return detail::evaluate(len, nf, [&](ComplexF64 *out) {
    ::ome_us_A_non_singlet(qcd, cache.get(), nf, log_ratio, out);
  });
}
} // namespace ekore::capi
