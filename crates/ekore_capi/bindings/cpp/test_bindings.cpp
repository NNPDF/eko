#include "ekore_capi.hpp"
#include <fstream>
#include <iostream>
#include <string>
#include <type_traits>
#include <utility>

namespace api = ekore::capi;
using api::Result;
static_assert(!std::is_copy_constructible_v<api::Cache>);
static_assert(!std::is_copy_assignable_v<api::Cache>);
static_assert(std::is_nothrow_move_constructible_v<api::Cache>);

struct Case {
  std::string sector;
  double re, im;
  int nf, qcd, qed, mode;
  std::size_t length;

  Result evaluate(api::Cache &cache) const {
    if (sector == "ad_us_gamma_ns_qcd")
      return api::ad_us_gamma_ns_qcd(qcd, mode, cache, nf, {1, 2, 0});
    if (sector == "ad_us_gamma_singlet_qcd")
      return api::ad_us_gamma_singlet_qcd(qcd, cache, nf, {2, 0, 1, 2});
    if (sector == "ad_us_gamma_ns_qed")
      return api::ad_us_gamma_ns_qed(qcd, qed, mode, cache, nf, {1, 2, 0});
    if (sector == "ad_us_gamma_singlet_qed")
      return api::ad_us_gamma_singlet_qed(qcd, qed, cache, nf,
                                          {2, 0, 1, 2, 1, 2, 0});
    if (sector == "ad_us_gamma_valence_qed")
      return api::ad_us_gamma_valence_qed(qcd, qed, cache, nf, {1, 2, 0});
    if (sector == "ad_ps_gamma_ns_qcd")
      return api::ad_ps_gamma_ns_qcd(qcd, mode, cache, nf);
    if (sector == "ad_ps_gamma_singlet_qcd")
      return api::ad_ps_gamma_singlet_qcd(qcd, cache, nf);
    if (sector == "ome_us_A_singlet")
      return api::ome_us_A_singlet(qcd, cache, nf, 0.75);
    if (sector == "ome_us_A_non_singlet")
      return api::ome_us_A_non_singlet(qcd, cache, nf, 0.75);
    throw std::runtime_error("unknown fixture sector: " + sector);
  }
};

template <class Error, class F> void expect_error(F test) {
  try {
    test();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error("expected exception");
}

void edges() {
  api::Cache first({2.3, 1.7});
  auto cache = std::move(first);
  expect_error<std::invalid_argument>(
      [&] { api::ad_ps_gamma_singlet_qcd(1, first, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_ns_qcd(0, PID_NSP, cache, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_ps_gamma_singlet_qcd(3, cache, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ome_us_A_singlet(3, cache, 3, 0.); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_valence_qed(4, 3, cache, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_ns_qed(1, 1, PID_NSP, cache, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_ps_gamma_ns_qcd(1, PID_NSP_D, cache, 3); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_singlet_qed(4, 2, cache, 6); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_singlet_qcd(4, cache, 6); });
  expect_error<std::invalid_argument>(
      [&] { api::ad_us_gamma_singlet_qcd(1, cache, 0); });
  const auto result = api::ad_ps_gamma_singlet_qcd(2, cache, 3);
  api::MatrixView view(result, 2);
  if (view(1, 0) != result[2] || view(1, 0, 1) != result[5])
    throw std::runtime_error("matrix stride");
  expect_error<std::out_of_range>([&] { view(0, 2, 0); });
  expect_error<std::invalid_argument>(
      [&] { api::MatrixView invalid(result, 0); });
}

int main(int argc, char **argv) try {
  edges();
  if (argc != 2)
    throw std::runtime_error("expected fixture path");
  std::ifstream input(argv[1]);
  input.exceptions(std::ios::failbit | std::ios::badbit);
  Case c{};
  std::size_t cases = 0;
  while (input >> c.sector && c.sector != "end") {
    input >> c.re >> c.im >> c.nf >> c.qcd >> c.qed >> c.mode >> c.length;
    api::Cache cache({c.re, c.im});
    auto values = c.evaluate(cache);
    if (values.size() != c.length)
      throw std::runtime_error(c.sector + " length");
    for (std::size_t i = 0; i < c.length; ++i) {
      double re, im;
      input >> re >> im;
      const std::complex<double> ref(re, im);
      if (!(std::abs(values[i] - ref) <= 1e-14 * std::abs(ref))) {
        std::cerr << c.sector << " N=" << c.re << "," << c.im << " nf=" << c.nf
                  << " orders=" << c.qcd << "," << c.qed << " mode=" << c.mode
                  << " index=" << i << " expected " << ref << " got "
                  << values[i] << '\n';
        return 1;
      }
    }
    ++cases;
  }
  if (cases != 1404)
    throw std::runtime_error("incomplete fixture");
  std::cout << cases << " cases passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
