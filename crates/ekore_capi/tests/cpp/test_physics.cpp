#include <ekore_cppapi.hpp>
#include <complex>
#include <stdexcept>

namespace api = ekore::capi;

static void check(const char *name, std::complex<double> value,
                  std::complex<double> expected, double tolerance = 1e-12) {
  if (!(std::abs(value - expected) <= tolerance))
    throw std::runtime_error(name);
}

int main() {
  // At N=1, evolution and heavy-flavor matching conserve quark number.
  // Use the same tolerances as the C tests for the approximate two-loop terms.
  api::Cache first({1., 0.});
  check("QCD non-singlet", api::ad_us_gamma_ns_qcd(2, PID_NSM, first, 3).at(1),
        0., 2e-6);
  check("mixed non-singlet",
        api::ad_us_gamma_ns_qed(1, 1, PID_NSM_U, first, 3).at(3), 0., 1e-5);
  check("non-singlet matching", api::ome_us_A_non_singlet(2, first, 3, 0.).at(4),
        0., 1e-14);
  check("axial current", api::ad_ps_gamma_ns_qcd(2, PID_NSP, first, 3).at(1),
        0., 2e-6);
  check("helicity", api::ad_ps_gamma_singlet_qcd(1, first, 3).at(1), 0.);

  // At N=2 the incoming gluon's momentum is shared among the outgoing flavors.
  api::Cache second({2., 0.});
  const auto qcd = api::ad_us_gamma_singlet_qcd(1, second, 3);
  const api::MatrixView gamma(qcd, 2);
  check("gluon momentum", gamma(0, 1) + gamma(1, 1), 0.);
  const auto ome = api::ome_us_A_singlet(1, second, 3, 3.);
  const api::MatrixView matching(ome, 3);
  check("heavy-gluon matching", matching(2, 0), 2.);
  check("matching momentum", matching(0, 0) + matching(1, 0) + matching(2, 0), 0.);

  // Plane (0,1) is pure QED. For u,d,s the mean squared charge is 2/9.
  const auto qed = api::ad_us_gamma_singlet_qed(0, 1, second, 3);
  const api::MatrixView singlet(qed, 4);
  check("photon momentum", singlet(1, 1, 1) + singlet(1, 2, 1), 0.);
  const auto valence = api::ad_us_gamma_valence_qed(0, 1, second, 3);
  check("QED valence", api::MatrixView(valence, 2)(1, 0, 0), 16. / 27.);

  // The LO gluon-quark entry at N=i also tests the imaginary part across the ABI.
  api::Cache imaginary({0., 1.});
  check("complex gluon-quark", api::ad_us_gamma_singlet_qcd(1, imaginary, 3).at(2),
        {4. / 3., -4. / 3.});
}
