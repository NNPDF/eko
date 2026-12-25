// check_shim.cc -- compare the fast evaluation in hell_shim.cc with HELLN.
// Run through check_shim.sh.

#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "hell-N.hh"

extern "C" {
int hell_shim_load(const char*, int, int);
int hell_shim_init_nf(int);
int hell_shim_dp(int, double, double, double);
double hell_shim_get(int, int);
double hell_shim_alphas_limit(int);
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[2]) == "--reject") {
    // the nf = 4 tables in this directory have to be refused, the others not
    for (int sqrt = 3; sqrt <= 4; sqrt++) {
      if (hell_shim_load(argv[1], 2, sqrt)) return 2;
      if (hell_shim_init_nf(5) != 0 || hell_shim_init_nf(4) == 0) return 1;
      if (hell_shim_dp(2, 0.2, 0.9, 0.5) == 0 || !std::isnan(hell_shim_get(0, 0))) return 1;
    }
    return 0;
  }
  if (argc != 2) return 2;
  const std::string data = argv[1];
  const int dampings[2][2] = {{2, 4}, {2, 3}};
  std::mt19937 gen(1);
  std::uniform_real_distribution<double> uni(0., 1.);
  long bad = 0, tot = 0;
  double worst = 0.;
  for (const auto& d : dampings) {
    // twice: the second time everything is cached
    for (int round = 0; round < 2; round++) {
      for (int nf = 3; nf <= 5; nf++) {
        if (hell_shim_load(data.c_str(), d[0], d[1]) || hell_shim_init_nf(nf)) return 2;
        HELLN::HELLNnf ref(nf, HELLN::NLL, data);
        std::vector<double> as;
        ref.GetAvailableAlphas(as);
        if (hell_shim_alphas_limit(0) != as.front() || hell_shim_alphas_limit(1) != as.back() ||
            hell_shim_dp(2, 0.999 * as.front(), 0.9, 0.5) == 0 ||
            hell_shim_dp(2, 1.001 * as.back(), 0.9, 0.5) == 0) {
          std::printf("wrong limits in alpha_s for nf=%d\n", nf);
          return 1;
        }
        for (int i = 0; i < 60; i++) {
          // points on the Talbot path used by eko, N - 1
          const double logx = -20. * uni(gen), theta = 0.9 * M_PI * uni(gen) + 1e-3;
          const dcomplex N =
              6.4 / (0.1 - logx) * dcomplex(theta / std::tan(theta), theta);
          for (int j = 0; j < 12; j++) {
            // the matching order changes at fixed N; include nodes and edges
            const int fo = 1 + int(3 * uni(gen));
            const double a = j == 0   ? as.front()
                             : j == 1 ? as.back()
                             : j == 2 ? as[as.size() / 2]
                                      : as.front() + (as.back() - as.front()) * uni(gen);
            dcomplex dK;
            HELLN::sqmatrix<dcomplex> m =
                ref.DeltaP(a, N, static_cast<HELLN::Order>(fo), &dK);
            const dcomplex exp[6] = {m.gg(), m.gq(), m.qg(), m.qq(), dK, 4. / 9. * dK};
            hell_shim_dp(fo, a, N.real(), N.imag());
            for (int k = 0; k < 6; k++) {
              const dcomplex val(hell_shim_get(k, 0), hell_shim_get(k, 1));
              const double diff = std::abs(val - exp[k]);
              tot++;
              // tiny values are affected by cancellations, in HELLN as well
              if (std::abs(exp[k]) > 1e-5) worst = std::max(worst, diff / std::abs(exp[k]));
              if (!(diff <= 1e-6 * std::abs(exp[k]) + 1e-11)) {
                if (bad++ < 5)
                  std::printf("nf=%d fo=%d as=%g N-1=(%g,%g) [%d]: %g instead of %g\n", nf,
                              fo, a, N.real(), N.imag(), k, std::abs(val), std::abs(exp[k]));
              }
            }
          }
        }
      }
    }
  }
  std::printf("%ld values, %ld wrong, largest relative difference %.1e\n", tot, bad, worst);
  return bad ? 1 : 0;
}
