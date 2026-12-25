//////////////////////////////////////////////////////////////////////
// hell_shim.cc -- minimal C shim between eko (python/numba, via ctypes)
// and the HELLN library (small-x resummed splitting functions and
// heavy-quark matching functions, arXiv:1708.07510).
//
// Design constraints (see extras/hell/README.md):
//  * numba can call ctypes functions from nopython code ONLY with
//    scalar arguments/returns -- no complex numbers, no strings, no
//    arrays.  Hence the compute-then-get pattern: hell_shim_dp()
//    evaluates everything for one (order, a_s, N) point and stores it;
//    hell_shim_get() returns one real scalar at a time.
//  * String arguments (the data path) are only needed at
//    initialisation, which happens from plain python -- so
//    hell_shim_load() may take a char*.
//  * One HELLNnf instance per nf is cached (table construction reads
//    ~MB of data and dominates otherwise; same design as eMELA's
//    HellnEngine).  hell_shim_init_nf() switches the active nf.
//  * HELLN's damping parameters are file-scope globals of the library
//    (HELLN::_damping/_dampingsqrt, read at evaluation time); they are
//    (re)stamped in hell_shim_load().  This is single-thread safe; eko
//    parallelises with multiprocessing (fork), where each worker gets
//    its own copy of the whole state -- load/init BEFORE the pool
//    forks (eko does: Operator.integrate initialises before creating
//    the pool).
//
// Build: see build_shim.sh (compiles HELLN from its source tree, or
// links an installed libhell-N.a if it was built with -fPIC).
//////////////////////////////////////////////////////////////////////

#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "hell-N.hh"

namespace {

  std::string g_datapath;
  std::map<int, std::shared_ptr<HELLN::HELLNnf>> g_cache;
  HELLN::HELLNnf* g_cur = nullptr;

  // last evaluated point: DeltaP entries + matching functions
  // idx: 0 = dPgg, 1 = dPgq, 2 = dPqg, 3 = dPqq, 4 = dKhg, 5 = dKhq
  dcomplex g_val[6];

  ////////////////////////////////////////////////////////////////////
  // Fast evaluation of HELLN::HELLNnf::DeltaP.
  //
  // HELLN interpolates its tables in alpha_s with a cubic polynomial on
  // four neighbouring nodes.  On each node the N dependence is
  //   sum_{n=0..8} d_n f(N + n/2),  f(N) = -sum_k c_k (-1/N)^(k+1),
  // for the default damping (2,4).  eko calls with the same N for all
  // the alpha_s steps of an evolution, hence
  //  * f is evaluated with the Horner scheme for the three functions
  //    (Pgg, Pqg, Khg) together, instead of calling complex pow();
  //  * the values on the alpha_s nodes are kept until N changes.
  // The fixed-order matching terms (all but NNLO) are still taken from
  // HELLN: they are proportional to a power of alpha_s, see fo_terms.
  ////////////////////////////////////////////////////////////////////

  typedef std::array<dcomplex, 3> values;  // Pgg, Pqg, Khg

  struct FastTables {
    std::vector<double> alphas;
    // per node: coefficients [k][function]; empty = not read yet
    std::vector<std::vector<std::array<double, 3>>> coeffs;
    // cache for the current N
    dcomplex N;
    std::vector<char> known;
    std::vector<values> val;
    int fo_known;  // matching order for which fo_val is known, or -1
    values fo_val;
  };
  std::map<int, FastTables> g_fast;
  FastTables* g_tab = nullptr;  // nullptr = use HELLN directly
  int g_nf = 0;

  // table file name, as in HELLN (see sas() in hell-N.cc)
  std::string table_name(int nf, double as) {
    std::ostringstream os;
    os << g_datapath << "/NLL/Ntable_NLL_nf" << nf << "_alphas"
       << (as < 0.01 ? "000" : as < 0.1 ? "00" : as < 1. ? "0" : "")
       << int(1000 * as) << ".table";
    return os.str();
  }

  // Returns false if the table is not usable. The checks have to be at least
  // as strict as the ones of HELLN, which is bypassed by the fast evaluation.
  bool read_table(int nf, int i, FastTables& t) {
    const std::string name = table_name(nf, t.alphas[i]);
    std::ifstream in(name.c_str());
    std::string version;
    int ncoeff;
    if (!(in >> version >> ncoeff) || ncoeff < 0) {
      std::cerr << "hell_shim: cannot read table " << name << std::endl;
      return false;
    }
    if (version != VERSIONN) {
      std::cerr << "hell_shim: table " << name << " has version " << version
                << ", but HELLN needs " << VERSIONN << std::endl;
      return false;
    }
    std::vector<std::array<double, 3>> c(ncoeff + 1);
    for (auto& row : c)
      if (!(in >> row[0] >> row[1] >> row[2])) {
        std::cerr << "hell_shim: table " << name << " is incomplete" << std::endl;
        return false;
      }
    t.coeffs[i] = c;
    return true;
  }

  // Read all tables, i.e. before eko forks its workers.  They are checked for
  // any damping, since HELLN aborts the process (possibly a worker, on which
  // eko waits forever) when it comes across a bad one.
  bool init_fast(int nf, HELLN::HELLNnf& h) {
    FastTables t;
    h.GetAvailableAlphas(t.alphas);
    const size_t n = t.alphas.size();
    if (n < 4) return false;
    t.coeffs.resize(n);
    for (size_t i = 0; i < n; i++)
      if (!read_table(nf, i, t)) return false;
    t.known.assign(n, 0);
    t.val.resize(n);
    t.N = std::numeric_limits<double>::quiet_NaN();
    t.fo_known = -1;
    g_fast[nf] = t;
    return true;
  }

  void eval_node(FastTables& t, int i) {
    static const double damp[9] = {1, -4, 4, 4, -10, 4, 4, -4, 1};
    const auto& c = t.coeffs[i];
    double re[3] = {0, 0, 0}, im[3] = {0, 0, 0};
    for (int n = 0; n < 9; n++) {
      // z = -1/(N + n/2)
      const double x = t.N.real() + n / 2., y = t.N.imag();
      const double d = x * x + y * y;
      const double zr = -x / d, zi = y / d;
      double sr[3] = {0, 0, 0}, si[3] = {0, 0, 0};
      for (int k = int(c.size()) - 1; k >= 0; k--) {
        for (int f = 0; f < 3; f++) {
          const double tr = sr[f] + c[k][f];
          sr[f] = tr * zr - si[f] * zi;
          si[f] = tr * zi + si[f] * zr;
        }
      }
      for (int f = 0; f < 3; f++) {
        re[f] -= damp[n] * sr[f];
        im[f] -= damp[n] * si[f];
      }
    }
    for (int f = 0; f < 3; f++) t.val[i][f] = dcomplex(re[f], im[f]);
    t.known[i] = 1;
  }

  // Power of alpha_s of the terms HELLN adds to match to fo (for Pgg and
  // Pqg; one less for Khg); 0 = no such terms.  LO has two powers.
  int fo_power(int fo) { return fo == 1 ? 3 : fo == 3 ? 4 : 0; }

  values from_helln(int fo, double as, dcomplex N) {
    dcomplex dKhg;
    HELLN::sqmatrix<dcomplex> m =
        g_cur->DeltaP(as, N, static_cast<HELLN::Order>(fo), &dKhg);
    return values{{m.gg(), m.qg(), dKhg}};
  }

  // Returns false when the point has to be computed by HELLN.
  bool fast_dp(int fo, double as, dcomplex N, values& out) {
    if (!g_tab || fo == 0) return false;
    FastTables& t = *g_tab;
    const std::vector<double>& a = t.alphas;
    const int n = a.size();
    if (N != t.N) {
      t.N = N;
      t.known.assign(n, 0);
      t.fo_known = -1;
    }
    // bracket as in HELLNnf::alphas_interpolation
    int k = 0;
    while (k < n - 1 && as >= a[k + 1]) k++;
    if (k == 0) k++;
    if (k == n - 1) k -= 2;
    if (k == n - 2) k -= 1;
    out = values{{0., 0., 0.}};
    for (int i = k - 1; i < k + 3; i++) {
      if (!t.known[i]) eval_node(t, i);
      double w = 1.;
      for (int j = k - 1; j < k + 3; j++)
        if (j != i) w *= (as - a[j]) / (a[i] - a[j]);
      for (int f = 0; f < 3; f++) out[f] += w * t.val[i][f];
    }
    const int power = fo_power(fo);
    if (power) {
      if (t.fo_known != fo) {
        // the difference to NNLO is a pure power of alpha_s: get its
        // coefficient at the largest alpha_s, to have it as precise as possible
        const double ref = a[n - 1];
        const values with = from_helln(fo, ref, N);
        const values without = from_helln(HELLN::NNLO, ref, N);
        for (int f = 0; f < 3; f++)
          t.fo_val[f] = (with[f] - without[f]) / std::pow(ref, f < 2 ? power : power - 1);
        t.fo_known = fo;
      }
      double pw = std::pow(as, power - 1);
      out[2] += pw * t.fo_val[2];
      pw *= as;
      out[0] += pw * t.fo_val[0];
      out[1] += pw * t.fo_val[1];
    }
    return true;
  }

}  // namespace

extern "C" {

int hell_shim_init_nf(int nf);

// Store the data-table directory and the damping parameters.
// Returns 0 on success.  Must be called before hell_shim_init_nf.
int hell_shim_load(const char* datapath, int damping, int dampingsqrt) {
  const std::string path = datapath ? datapath : "";
  if (path != g_datapath) {
    // the HELLN objects hold the old tables: drop them, hell_shim_init_nf
    // has to be called again (until then hell_shim_dp returns NaN)
    g_cur = nullptr;
    g_cache.clear();
  }
  g_datapath = path;
  HELLN::_damping = damping;
  HELLN::_dampingsqrt = dampingsqrt;
  // damping and tables may have changed
  g_fast.clear();
  g_tab = nullptr;
  if (g_nf && g_cur && !g_datapath.empty()) hell_shim_init_nf(g_nf);
  return g_datapath.empty() ? 1 : 0;
}

// Select (and lazily construct) the tables for nf active flavours.
// NLL is the only log order provided by the tables we use (as in
// MELA/eMELA).  Returns 0 on success, 1 if any file is missing or not
// usable (HELLNnf by itself aborts/exits).
int hell_shim_init_nf(int nf) {
  auto it = g_cache.find(nf);
  if (it == g_cache.end()) {
    // HELLN exits (successfully!) if the index is missing
    const std::string index = g_datapath + "/NLL_nf" + std::to_string(nf) + ".info";
    if (!std::ifstream(index.c_str()).good()) {
      std::cerr << "hell_shim: cannot read index " << index << std::endl;
      g_cur = nullptr;
      g_tab = nullptr;
      return 1;
    }
    auto ptr = std::make_shared<HELLN::HELLNnf>(nf, HELLN::NLL, g_datapath);
    g_cache[nf] = ptr;
    g_cur = ptr.get();
  } else {
    g_cur = it->second.get();
  }
  if (!g_cur) return 1;
  g_nf = nf;
  g_tab = nullptr;
  if (g_fast.count(nf) == 0 && !init_fast(nf, *g_cur)) {
    // do not use HELLN either: hell_shim_dp returns NaN
    g_cache.erase(nf);
    g_cur = nullptr;
    return 1;
  }
  // the fast evaluation is written for the default damping
  if (HELLN::_damping == 2 && HELLN::_dampingsqrt == 4) g_tab = &g_fast[nf];
  return 0;
}

// Lower (0) or upper (1) limit in alpha_s of the current tables.
double hell_shim_alphas_limit(int upper) {
  if (!g_cur) return std::numeric_limits<double>::quiet_NaN();
  const std::vector<double>& a = g_fast[g_nf].alphas;
  return upper ? a.back() : a.front();
}

// Evaluate DeltaP (2x2, matched to fixed order fo: 1 = NLO, 2 = NNLO,
// 3 = N3LO) and the heavy-quark matching functions DeltaKhg / DeltaKhq
// at (a_s, N), storing the six complex results for hell_shim_get().
// Returns 0 on success, 1 for an unsupported fo or alpha_s outside the
// tables (results set to NaN instead of letting HELLN exit() the process).
//
//  * as is the PHYSICAL alpha_s (not a_s/4pi).
//  * (n_re, n_im) is the Mellin variable IN HELL'S CONVENTION: the
//    small-x pole sits at N = 0, i.e. one unit below the standard
//    Mellin variable used by eko (pass N_std - 1; see
//    arXiv:1708.07510 eqs. (2.40), (4.28) and the caller comments).
//  * DeltaP column-charge structure: dPgq = CF/CA dPgg,
//    dPqq = CF/CA dPqg (ibid. eq. (4.41)); dKhq = CF/CA dKhg
//    (ibid. eq. (2.28)) -- as returned by HELLN itself.
int hell_shim_dp(int fo, double as, double n_re, double n_im) {
  const dcomplex N(n_re, n_im);
  if (fo < 0 || fo > 3 || !g_cur || !(as >= hell_shim_alphas_limit(0)) ||
      !(as <= hell_shim_alphas_limit(1))) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 6; i++) g_val[i] = dcomplex(nan, nan);
    return 1;
  }
  values v;
  if (!fast_dp(fo, as, N, v)) v = from_helln(fo, as, N);
  const double cfca = 4.0 / 9.0;  // CF/CA for SU(3)
  g_val[0] = v[0];
  g_val[1] = cfca * v[0];
  g_val[2] = v[1];
  g_val[3] = cfca * v[1];
  g_val[4] = v[2];
  g_val[5] = cfca * v[2];
  return 0;
}

// Return one real scalar of the last hell_shim_dp evaluation.
// idx: 0 dPgg, 1 dPgq, 2 dPqg, 3 dPqq, 4 dKhg, 5 dKhq; im: 0 real, 1 imag.
double hell_shim_get(int idx, int im) {
  if (idx < 0 || idx > 5) return 0.0;
  return im ? g_val[idx].imag() : g_val[idx].real();
}

}  // extern "C"
