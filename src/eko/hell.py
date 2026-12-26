r"""Bridge to the |HELL| library for small-x (|NLL| |BFKL|) resummation.
First implementation by Giovanni Stagnitto, with the help of Claude.

This module connects eko to HELLN, the N-space incarnation of the library
`HELL <https://www.roma1.infn.it/~bonvini/hell/>`, which provides the
resummed contributions to the singlet splitting-function matrix,
:math:`\Delta_n P_{ij}(N, a_s)` matched to (N)NLO, and to the
heavy-quark matching functions, :math:`\Delta K_{hg}` (and
:math:`\Delta K_{hq} = C_F/C_A\,\Delta K_{hg}`).

HELLN is C++ and lives *outside* eko: the user compiles the thin C shim
in ``extras/hell/`` against their HELLN installation once
(``HELLN_DIR=... bash extras/hell/build_shim.sh``) and wires it up::

    import eko

    eko.hell.configure(
        shim="/path/to/eko/extras/hell/libhell_shim.so",
        data="/path/to/HELLN/data",
    )
    theory_card.smallx_res = 1  # the physics switch lives in the card
    eko.solve(theory_card, operator_card, path)

The *physics* switch is the theory-card field ``smallx_res`` (0 = off,
1 = NLL); :func:`configure` only wires up the library (paths are process
configuration, not physics).

Implementation notes (see also extras/hell/README.md):

* The bridge uses :class:`numba.types.ExternalFunction`: the shim
  symbols are referenced *by name* and resolved by LLVM from libraries
  loaded with :func:`llvmlite.binding.load_library_permanently`.  Unlike
  ctypes/cffi-ABI function pointers, this keeps every kernel fully
  **numba-cacheable** (verified: no caching warnings, ``.nbi/.nbc``
  written), and it needs no compiled python extension.
* numba resolves the module-level :data:`dp` when it compiles the calling
  kernels, and stores the outcome in its on-disk cache. Therefore the
  kernels are called with ``use_hell=None`` without resummation and with a
  number otherwise (the highest :math:`a_s` at which it is applied): these are different types for numba, i.e.
  separate entries in the cache, and for the former the branch with the
  resummation (and any reference to the library) is removed at compile time
  (which works only for conditions of the form ``use_hell is not None``).
  The latter is only used once the library is loaded, either by
  :func:`configure` or at import, when the environment variable
  ``EKO_HELL_SHIM`` points to the shim. So fixed-order and resummed
  computations can share processes and caches, in any order. Until the
  library is loaded :data:`dp` is a stub, which raises.
* The resummed corrections are **singlet only**: HELL provides
  :math:`\Delta P_+` and :math:`\Delta P_{qg}`, from which the 2x2
  matrix follows via the colour-charge relations (1708.07510 eq. 4.41).
  The quark entry is pure-singlet, so the non-singlet sectors keep
  their exact solutions.  In the unified (QED) evolution the same 2x2
  is embedded into the (g, gamma, Sigma, Sigma_Delta) block; the photon
  row/column receive nothing, and so does :math:`\Sigma_\Delta`: eko
  defines it as :math:`n_d/n_u\,\Sigma_u - \Sigma_d`, which a
  flavour-democratic source cancels exactly.
* HELL's Mellin variable has its small-x pole at :math:`N = 0`, one
  unit below eko's convention (1708.07510 eqs. 2.40, 4.28): every call
  passes ``N - 1``.
"""

import ctypes
import logging
import os

import numba as nb
import numpy as np
from llvmlite import binding as _llvm
from numba import types as nbtypes

logger = logging.getLogger(__name__)

_ACTIVE = False
_DSO = None
# arguments of `configure`, to repeat it in worker processes
_SETTINGS = {"shim": None, "data": None, "damping": None}

# ---- numba-side externals (symbols resolved at load time by name) ----
_c_dp = nbtypes.ExternalFunction(
    "hell_shim_dp",
    nbtypes.intc(nbtypes.intc, nbtypes.float64, nbtypes.float64, nbtypes.float64),
)
_c_get = nbtypes.ExternalFunction(
    "hell_shim_get", nbtypes.float64(nbtypes.intc, nbtypes.intc)
)


@nb.njit(cache=True)
def _dp_real(fo, as_phys, n_re, n_im):  # pragma: no cover - needs the DSO
    """Evaluate HELLN at one point (library-backed implementation).

    Parameters
    ----------
    fo : int
        matched fixed order (1 = |NLO|, 2 = |NNLO|, 3 = |N3LO|)
    as_phys : float
        physical strong coupling :math:`\\alpha_s` (NOT :math:`a_s/4\\pi`)
    n_re : float
        real part of the Mellin variable, already shifted to HELL's
        convention (pole at N = 0, i.e. pass ``N - 1``)
    n_im : float
        imaginary part of the (shifted) Mellin variable

    Returns
    -------
    numpy.ndarray
        complex128[6]: (dPgg, dPgq, dPqg, dPqq, dKhg, dKhq)
    """
    if _c_dp(fo, as_phys, n_re, n_im) != 0:
        raise ValueError(
            "hell: evaluation failed (alpha_s out of range or no tables loaded)"
        )
    out = np.empty(6, dtype=np.complex128)
    for i in range(6):
        out[i] = complex(_c_get(i, 0), _c_get(i, 1))
    return out


@nb.njit(cache=True)
def _dp_stub(fo, _as_phys, _n_re, _n_im):
    """Fail when the bridge is used without :func:`configure`."""
    # numba needs a return value
    if fo is not None:
        raise RuntimeError("hell: resummation requested before eko.hell.configure")
    return np.full(6, np.nan, dtype=np.complex128)


#: numba-callable evaluator used by the kernels; rebound to
#: :func:`_dp_real` once the shim library is loaded.
dp = _dp_stub


def is_active():
    """Return whether the HELL bridge has been wired up.

    Returns
    -------
    bool
        True after a successful :func:`configure`.
    """
    return _ACTIVE


def _load_shim(shim):
    """Load the shim both for LLVM (kernels) and ctypes (python side)."""
    global _DSO, dp
    # LLVM: makes hell_shim_* resolvable by name inside jitted kernels
    _llvm.load_library_permanently(str(shim))
    # ctypes: python-side calls (string arguments, initialisation)
    dso = ctypes.CDLL(str(shim))
    dso.hell_shim_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    dso.hell_shim_load.restype = ctypes.c_int
    dso.hell_shim_init_nf.argtypes = [ctypes.c_int]
    dso.hell_shim_init_nf.restype = ctypes.c_int
    try:
        dso.hell_shim_alphas_limit.argtypes = [ctypes.c_int]
        dso.hell_shim_alphas_limit.restype = ctypes.c_double
    except AttributeError as err:
        raise RuntimeError(
            f"hell: {shim} is outdated, rebuild it with extras/hell/build_shim.sh"
        ) from err
    _DSO = dso
    _SETTINGS["shim"] = str(shim)
    dp = _dp_real


def configure(shim=None, data=None, damping=(2, 4)):
    """Wire up the HELLN shim.

    Must be called before the first resummed computation of the process. If
    ``EKO_HELL_SHIM`` was set the library is already bound and only ``data``
    is needed here.

    Parameters
    ----------
    shim : str or None
        path to ``libhell_shim.so`` (see ``extras/hell/build_shim.sh``);
        None = already loaded via the ``EKO_HELL_SHIM`` environment
        variable
    data : str
        path to the HELLN data tables (the ``data/`` directory of the
        HELLN installation)
    damping : tuple(int, int)
        the :math:`(1-x)^{k}(1-\\sqrt{x})^{j}` damping of the resummed
        contributions (1708.07510 eq. 4.41); the HELL default is (2, 4)
    """
    global _ACTIVE
    if _DSO is None:
        if shim is None:
            raise RuntimeError(
                "hell: no shim loaded -- pass shim=... or set EKO_HELL_SHIM"
            )
        _load_shim(shim)
    if data is None:
        raise RuntimeError("hell: the HELLN data-table path is required")
    # HELLN terminates the process if it does not find its tables
    if not os.path.isdir(data):
        raise RuntimeError(f"hell: the HELLN data-table path {data} does not exist")
    if _DSO.hell_shim_load(str(data).encode(), damping[0], damping[1]) != 0:
        raise RuntimeError(f"hell: cannot initialise shim with data path {data}")
    _ACTIVE = True
    _SETTINGS.update(data=str(data), damping=tuple(damping))
    logger.info("hell: small-x NLL resummation wired up (data=%s)", data)


def init_nf(nf):
    """Load (or select) the HELLN tables for ``nf`` active flavours.

    Called by :meth:`eko.evolution_operator.Operator.integrate` before
    the integration pool is created, so forked workers inherit the
    tables.  Table construction is cached per nf inside the shim.

    Parameters
    ----------
    nf : int
        number of active flavours of the segment (for a matching
        operator: the flavours *below* the threshold)
    """
    if not _ACTIVE:
        raise RuntimeError("hell: init_nf called before configure")
    if _DSO.hell_shim_init_nf(int(nf)) != 0:
        raise RuntimeError(
            f"hell: cannot initialise HELLN tables for nf={nf} "
            f"from {_SETTINGS['data']} (missing or incompatible files)"
        )


def a_s_max():
    """Return the highest :math:`a_s` in the tables loaded by :func:`init_nf`."""
    # stay inside also after the conversion to alpha_s in the kernels
    return _DSO.hell_shim_alphas_limit(1) / (4.0 * np.pi) * (1.0 - 1e-12)


def check_couplings(nf, a_s, a_s_fallback=None):
    """Check that all couplings are inside the tables loaded by :func:`init_nf`.

    HELLN terminates the process otherwise.

    Parameters
    ----------
    nf : int
        number of flavours, for the error message
    a_s : numpy.ndarray
        values of :math:`a_s = \\alpha_s / 4\\pi`
    a_s_fallback : float or None
        value starting from which couplings above the tables are accepted,
        since fixed order is used there; None = never

    Returns
    -------
    int
        number of couplings for which fixed order has to be used
    """
    low, high = (_DSO.hell_shim_alphas_limit(i) for i in (0, 1))
    a_s = np.asarray(a_s)
    alphas = 4.0 * np.pi * a_s
    if a_s_fallback is None:
        above = np.full(a_s.shape, False)
    else:
        above = (a_s > a_s_max()) & (a_s >= a_s_fallback)
    # written such that NaN is refused
    if not np.all((alphas >= low) & (above | (alphas <= high)) & np.isfinite(alphas)):
        raise ValueError(
            f"hell: alpha_s in [{alphas.min():.4f}, {alphas.max():.4f}] is needed, but "
            f"the tables for nf={nf} cover only [{low:.4f}, {high:.4f}]"
            + (
                ""
                if a_s_fallback is None
                else " and fixed order is allowed only for alpha_s >= "
                f"{4.0 * np.pi * a_s_fallback:.4f}"
            )
        )
    return int(np.sum(above))


def check_fallback(points):
    """Check the points below which fixed order is allowed.

    Parameters
    ----------
    points : list(tuple(float, int)) or None
        scale and number of flavours, as in the theory card

    Returns
    -------
    dict
        squared scale for each number of flavours
    """
    scales = {}
    for mu, nf in points or []:
        if not (np.isfinite(mu) and mu > 0.0):
            raise ValueError(f"smallx_fixed_order_below: invalid scale {mu}")
        if nf in scales:
            raise ValueError(f"smallx_fixed_order_below: nf={nf} is given twice")
        scales[nf] = mu**2
    return scales


def check_settings(smallx_res, order, polarized, time_like):
    """Check whether the resummation is requested and available.

    Parameters
    ----------
    smallx_res : int or None
        switch in the theory card
    order : tuple(int, int)
        perturbative order of the evolution
    polarized : bool
        is polarized evolution?
    time_like : bool
        is time-like evolution?

    Returns
    -------
    bool
        is the resummation requested?
    """
    if smallx_res not in (None, 0, 1):
        raise ValueError(f"smallx_res has to be 0 or 1 (NLL), got {smallx_res}")
    if not smallx_res:
        return False
    if polarized or time_like:
        raise NotImplementedError(
            "small-x resummation is only available for unpolarized space-like evolution"
        )
    if not 2 <= order[0] <= 4:
        raise NotImplementedError(
            "small-x resummation requires NLO, NNLO or N3LO evolution in QCD"
        )
    return True


def warn_n3lo_scheme(order, matching_order):
    """Warn about the mixed scheme of resummed computations at |N3LO|.

    The resummation is in the Q0MSbar scheme, which differs from MSbar starting
    from this order (see ``extras/hell/README.md``).
    """
    if order[0] == 4 or matching_order[0] == 3:
        logger.warning(
            "hell: at N3LO the resummation (Q0MSbar) and the fixed order (MSbar) are "
            "in different schemes, which affects the NLL accuracy at small x"
        )


def worker_args(nf):
    """Collect the arguments of :func:`init_worker`."""
    return (dict(_SETTINGS), nf)


def init_worker(settings, nf):
    """Set up the bridge in a worker process, unless it is inherited."""
    if _ACTIVE:
        return
    configure(**settings)
    init_nf(nf)


# automatic wiring at import: with EKO_HELL_SHIM set, the real bridge is
# bound before any kernel can be compiled -- no ordering constraint and
# a numba cache that is consistent by construction.
_env_shim = os.environ.get("EKO_HELL_SHIM")
if _env_shim:  # pragma: no cover - environment dependent
    _load_shim(_env_shim)
    logger.info("hell: shim preloaded from EKO_HELL_SHIM=%s", _env_shim)
