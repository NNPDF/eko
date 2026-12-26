"""Collection of singlet EKOs."""

import numba as nb
import numpy as np

from .. import hell

from ekore import anomalous_dimensions as ad

from .. import beta
from . import EvoMethods
from . import as4_evolution_integrals as as4_ei
from . import evolution_integrals as ei


@nb.njit(cache=True)
def lo_exact(gamma_singlet, a1, a0, beta):
    """Singlet leading order exact EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions

    Returns
    -------
    numpy.ndarray
        singlet leading order exact EKO
    """
    return ad.exp_matrix_2D(gamma_singlet[0] * ei.j12(a1, a0, beta[0]))[0]


@nb.njit(cache=True)
def nlo_decompose(gamma_singlet, j01, j11):
    """Singlet next-to-leading order decompose EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    j01 : float
        |LO|-|NLO| evolution integral
    j11 : float
        |NLO|-|NLO| evolution integral

    Returns
    -------
    numpy.ndarray
        singlet next-to-leading order decompose EKO
    """
    return ad.exp_matrix_2D(gamma_singlet[0] * j01 + gamma_singlet[1] * j11)[0]


@nb.njit(cache=True)
def nlo_decompose_exact(gamma_singlet, a1, a0, beta):
    """Singlet next-to-leading order decompose-exact EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions

    Returns
    -------
    numpy.ndarray
        singlet next-to-leading order decompose-exact EKO
    """
    beta0 = beta[0]
    b_vec = [betas / beta0 for betas in beta]
    return nlo_decompose(
        gamma_singlet,
        ei.j13_exact(a1, a0, beta0, b_vec),
        ei.j23_exact(a1, a0, beta0, b_vec),
    )


@nb.njit(cache=True)
def nlo_decompose_expanded(gamma_singlet, a1, a0, beta):
    """Singlet next-to-leading order decompose-expanded EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions

    Returns
    -------
    numpy.ndarray
        singlet next-to-leading order decompose-expanded EKO
    """
    beta0 = beta[0]
    b_vec = [betas / beta0 for betas in beta]
    return nlo_decompose(
        gamma_singlet,
        ei.j13_expanded(a1, a0, beta0, b_vec),
        ei.j23_expanded(a1, a0, beta0),
    )


@nb.njit(cache=True)
def nnlo_decompose(gamma_singlet, j02, j12, j22):
    """Singlet next-to-next-to-leading order decompose EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    j02 : float
        LO-NNLO evolution integral
    j12 : float
        NLO-NNLO evolution integral
    j22 : float
        NNLO-NNLO evolution integral

    Returns
    -------
    numpy.ndarray
        singlet next-to-next-to-leading order decompose EKO
    """
    return ad.exp_matrix_2D(
        gamma_singlet[0] * j02 + gamma_singlet[1] * j12 + gamma_singlet[2] * j22
    )[0]


@nb.njit(cache=True)
def nnlo_decompose_exact(gamma_singlet, a1, a0, beta):
    """Singlet next-to-next-to-leading order decompose-exact EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions

    Returns
    -------
    numpy.ndarray
        singlet next-to-next-to-leading order decompose-exact EKO
    """
    beta0 = beta[0]
    b_vec = [betas / beta0 for betas in beta]
    return nnlo_decompose(
        gamma_singlet,
        ei.j14_exact(a1, a0, beta0, b_vec),
        ei.j24_exact(a1, a0, beta0, b_vec),
        ei.j34_exact(a1, a0, beta0, b_vec),
    )


@nb.njit(cache=True)
def nnlo_decompose_expanded(gamma_singlet, a1, a0, beta):
    """Singlet next-to-next-to-leading order decompose-expanded EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions

    Returns
    -------
    numpy.ndarray
        singlet next-to-next-to-leading order decompose-expanded EKO
    """
    beta0 = beta[0]
    b_vec = [betas / beta0 for betas in beta]
    return nnlo_decompose(
        gamma_singlet,
        ei.j14_expanded(a1, a0, beta0, b_vec),
        ei.j24_expanded(a1, a0, beta0, b_vec),
        ei.j34_expanded(a1, a0, beta0),
    )


@nb.njit(cache=True)
def n3lo_decompose(gamma_singlet, j03, j13, j23, j33):
    """Singlet |N3LO| decompose EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    j03 : float
        |LO|-|N3LO| evolution integral
    j13 : float
        |NLO|-|N3LO| evolution integral
    j23 : float
        |NNLO|-|N3LO| evolution integral
    j33 : float
        |N3LO|-|N3LO| evolution integral

    Returns
    -------
    numpy.ndarray
        singlet |N3LO| decompose EKO
    """
    return ad.exp_matrix_2D(
        gamma_singlet[0] * j03
        + gamma_singlet[1] * j13
        + gamma_singlet[2] * j23
        + gamma_singlet[3] * j33
    )[0]


@nb.njit(cache=True)
def n3lo_decompose_exact(gamma_singlet, a1, a0, nf):
    """Singlet |N3LO| decompose-exact EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    nf : int
        number of active flavors

    Returns
    -------
    numpy.ndarray
        singlet |N3LO| decompose-exact EKO
    """
    beta0 = beta.beta_qcd((2, 0), nf)
    b_list = [
        beta.b_qcd((3, 0), nf),
        beta.b_qcd((4, 0), nf),
        beta.b_qcd((5, 0), nf),
    ]
    roots = as4_ei.roots(b_list)
    j12 = ei.j12(a1, a0, beta0)
    j13 = as4_ei.j13_exact(a1, a0, beta0, b_list, roots)
    j23 = as4_ei.j23_exact(a1, a0, beta0, b_list, roots)
    j33 = as4_ei.j33_exact(a1, a0, beta0, b_list, roots)
    return n3lo_decompose(
        gamma_singlet, as4_ei.j03_exact(j12, j13, j23, j33, b_list), j13, j23, j33
    )


@nb.njit(cache=True)
def n3lo_decompose_expanded(gamma_singlet, a1, a0, nf):
    """Singlet |N3LO| decompose-expanded EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    nf : int
        number of active flavors

    Returns
    -------
    numpy.ndarray
        singlet |N3LO| decompose-expanded EKO
    """
    beta0 = beta.beta_qcd((2, 0), nf)
    b_list = [
        beta.b_qcd((3, 0), nf),
        beta.b_qcd((4, 0), nf),
        beta.b_qcd((5, 0), nf),
    ]
    j12 = ei.j12(a1, a0, beta0)
    j13 = as4_ei.j13_expanded(a1, a0, beta0, b_list)
    j23 = as4_ei.j23_expanded(a1, a0, beta0, b_list)
    j33 = as4_ei.j33_expanded(a1, a0, beta0)
    return n3lo_decompose(
        gamma_singlet, as4_ei.j03_expanded(j12, j13, j23, j33, b_list), j13, j23, j33
    )


# NOTE (HELL): without resummation `use_hell` is None, on which numba removes
# the corresponding branches at compile time: see eko/hell.py for the reason.
# NOTE (HELL): caching stays ON -- the small-x bridge (eko.hell) reaches
# HELLN through numba ExternalFunction symbols (resolved by name at
# library-load time), which, unlike ctypes/cffi-ABI pointers, are fully
# compatible with numba's on-disk cache.
@nb.njit(cache=True)
def eko_iterate(
    gamma_singlet, a1, a0, beta_vec, order, ev_op_iterations, n=0j, nf=0, use_hell=None
):
    """Singlet |NLO|, |NNLO| or |N3LO| iterated (exact) EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta_vec : list
        list of the values of the beta functions
    order : tuple(int,int)
        perturbative order
    ev_op_iterations : int
        number of evolution steps
    n : complex
        Mellin variable (standard eko convention; needed to evaluate the
        a_s-dependent |HELL| correction inside the iteration)
    nf : int
        number of active flavors (table selection is done at
        initialisation, the value here is informational)
    use_hell : float or None
        highest :math:`a_s` at which to add the |NLL| small-x resummed
        correction from |HELL| (see :mod:`eko.hell`)

    Returns
    -------
    numpy.ndarray
        singlet iterated (exact) EKO
    """
    a_steps = np.geomspace(a0, a1, 1 + ev_op_iterations)
    # This is the innermost loop of the exact solution: the 2x2 matrices are
    # spelled out in order not to allocate them (and all the intermediate
    # ones) at each step. The exponential is the one of `ad.exp_matrix_2D`.
    e_qq, e_qg, e_gq, e_gg = 1.0 + 0j, 0j, 0j, 1.0 + 0j
    al = a_steps[0]
    for ah in a_steps[1:]:
        a_half = (ah + al) / 2.0
        delta_a = ah - al
        g_qq = g_qg = g_gq = g_gg = 0j
        beta_summed = 0.0
        for i in range(order[0]):
            power = a_half**i
            g_qq += gamma_singlet[i][0, 0] * power
            g_qg += gamma_singlet[i][0, 1] * power
            g_gq += gamma_singlet[i][1, 0] * power
            g_gg += gamma_singlet[i][1, 1] * power
            beta_summed += beta_vec[i] * a_half ** (i + 1)
        if use_hell is not None:
            if a_half <= use_hell:
                # HELL provides the resummed-minus-expanded remainder
                # Delta_n P(N, a_s) matched to fo = order[0]-1 (1 = NLO,
                # 2 = NNLO, 3 = N3LO), as a function of the PHYSICAL alpha_s
                # (all orders included, hence inside the a_s loop).
                # Conventions:
                #  * HELL's Mellin variable has the small-x pole at N = 0,
                #    one unit below eko's (1708.07510 eqs. 2.40/4.28):
                #    evaluate at n - 1;
                #  * dp returns (dPgg, dPgq, dPqg, dPqq, dKhg, dKhq) as
                #    physical splitting-function corrections, i.e.
                #    df/dlnmu2 += dP.f, while eko's gamma is defined by
                #    df/dlnmu2 = -gamma(a).f: subtract;
                #  * the g_ij here are gamma(a)/a (one power of a is
                #    cancelled against beta_summed): divide dP by a_half.
                dp_vec = hell.dp(
                    order[0] - 1, 4.0 * np.pi * a_half, n.real - 1.0, n.imag
                )
                g_gg -= dp_vec[0] / a_half
                g_gq -= dp_vec[1] / a_half
                g_qg -= dp_vec[2] / a_half
                g_qq -= dp_vec[3] / a_half
        step = delta_a / beta_summed
        g_qq *= step
        g_qg *= step
        g_gq *= step
        g_gg *= step
        # eigenvalues
        diff = g_qq - g_gg
        det = np.sqrt(diff * diff + 4.0 * g_qg * g_gq)
        lambda_p = 0.5 * (g_qq + g_gg + det)
        lambda_m = 0.5 * (g_qq + g_gg - det)
        # exponential
        exp_p = np.exp(lambda_p) / det
        exp_m = np.exp(lambda_m) / det
        k_qq = exp_p * (g_qq - lambda_m) - exp_m * (g_qq - lambda_p)
        k_gg = exp_p * (g_gg - lambda_m) - exp_m * (g_gg - lambda_p)
        k_qg = (exp_p - exp_m) * g_qg
        k_gq = (exp_p - exp_m) * g_gq
        # path ordering: later steps to the left
        e_qq, e_qg, e_gq, e_gg = (
            k_qq * e_qq + k_qg * e_gq,
            k_qq * e_qg + k_qg * e_gg,
            k_gq * e_qq + k_gg * e_gq,
            k_gq * e_qg + k_gg * e_gg,
        )
        al = ah
    e = np.empty((2, 2), dtype=np.complex128)
    e[0, 0] = e_qq
    e[0, 1] = e_qg
    e[1, 0] = e_gq
    e[1, 1] = e_gg
    return e


@nb.njit(cache=True)
def r_vec(gamma_singlet, beta, ev_op_max_order, order, is_exact):
    r"""Compute singlet R vector for perturbative mode.

    .. math::
        \frac{d}{da_s} \dSV{1}{a_s} &= \frac{\mathbf R (a_s)}{a_s} \cdot \dSV{1}{a_s}\\
        \mathbf R (a_s) &= \sum\limits_{k=0} a_s^k \mathbf R_{k}

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    beta : list
        list of the values of the beta functions
    ev_op_max_order : tuple(int,int)
        perturbative expansion order of U
    order : tuple(int,int)
       perturbative order
    is_exact : boolean
        fill up r-vector?

    Returns
    -------
    np.ndarray
        R vector
    """
    r = np.zeros(
        (ev_op_max_order[0] + 1, 2, 2), dtype=np.complex128
    )  # k = 0 .. max_order
    beta0 = beta[0]
    # fill explicit elements
    r[0] = gamma_singlet[0] / beta0
    if order[0] > 1:
        b1 = beta[1] / beta0
        r[1] = gamma_singlet[1] / beta0 - b1 * r[0]
    if order[0] > 2:
        b2 = beta[2] / beta0
        r[2] = gamma_singlet[2] / beta0 - b1 * r[1] - b2 * r[0]
    if order[0] > 3:
        b3 = beta[3] / beta0
        r[3] = gamma_singlet[3] / beta0 - b1 * r[2] - b2 * r[1] - b3 * r[0]
    # fill rest
    if is_exact:
        if order[0] == 2:
            for kk in range(2, ev_op_max_order[0]):
                r[kk] = -b1 * r[kk - 1]
        elif order[0] == 3:
            for kk in range(3, ev_op_max_order[0]):
                r[kk] = -b1 * r[kk - 1] - b2 * r[kk - 2]
        elif order[0] == 4:
            for kk in range(4, ev_op_max_order[0] + 1):
                r[kk] = -b1 * r[kk - 1] - b2 * r[kk - 2] - b3 * r[kk - 3]
    return r


@nb.njit(cache=True)
def u_vec(r, ev_op_max_order):
    r"""Compute the elements of the singlet U vector.

    .. math::
        \ESk{n}{a_s}{a_s^0} &= \mathbf U (a_s) \ESk{0}{a_s}{a_s^0} {\mathbf U}^{-1} (a_s^0)\\
        \mathbf U (a_s) &= \mathbf I + \sum\limits_{k=1} a_s^k \mathbf U_k

    Parameters
    ----------
    r : numpy.ndarray
        singlet R vector
    ev_op_max_order : tuple(int,int)
        perturbative expansion order of U

    Returns
    -------
    numpy.ndarray
        U vector
    """
    u = np.zeros((ev_op_max_order[0], 2, 2), np.complex128)  # k = 0 .. max_order
    # init
    u[0] = np.identity(2, np.complex128)
    _, r_p, r_m, e_p, e_m = ad.exp_matrix_2D(r[0])
    e_p = np.ascontiguousarray(e_p)
    e_m = np.ascontiguousarray(e_m)
    for kk in range(1, ev_op_max_order[0]):
        # compute R'
        rp = np.zeros((2, 2), dtype=np.complex128)
        for jj in range(kk):
            rp += np.ascontiguousarray(r[kk - jj]) @ u[jj]
        # now compose U
        u[kk] = (
            (e_m @ rp @ e_m + e_p @ rp @ e_p) / kk
            + ((e_p @ rp @ e_m) / (r_m - r_p + kk))
            + ((e_m @ rp @ e_p) / (r_p - r_m + kk))
        )
    return u


@nb.njit(cache=True)
def sum_u(uvec, a):
    r"""Sum up the actual U operator.

    .. math::
        \mathbf U (a_s) = \mathbf I + \sum\limits_{k=1} a_s^k \mathbf U_k

    Parameters
    ----------
    uvec : numpy.ndarray
        U vector (elements)
    a : float
        strong coupling

    Returns
    -------
    numpy.ndarray
        sum
    """
    p = 1.0
    res = np.zeros((2, 2), dtype=np.complex128)
    for uk in uvec:
        res += p * uk
        p *= a
    # alternative implementation:
    # al_vec = al**(np.arange(len(uk)))
    # ul = np.sum(al_vec * uk.T,-1).T
    return res


@nb.njit(cache=True)
def eko_perturbative(
    gamma_singlet, a1, a0, beta, order, ev_op_iterations, ev_op_max_order, is_exact
):
    """Singlet |NLO|,|NNLO| or |N3LO| perturbative EKO, depending on which r is
    passed.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions
    order : tuple(int,int)
        perturbative order
    ev_op_iterations : int
        number of evolution steps
    ev_op_max_order : tuple(int,int)
        perturbative expansion order of U
    is_exact : boolean
        fill up r-vector?

    Returns
    -------
    numpy.ndarray
        singlet perturbative EKO
    """
    r = r_vec(gamma_singlet, beta, ev_op_max_order, order, is_exact)
    uk = u_vec(r, ev_op_max_order)
    e = np.identity(2, np.complex128)
    # iterate elements
    a_steps = np.geomspace(a0, a1, 1 + ev_op_iterations)
    al = a_steps[0]
    for ah in a_steps[1:]:
        e0 = lo_exact(gamma_singlet, ah, al, beta)
        uh = sum_u(uk, ah)
        ul = sum_u(uk, al)
        # join elements
        ek = np.ascontiguousarray(uh) @ np.ascontiguousarray(e0) @ np.linalg.inv(ul)
        e = ek @ e
        al = ah
    return e


@nb.njit(cache=True)
def eko_truncated(gamma_singlet, a1, a0, beta, order):
    """Singlet |NLO|, |NNLO| or |N3LO| truncated EKO.

    Parameters
    ----------
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    beta : list
        list of the values of the beta functions
    order : tuple(int,int)
        perturbative order

    Returns
    -------
    numpy.ndarray
        singlet truncated EKO
    """
    r = r_vec(gamma_singlet, beta, order, order, False)
    u = u_vec(r, order)
    u1 = np.ascontiguousarray(u[1])
    e0 = np.ascontiguousarray(lo_exact(gamma_singlet, a1, a0, beta))
    e = e0
    if order[0] >= 2:
        e += a1 * u1 @ e0 - a0 * e0 @ u1
    if order[0] >= 3:
        u2 = np.ascontiguousarray(u[2])
        e += +(a1**2) * u2 @ e0 - a1 * a0 * u1 @ e0 @ u1 + a0**2 * e0 @ (u1 @ u1 - u2)
    if order[0] >= 4:
        u3 = np.ascontiguousarray(u[3])
        e += (
            +(a1**3) * u3 @ e0
            - a1**2 * a0 * u2 @ e0 @ u1
            + a1 * a0**2 * u1 @ e0 @ (u1 @ u1 - u2)
            - a0**3 * e0 @ (u1 @ u1 @ u1 - u1 @ u2 - u2 @ u1 + u3)
        )
    return e


# NOTE (HELL): cache stays ON -- see eko_iterate above.
@nb.njit(cache=True)
def dispatcher(  # pylint: disable=too-many-return-statements
    order,
    method,
    gamma_singlet,
    a1,
    a0,
    nf,
    ev_op_iterations,
    ev_op_max_order,
    n=0j,
    use_hell=None,
):
    """Determine used kernel and call it.

    In LO we always use the exact solution.

    Small-x resummation (``use_hell``, see :mod:`eko.hell`) is only
    available for the ``iterate-*`` methods: the resummed correction
    depends on :math:`a_s` to all orders, so it must be evaluated inside
    a discretized path-ordering; the closed-form and expanded methods
    cannot accommodate it and raise.  It also requires order >= NLO
    (the |NLL| resummation is matched to NLO, NNLO or N3LO)

    Parameters
    ----------
    order :  tuple(int,int)
        perturbative order
    method : int
        method
    gamma_singlet : numpy.ndarray
        singlet anomalous dimensions matrices
    a1 : float
        target coupling value
    a0 : float
        initial coupling value
    nf : int
        number of active flavors
    ev_op_iterations : int
        number of evolution steps
    ev_op_max_order : tuple(int,int)
        perturbative expansion order of U

    Returns
    -------
    numpy.ndarray
        singlet EKO
    """
    betalist = [beta.beta_qcd((2 + i, 0), nf) for i in range(order[0])]
    # for SV expanded we still fall in here, but we don't need to do anything
    if a1 == a0:
        return np.eye(len(gamma_singlet[0]), dtype=np.complex128)

    if use_hell is not None:
        if use_hell and method not in [
            EvoMethods.ITERATE_EXACT,
            EvoMethods.ITERATE_EXPANDED,
        ]:
            raise NotImplementedError(
                "small-x resummation is only implemented for iterate-* methods"
            )
        if use_hell and order[0] == 1:
            raise NotImplementedError(
                "small-x resummation requires at least NLO evolution"
            )

    # use always exact in LO
    if order[0] == 1:
        return lo_exact(gamma_singlet, a1, a0, betalist)

    # Common method for NLO and NNLO
    if method in [EvoMethods.ITERATE_EXACT, EvoMethods.ITERATE_EXPANDED]:
        return eko_iterate(
            gamma_singlet, a1, a0, betalist, order, ev_op_iterations, n, nf, use_hell
        )
    if method == EvoMethods.PERTURBATIVE_EXACT:
        return eko_perturbative(
            gamma_singlet,
            a1,
            a0,
            betalist,
            order,
            ev_op_iterations,
            ev_op_max_order,
            True,
        )
    if method == EvoMethods.PERTURBATIVE_EXPANDED:
        return eko_perturbative(
            gamma_singlet,
            a1,
            a0,
            betalist,
            order,
            ev_op_iterations,
            ev_op_max_order,
            False,
        )
    if method in [EvoMethods.TRUNCATED, EvoMethods.ORDERED_TRUNCATED]:
        return eko_truncated(gamma_singlet, a1, a0, betalist, order)
    # These methods are scattered for nlo and nnlo
    if method == EvoMethods.DECOMPOSE_EXACT:
        if order[0] == 2:
            return nlo_decompose_exact(gamma_singlet, a1, a0, betalist)
        if order[0] == 3:
            return nnlo_decompose_exact(gamma_singlet, a1, a0, betalist)
        return n3lo_decompose_exact(gamma_singlet, a1, a0, nf)
    if method == EvoMethods.DECOMPOSE_EXPANDED:
        if order[0] == 2:
            return nlo_decompose_expanded(gamma_singlet, a1, a0, betalist)
        if order[0] == 3:
            return nnlo_decompose_expanded(gamma_singlet, a1, a0, betalist)
        return n3lo_decompose_expanded(gamma_singlet, a1, a0, nf)
    raise NotImplementedError("Selected method is not implemented")
