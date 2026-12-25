r"""Mellin inversion of a whole output grid point with shared kernels.

The default integration calls :func:`scipy.integrate.quad` once per basis
function and sector element, and each call recomputes the evolution (or
matching) kernel at every quadrature point. Here exactly the same integrals
are computed, i.e. with the same algorithm (QUADPACK's QAGS), interval,
tolerances and limit, but

* QAGS only ever samples the 21-point Kronrod nodes of intervals obtained by
  bisecting the original one: the intervals are kept in a binary tree, shared
  by all integrals living on the same Mellin path;
* on each interval the kernel is computed once, for all the sector elements it
  provides at the same time (e.g. the full singlet matrix);
* the basis function factor is computed once for all sector elements, and the
  exponentials it is made of once for all basis functions.

The compiled part (:func:`advance`) knows nothing about the kernels: whenever
it runs into an interval on which a kernel is missing it returns to python,
which provides it (see :func:`integrate_labels`) and resumes.
"""

import math
from typing import NamedTuple

import numba as nb
import numpy as np
import numpy.typing as npt

from .. import interpolation, mellin

EPMACH = 2.220446049250313e-16
UFLOW = 2.2250738585072014e-308
OFLOW = 1.7976931348623157e308

NODES = 21
# 10-point Gauss weights, Kronrod nodes and weights as in QUADPACK's dqk21
WG = np.array(
    [
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338,
    ]
)
XGK = np.array(
    [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
    ]
)
WGK = np.array(
    [
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
    ]
)

# return codes of `advance`
DONE, NEED_KERNEL, NEED_SPACE = 0, 1, 2


@nb.njit(cache=True)
def interval_nodes(a, b):
    """Kronrod nodes on (a,b): the center, then the (-,+) pairs along `XGK`."""
    us = np.empty(NODES)
    centr = 0.5 * (a + b)
    hlgth = 0.5 * (b - a)
    us[0] = centr
    for j in range(10):
        absc = hlgth * XGK[j]
        us[1 + 2 * j] = centr - absc
        us[2 + 2 * j] = centr + absc
    return us


@nb.njit(cache=True, error_model="numpy")
def qk21(f, a, b):
    """Apply the 21-point Gauss-Kronrod rule, as QUADPACK's dqk21.

    Parameters
    ----------
    f : numpy.ndarray
        integrand at :func:`interval_nodes`
    a, b : float
        interval

    Returns
    -------
    tuple(float)
        result, abserr, resabs, resasc
    """
    hlgth = 0.5 * (b - a)
    dhlgth = abs(hlgth)
    fc = f[0]
    resg = 0.0
    resk = WGK[10] * fc
    resabs = abs(resk)
    for j in range(5):
        jtw = 2 * j + 1
        fval1 = f[1 + 2 * jtw]
        fval2 = f[2 + 2 * jtw]
        fsum = fval1 + fval2
        resg = resg + WG[j] * fsum
        resk = resk + WGK[jtw] * fsum
        resabs = resabs + WGK[jtw] * (abs(fval1) + abs(fval2))
    for j in range(5):
        jtwm1 = 2 * j
        fval1 = f[1 + 2 * jtwm1]
        fval2 = f[2 + 2 * jtwm1]
        fsum = fval1 + fval2
        resk = resk + WGK[jtwm1] * fsum
        resabs = resabs + WGK[jtwm1] * (abs(fval1) + abs(fval2))
    reskh = resk * 0.5
    resasc = WGK[10] * abs(fc - reskh)
    for j in range(10):
        resasc = resasc + WGK[j] * (
            abs(f[1 + 2 * j] - reskh) + abs(f[2 + 2 * j] - reskh)
        )
    result = resk * hlgth
    resabs = resabs * dhlgth
    resasc = resasc * dhlgth
    abserr = abs((resk - resg) * hlgth)
    if resasc != 0.0 and abserr != 0.0:
        abserr = resasc * min(1.0, math.pow(200.0 * abserr / resasc, 1.5))
    if resabs > UFLOW / (50.0 * EPMACH):
        abserr = max(EPMACH * 50.0 * resabs, abserr)
    return result, abserr, resabs, resasc


@nb.njit(cache=True, error_model="numpy")
def qelg(n, epstab, res3la, nres):
    """Epsilon algorithm, as QUADPACK's dqelg.

    Returns
    -------
    tuple
        updated n, result, abserr, updated nres
    """
    starting_n = n
    nres += 1
    abserr = OFLOW
    result = epstab[n]
    if n < 2:
        return n, result, max(abserr, 5.0 * EPMACH * abs(result)), nres
    limexp = 49
    epstab[n + 2] = epstab[n]
    newelm = n // 2
    epstab[n] = OFLOW
    k1 = n
    for i in range(newelm):
        res = epstab[k1 + 2]
        e0 = epstab[k1 - 2]
        e1 = epstab[k1 - 1]
        e2 = res
        e1abs = abs(e1)
        delta2 = e2 - e1
        err2 = abs(delta2)
        tol2 = max(abs(e2), e1abs) * EPMACH
        delta3 = e1 - e0
        err3 = abs(delta3)
        tol3 = max(e1abs, abs(e0)) * EPMACH
        if not (err2 > tol2 or err3 > tol3):
            # e0, e1 and e2 agree within machine accuracy: converged
            result = res
            abserr = max(err2 + err3, 5.0 * EPMACH * abs(result))
            return n, result, abserr, nres
        e3 = epstab[k1]
        epstab[k1] = e1
        delta1 = e1 - e3
        err1 = abs(delta1)
        tol1 = max(e1abs, abs(e3)) * EPMACH
        # two elements very close to each other: omit part of the table
        if err1 <= tol1 or err2 <= tol2 or err3 <= tol3:
            n = i + i
            break
        ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3
        # irregular behaviour: omit part of the table
        if not abs(ss * e1) > 1e-4:
            n = i + i
            break
        res = e1 + 1.0 / ss
        epstab[k1] = res
        k1 -= 2
        error = err2 + abs(res - e2) + err3
        if not error > abserr:
            abserr = error
            result = res
    # shift the table
    if n == limexp:
        n = 2 * (limexp // 2)
    odd = starting_n % 2
    for i in range(newelm + 1):
        epstab[2 * i + odd] = epstab[2 * i + 2 + odd]
    if n != starting_n:
        indx = starting_n - n
        for i in range(n + 1):
            epstab[i] = epstab[indx + i]
    if nres < 4:
        res3la[nres - 1] = result
        abserr = OFLOW
    else:
        abserr = abs(result - res3la[2]) + abs(result - res3la[1])
        abserr = abserr + abs(result - res3la[0])
        res3la[0] = res3la[1]
        res3la[1] = res3la[2]
        res3la[2] = result
    return n, result, max(abserr, 5.0 * EPMACH * abs(result)), nres


@nb.njit(cache=True)
def qpsrt(limit, last, maxerr, elist, iord, nrmax):
    """Maintain the descending ordering of the errors, as QUADPACK's dqpsrt.

    Returns
    -------
    tuple
        updated maxerr, ermax, nrmax
    """
    if last <= 2:
        iord[0] = 0
        iord[1] = 1
        return iord[nrmax], elist[iord[nrmax]], nrmax
    errmax = elist[maxerr]
    while nrmax > 0 and errmax > elist[iord[nrmax - 1]]:
        iord[nrmax] = iord[nrmax - 1]
        nrmax -= 1
    jupbn = limit - last + 2 if last > limit // 2 + 2 else last - 1
    errmin = elist[last - 1]
    # insert errmax top-down
    jbnd = jupbn - 1
    i = nrmax + 1
    while i <= jbnd and not errmax >= elist[iord[i]]:
        iord[i - 1] = iord[i]
        i += 1
    if i > jbnd:
        iord[jbnd] = maxerr
        iord[jupbn] = last - 1
    else:
        # insert errmin bottom-up
        iord[i - 1] = maxerr
        k = jbnd
        for _ in range(i, jbnd + 1):
            if errmin < elist[iord[k]]:
                break
            iord[k + 1] = iord[k]
            k -= 1
        if errmin < elist[iord[k]]:
            iord[k + 1] = last - 1
        else:
            iord[i] = last - 1
    return iord[nrmax], elist[iord[nrmax]], nrmax


class Tree(NamedTuple):
    """Everything known on the bisected intervals of a Mellin path.

    The first dimension of all arrays runs over the intervals.
    """

    a: npt.NDArray
    b: npt.NDArray
    child: npt.NDArray
    """index of the left half (the right one is the next), 0 if not split"""
    n: npt.NDArray
    """Mellin moments at the nodes"""
    jac: npt.NDArray
    """Jacobian of the path at the nodes"""
    facti: npt.NDArray
    r""":math:`(-1)^i i! / N^{i+1}` at the nodes"""
    edge: npt.NDArray
    r""":math:`(-N t)^k e^{N (t - \ln x)}` (node, k) for the most recent area edges t"""
    edge_id: npt.NDArray
    """edges currently stored in `edge`"""
    mom: npt.NDArray
    """interpolation moments (node, power) for the most recent areas"""
    mom_area: npt.NDArray
    """areas currently stored in `mom`"""
    basis: npt.NDArray
    """basis function factor at the nodes for the basis function `basis_id`"""
    basis_id: npt.NDArray
    basis_nonzero: npt.NDArray
    ker: npt.NDArray
    """kernel elements (node, label)"""
    has_ker: npt.NDArray


def allocate(size, n_labels, n_coefs, slots):
    """Allocate a tree for `size` intervals.

    `slots` is the number of areas (and edges) kept at the same time: it has
    to exceed the number of edges of a basis function.
    """
    return Tree(
        a=np.zeros(size),
        b=np.zeros(size),
        child=np.zeros(size, np.int64),
        n=np.zeros((size, NODES), np.complex128),
        jac=np.zeros((size, NODES), np.complex128),
        facti=np.zeros((size, NODES, n_coefs), np.complex128),
        edge=np.zeros((size, slots, NODES, n_coefs), np.complex128),
        edge_id=np.full((size, slots), -1, np.int64),
        mom=np.zeros((size, slots, NODES, n_coefs), np.complex128),
        mom_area=np.full((size, slots), -1, np.int64),
        basis=np.zeros((size, NODES), np.complex128),
        basis_id=np.full(size, -1, np.int64),
        basis_nonzero=np.zeros(size, np.bool_),
        ker=np.zeros((size, NODES, n_labels), np.complex128),
        has_ker=np.zeros((size, n_labels), np.bool_),
    )


def grow(tree):
    """Double the space, keeping the content."""
    _, slots, _, n_coefs = tree.edge.shape
    new = allocate(2 * len(tree.a), tree.ker.shape[2], n_coefs, slots)
    for old_field, new_field in zip(tree, new):
        new_field[: len(old_field)] = old_field
    return new


@nb.njit(cache=True)
def add_interval(tree, iv, a, b, logx, is_singlet):
    """Initialize the interval `iv` to (a,b)."""
    tree.a[iv] = a
    tree.b[iv] = b
    us = interval_nodes(a, b)
    for p in range(NODES):
        path = mellin.Path(us[p], logx, is_singlet)
        n = path.n
        tree.n[iv, p] = n
        tree.jac[iv, p] = path.jac
        for i in range(tree.facti.shape[2]):
            tree.facti[iv, p, i] = math.gamma(i + 1) * pow(-1, i) / pow(n, i + 1)


@nb.njit(cache=True)
def get_edge(tree, iv, edge_id, logx, t):
    """Boundary terms of the integrals over the areas ending or starting at `t`."""
    slot = edge_id % tree.edge.shape[1]
    edge = tree.edge[iv, slot]
    if tree.edge_id[iv, slot] != edge_id:
        tree.edge_id[iv, slot] = edge_id
        for p in range(NODES):
            n = tree.n[iv, p]
            u = n * t
            e = np.exp(n * (t - logx))
            for k in range(edge.shape[1]):
                if np.abs(u) < interpolation._atol_eps and k == 0:
                    edge[p, k] = e
                else:
                    edge[p, k] = pow(-u, k) * e
    return edge


@nb.njit(cache=True)
def get_moments(tree, iv, edge_ids, logx, logxmin, logxmax):
    """Integrals over an area entering :func:`eko.interpolation.log_evaluate_Nx`."""
    slot = edge_ids[0] % tree.mom.shape[1]
    mom = tree.mom[iv, slot]
    if tree.mom_area[iv, slot] != edge_ids[0]:
        tree.mom_area[iv, slot] = edge_ids[0]
        upper = get_edge(tree, iv, edge_ids[1], logx, logxmax)
        # same condition as in `log_evaluate_Nx`
        if logx >= logxmin or np.abs(logx - logxmin) < interpolation._atol_eps:
            lower = np.zeros_like(upper)
        else:
            lower = get_edge(tree, iv, edge_ids[0], logx, logxmin)
        for p in range(NODES):
            tmp = 0j
            for k in range(mom.shape[1]):
                tmp += 1.0 / math.gamma(k + 1) * (upper[p, k] - lower[p, k])
                mom[p, k] = tmp
    return mom


@nb.njit(cache=True)
def compute_basis(tree, iv, j, logx, is_log, areas, edge_ids):
    """Compute the basis function factor of the basis function `j` on `iv`."""
    tree.basis_id[iv] = j
    pj = tree.basis[iv]
    pj[:] = 0.0
    if logx != 0.0:
        if is_log:
            for area, edge_ids in zip(areas, edge_ids):
                logxmax = area[1]
                # same condition as in `log_evaluate_Nx`
                if logx >= logxmax or np.abs(logx - logxmax) < interpolation._atol_eps:
                    continue
                mom = get_moments(tree, iv, edge_ids, logx, area[0], logxmax)
                for p in range(NODES):
                    for i in range(mom.shape[1]):
                        pj[p] += area[2 + i] * tree.facti[iv, p, i] * mom[p, i]
        else:
            for p in range(NODES):
                pj[p] = interpolation.evaluate_Nx(tree.n[iv, p], logx, areas)
    nonzero = False
    prefactor = complex(0.0, -1.0 / np.pi)
    for p in range(NODES):
        if pj[p] != 0.0:
            nonzero = True
            pj[p] = prefactor * pj[p] * tree.jac[iv, p]
    tree.basis_nonzero[iv] = nonzero


@nb.njit(cache=True)
def apply_rule(tree, iv, label, buf):
    """Integrate a kernel element times the basis function factor on `iv`."""
    for p in range(NODES):
        basis = tree.basis[iv, p]
        # as the default integrand: no kernel where the basis function vanishes
        buf[p] = 0.0 if basis == 0.0 else (tree.ker[iv, p, label] * basis).real
    return qk21(buf, tree.a[iv], tree.b[iv])


@nb.njit(cache=True, error_model="numpy")
def qags(tree, size, j, label, logx, is_log, is_singlet, areas, edge_ids, tol):
    """Compute a single integral, as QUADPACK's dqagse.

    Parameters
    ----------
    tree : Tree
        intervals
    size : numpy.ndarray
        number of intervals in use (single element, updated)
    j : int
        basis function
    label : int
        kernel element
    logx : float
        Mellin inversion point
    is_log : bool
        is a logarithmic interpolation
    is_singlet : bool
        is the path the singlet one
    areas : numpy.ndarray
        basis function configuration
    edge_ids : numpy.ndarray
        positions of the area edges in the grid (area, (lower, upper))
    tol : tuple
        epsabs, epsrel, limit

    Returns
    -------
    tuple
        return code, interval with a missing kernel, result, error estimate
    """
    epsabs, epsrel, limit = tol
    buf = np.empty(NODES)

    if tree.basis_id[0] != j:
        compute_basis(tree, 0, j, logx, is_log, areas, edge_ids)
    if tree.basis_nonzero[0] and not tree.has_ker[0, label]:
        return NEED_KERNEL, 0, 0.0, 0.0
    result, abserr, defabs, resabs = apply_rule(tree, 0, label, buf)
    dres = abs(result)
    errbnd = max(epsabs, epsrel * dres)
    if (
        (abserr <= 100.0 * EPMACH * defabs and abserr > errbnd)
        or limit == 1
        or (abserr <= errbnd and abserr != resabs)
        or abserr == 0.0
    ):
        return DONE, 0, result, abserr

    ivs = np.zeros(limit, np.int64)
    rlist = np.zeros(limit)
    elist = np.zeros(limit)
    iord = np.zeros(limit, np.int64)
    rlist2 = np.zeros(52)
    res3la = np.zeros(3)
    rlist[0] = result
    elist[0] = abserr
    rlist2[0] = result
    errmax = abserr
    maxerr = 0
    area = result
    errsum = abserr
    abserr = OFLOW
    nrmax = nres = ktmin = 0
    numrl2 = 1
    extrap = noext = False
    iroff1 = iroff2 = iroff3 = ierror = ier = 0
    small = erlarg = ertest = correc = 0.0
    last = 1
    converged = False  # sum of the errors below the bound: take the plain sum

    for pos in range(1, limit):
        last = pos + 1
        parent = ivs[maxerr]
        a1 = tree.a[parent]
        b2 = tree.b[parent]
        b1 = 0.5 * (a1 + b2)
        a2 = b1
        # get the two halves
        if tree.child[parent] == 0:
            new = size[0]
            if new + 2 > len(tree.a):
                return NEED_SPACE, 0, 0.0, 0.0
            add_interval(tree, new, a1, b1, logx, is_singlet)
            add_interval(tree, new + 1, a2, b2, logx, is_singlet)
            tree.child[parent] = new
            size[0] = new + 2
        iv1 = tree.child[parent]
        iv2 = iv1 + 1
        for iv in (iv1, iv2):
            if tree.basis_id[iv] != j:
                compute_basis(tree, iv, j, logx, is_log, areas, edge_ids)
            if tree.basis_nonzero[iv] and not tree.has_ker[iv, label]:
                return NEED_KERNEL, iv, 0.0, 0.0
        erlast = errmax
        area1, error1, _, defab1 = apply_rule(tree, iv1, label, buf)
        area2, error2, _, defab2 = apply_rule(tree, iv2, label, buf)

        # improve previous approximations and test for accuracy
        area12 = area1 + area2
        error12 = error1 + error2
        errsum = errsum + error12 - errmax
        area = area + area12 - rlist[maxerr]
        if defab1 != error1 and defab2 != error2:
            if not (
                abs(rlist[maxerr] - area12) > 1.0e-5 * abs(area12)
                or error12 < 0.99 * errmax
            ):
                if extrap:
                    iroff2 += 1
                else:
                    iroff1 += 1
            if pos > 9 and error12 > errmax:
                iroff3 += 1
        errbnd = max(epsabs, epsrel * abs(area))
        # roundoff, number of subintervals, bad behaviour
        if iroff1 + iroff2 >= 10 or iroff3 >= 20:
            ier = 2
        if iroff2 >= 5:
            ierror = 3
        if last == limit:
            ier = 1
        if max(abs(a1), abs(b2)) <= (1.0 + 100.0 * EPMACH) * (abs(a2) + 1000.0 * UFLOW):
            ier = 4
        # append the new intervals
        if not error2 > error1:
            ivs[maxerr], ivs[pos] = iv1, iv2
            rlist[maxerr], rlist[pos] = area1, area2
            elist[maxerr], elist[pos] = error1, error2
        else:
            ivs[maxerr], ivs[pos] = iv2, iv1
            rlist[maxerr], rlist[pos] = area2, area1
            elist[maxerr], elist[pos] = error2, error1
        maxerr, errmax, nrmax = qpsrt(limit, last, maxerr, elist, iord, nrmax)

        if errsum <= errbnd:
            converged = True
            break
        if ier != 0:
            break
        if pos == 1:
            small = abs(tree.b[0] - tree.a[0]) * 0.375
            erlarg = errsum
            ertest = errbnd
            rlist2[1] = area
            continue
        if noext:
            continue
        erlarg = erlarg - erlast
        if abs(b1 - a1) > small:
            erlarg = erlarg + error12
        if not extrap:
            # is the interval to be bisected next the smallest one?
            if abs(tree.b[ivs[maxerr]] - tree.a[ivs[maxerr]]) > small:
                continue
            extrap = True
            nrmax = 1
        if ierror != 3 and erlarg > ertest:
            # the smallest interval has the largest error: before bisecting
            # decrease the error on the larger intervals
            jupbnd = limit + 3 - last if last > 2 + limit // 2 else last
            larger = False
            for _ in range(nrmax, jupbnd):
                maxerr = iord[nrmax]
                errmax = elist[maxerr]
                if abs(tree.b[ivs[maxerr]] - tree.a[ivs[maxerr]]) > small:
                    larger = True
                    break
                nrmax += 1
            if larger:
                continue
        # extrapolate
        numrl2 += 1
        rlist2[numrl2] = area
        numrl2, reseps, abseps, nres = qelg(numrl2, rlist2, res3la, nres)
        ktmin += 1
        if ktmin > 5 and abserr < 1.0e-3 * errsum:
            ier = 5
        if abseps < abserr:
            ktmin = 0
            abserr = abseps
            result = reseps
            correc = erlarg
            ertest = max(epsabs, epsrel * abs(reseps))
            if abserr <= ertest:
                break
        # prepare the bisection of the smallest interval
        if numrl2 == 0:
            noext = True
        if ier == 5:
            break
        maxerr = iord[0]
        errmax = elist[maxerr]
        nrmax = 0
        extrap = False
        small = small * 0.5
        erlarg = errsum

    # choose between the extrapolated result and the plain sum
    plain = converged or abserr == OFLOW
    if not plain and ier + ierror != 0:
        if ierror == 3:
            abserr = abserr + correc
        if result != 0.0 and area != 0.0:
            plain = abserr / abs(result) > errsum / abs(area)
        else:
            plain = abserr > errsum
    if plain:
        result = 0.0
        for k in range(last):
            result = result + rlist[k]
        abserr = errsum
    return DONE, 0, result, abserr


@nb.njit(cache=True)
def advance(
    tree,
    size,
    start,
    n_labels,
    logx,
    is_log,
    is_singlet,
    areas,
    n_areas,
    edge_ids,
    tol,
    res,
):
    """Compute integrals until done or until something is missing.

    Parameters
    ----------
    start : int
        integral to start from, counting (basis function, label)
    n_areas : numpy.ndarray
        number of areas of each basis function
    res : numpy.ndarray
        results (basis function, label, (value, error))

    Returns
    -------
    tuple
        return code, integral to resume from, interval with a missing kernel
    """
    for pos in range(start, len(areas) * n_labels):
        j = pos // n_labels
        label = pos % n_labels
        code, iv, val, err = qags(
            tree,
            size,
            j,
            label,
            logx,
            is_log,
            is_singlet,
            areas[j, : n_areas[j]],
            edge_ids[j, : n_areas[j]],
            tol,
        )
        if code != DONE:
            return code, pos, iv
        res[j, label, 0] = val
        res[j, label, 1] = err
    return DONE, 0, 0


def basis_arrays(interpolator):
    """Collect the configuration of all basis functions.

    Returns
    -------
    tuple(numpy.ndarray)
        areas (basis function, area, configuration), number of areas and
        positions of the area edges in the grid
    """
    reprs = [np.asarray(bf.areas_representation, dtype=float) for bf in interpolator]
    n_areas = np.array([len(r) for r in reprs])
    areas = np.zeros((len(reprs), n_areas.max(), reprs[0].shape[1]))
    for j, rep in enumerate(reprs):
        areas[j, : len(rep)] = rep
    grid = np.unique(np.concatenate([rep[:, :2].ravel() for rep in reprs]))
    return areas, n_areas, np.searchsorted(grid, areas[:, :, :2])


def integrate_labels(kernels, basis, logx, is_log, is_singlet, interval, tol):
    """Integrate a set of kernel elements with all basis functions.

    Parameters
    ----------
    kernels : list(tuple(callable, int))
        for each group of elements computed together: function returning them
        (node, element) given the nodes, and their number
    basis : tuple
        output of :func:`basis_arrays`
    logx : float
        Mellin inversion point
    is_log : bool
        is a logarithmic interpolation
    is_singlet : bool
        is the path the singlet one
    interval : tuple(float, float)
        integration interval
    tol : tuple(float, float, int)
        epsabs, epsrel, limit

    Returns
    -------
    res : numpy.ndarray
        value and error (basis function, element, 2)
    n_kernels : int
        number of points on which the kernels were evaluated
    """
    areas, n_areas, edge_ids = basis
    sizes = [n for _, n in kernels]
    n_labels = sum(sizes)
    group_of = np.repeat(np.arange(len(kernels)), sizes)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    res = np.zeros((len(areas), n_labels, 2))
    tree = allocate(256, n_labels, areas.shape[2] - 2, areas.shape[1] + 2)
    add_interval(tree, 0, interval[0], interval[1], logx, is_singlet)
    size = np.array([1])
    start = n_kernels = 0
    while True:
        code, start, iv = advance(
            tree,
            size,
            start,
            n_labels,
            logx,
            is_log,
            is_singlet,
            areas,
            n_areas,
            edge_ids,
            tol,
            res,
        )
        if code == DONE:
            return res, n_kernels
        if code == NEED_SPACE:
            tree = grow(tree)
            continue
        group = group_of[start % n_labels]
        columns = slice(offsets[group], offsets[group + 1])
        tree.ker[iv, :, columns] = kernels[group][0](
            interval_nodes(tree.a[iv], tree.b[iv])
        )
        tree.has_ker[iv, columns] = True
        n_kernels += NODES
