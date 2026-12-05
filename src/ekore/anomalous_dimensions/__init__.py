r"""The Altarelli-Parisi splitting kernels.

Normalization is given by

.. math::
    \mathbf{P}(x) = \sum\limits_{j=0} a_s^{j+1} \mathbf P^{(j)}(x)

with :math:`a_s = \frac{\alpha_S(\mu^2)}{4\pi}`.
The 3-loop references for the non-singlet :cite:`Moch:2004pa`
and singlet :cite:`Vogt:2004mw` case contain also the lower
order results. The results are also determined in Mellin space in
terms of the anomalous dimensions (note the additional sign!)

.. math::
    \gamma(N) = - \mathcal{M}[\mathbf{P}(x)](N)
"""

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _expm_pade13(matrix):
    """Compute matrix exponential via Higham scaling-and-squaring Pade [13/13].

    Implements Algorithm 2.3 (degree m = 13, theta_13 = 5.371920351148152) of
    N. J. Higham, "The Scaling and Squaring Method for the Matrix Exponential
    Revisited", SIAM J. Matrix Anal. Appl. 26(4), 1179-1193 (2005).
    """
    dim = matrix.shape[0]
    a_mat = np.empty((dim, dim), np.complex128)
    for i in range(dim):
        for j in range(dim):
            a_mat[i, j] = matrix[i, j]
    norm1 = 0.0
    for j in range(dim):
        col_sum = 0.0
        for i in range(dim):
            col_sum += np.abs(a_mat[i, j])
        if col_sum > norm1:
            norm1 = col_sum
    theta13 = 5.371920351148152
    n_squarings = 0
    if norm1 > theta13:
        n_squarings = int(np.ceil(np.log2(norm1 / theta13)))
        scale = 0.5**n_squarings
        a_mat = np.ascontiguousarray(a_mat * scale)

    ident = np.identity(dim, np.complex128)
    a2 = a_mat @ a_mat
    a4 = a2 @ a2
    a6 = a2 @ a4
    b0 = 6.476475253248e16
    b1 = 3.238237626624e16
    b2 = 7771770303897600.0
    b3 = 1187353796428800.0
    b4 = 129060195264000.0
    b5 = 10559470521600.0
    b6 = 670442572800.0
    b7 = 33522128640.0
    b8 = 1323241920.0
    b9 = 40840800.0
    b10 = 960960.0
    b11 = 16380.0
    b12 = 182.0
    # b13 == 1.0
    u_inner = a6 @ (a6 + b11 * a4 + b9 * a2)
    u_mat = a_mat @ (u_inner + b7 * a6 + b5 * a4 + b3 * a2 + b1 * ident)
    v_mat = (
        a6 @ (b12 * a6 + b10 * a4 + b8 * a2) + b6 * a6 + b4 * a4 + b2 * a2 + b0 * ident
    )
    res = np.ascontiguousarray(np.linalg.solve(v_mat - u_mat, v_mat + u_mat))
    for _step in range(n_squarings):
        res = res @ res
    return res


@nb.njit(cache=True)
def exp_matrix_2D(gamma_S):
    r"""Compute the exponential and the eigensystem of the singlet anomalous
    dimension matrix.

    Parameters
    ----------
    gamma_S : numpy.ndarray
        singlet anomalous dimension matrix

    Returns
    -------
    exp : numpy.ndarray
        exponential of the singlet anomalous dimension matrix :math:`\gamma_{S}(N)`
    lambda_p : complex
        positive eigenvalue of the singlet anomalous dimension matrix
        :math:`\gamma_{S}(N)`
    lambda_m : complex
        negative eigenvalue of the singlet anomalous dimension matrix
        :math:`\gamma_{S}(N)`
    e_p : numpy.ndarray
        projector for the positive eigenvalue of the singlet anomalous
        dimension matrix :math:`\gamma_{S}(N)`
    e_m : numpy.ndarray
        projector for the negative eigenvalue of the singlet anomalous
        dimension matrix :math:`\gamma_{S}(N)`
    """
    # Trace-centered 2x2 Cayley-Hamilton / sinhc decomposition:
    # exp(tr/2 * I + B) = exp(tr/2) * (cosh(s) * I + sinhc(s) * B) where B^2 = s^2 * I
    # (see Higham, "Functions of Matrices", SIAM, 2008, Ch. 10);
    # avoids 1/det cancellation and det == 0 ZeroDivisionError.
    tr_half = 0.5 * (gamma_S[0, 0] + gamma_S[1, 1])
    dm00 = gamma_S[0, 0] - tr_half
    dm11 = gamma_S[1, 1] - tr_half
    disc = dm00 * dm00 + gamma_S[0, 1] * gamma_S[1, 0] + 0j
    s = np.sqrt(disc)
    det = 2.0 * s
    lambda_p = tr_half + s
    lambda_m = tr_half - s
    if np.abs(s) < 1e-4:
        sinhc = 1.0 + disc / 6.0 + (disc * disc) / 120.0 + (disc * disc * disc) / 5040.0
        cosh_s = 1.0 + disc / 2.0 + (disc * disc) / 24.0 + (disc * disc * disc) / 720.0
    else:
        sinhc = np.sinh(s) / s
        cosh_s = np.cosh(s)
    fac = np.exp(tr_half)
    exp = np.empty((2, 2), np.complex128)
    exp[0, 0] = fac * (cosh_s + dm00 * sinhc)
    exp[0, 1] = fac * (gamma_S[0, 1] * sinhc)
    exp[1, 0] = fac * (gamma_S[1, 0] * sinhc)
    exp[1, 1] = fac * (cosh_s + dm11 * sinhc)
    identity = np.identity(2, np.complex128)
    if np.abs(det) > 0.0:
        c = 1.0 / det
        e_p = +c * (gamma_S - lambda_m * identity)
        e_m = -c * (gamma_S - lambda_p * identity)
    else:
        e_p = identity
        e_m = np.zeros((2, 2), np.complex128)
    return exp, lambda_p, lambda_m, e_p, e_m


@nb.njit(cache=True)
def exp_matrix(gamma):
    r"""Compute the exponential and the eigensystem of a matrix.

    Parameters
    ----------
    gamma : numpy.ndarray
        input matrix

    Returns
    -------
    exp : numpy.ndarray
        exponential of the matrix gamma :math:`\gamma(N)`
    w : numpy.ndarray
        array of the eigenvalues of the matrix lambda
    e : numpy.ndarray
        projectors on the eigenspaces of the matrix gamma :math:`\gamma(N)`
    """
    dim = gamma.shape[0]
    e = np.zeros((dim, dim, dim), np.complex128)
    exp = _expm_pade13(gamma)
    a_c = np.empty((dim, dim), np.complex128)
    for i in range(dim):
        for j in range(dim):
            a_c[i, j] = gamma[i, j]
    w, v = np.linalg.eig(a_c)
    # Check normalized eigenvector matrix conditioning before inverting for projectors
    v_norm = np.empty((dim, dim), np.complex128)
    for j in range(dim):
        nrm = 0.0
        for i in range(dim):
            nrm += np.abs(v[i, j]) ** 2
        nrm = np.sqrt(nrm)
        if nrm > 0.0:
            for i in range(dim):
                v_norm[i, j] = v[i, j] / nrm
        else:
            for i in range(dim):
                v_norm[i, j] = 0.0
    if np.abs(np.linalg.det(v_norm)) > 1e-12:
        v_inv = np.linalg.inv(v)
        for i in range(dim):
            e[i] = np.outer(v[:, i], v_inv[i])
    return exp, w, e
