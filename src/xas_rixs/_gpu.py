"""GPU (CuPy) versions of the block Krylov kernels (optional).

Selected with ``XAS_RIXS_DEVICE=gpu``.  The same recursions as
:func:`xas_rixs._kernels._multi_lanczos_core` and
:func:`xas_rixs._kernels._resolvent_pass2`, with the sparse products in
cuSPARSE and the vector updates as fused elementwise kernels; the small
tridiagonal problems stay on the CPU.  Results agree with the CPU kernels to
rounding (in a different order), i.e. within the rounding noise of the
Lanczos runs themselves.
"""

from __future__ import annotations

import numpy as np

try:
    import cupy as cp
    import cupyx.scipy.sparse as csp
    HAVE_CUPY = True
except Exception:                                       # pragma: no cover
    HAVE_CUPY = False

if HAVE_CUPY:
    # W <- W - (Q a + Qp b);  a, b real per column (broadcast along rows)
    _update = cp.ElementwiseKernel(
        'complex128 q, complex128 qp, float64 a, float64 b', 'complex128 w',
        'w = w - (q * a + qp * b)', 'xr_update')
    # Q <- W / b where the column is live, else 0
    _scale = cp.ElementwiseKernel(
        'complex128 w, float64 b, bool live', 'complex128 q',
        'q = live ? w * (1.0 / (b > 0 ? b : 1.0)) : complex<double>(0, 0)', 'xr_scale')
    _redot = cp.ReductionKernel(
        'complex128 q, complex128 w', 'float64 y',
        'q.real() * w.real() + q.imag() * w.imag()', 'a + b', 'y = a', '0', 'xr_redot')
    _sqnorm = cp.ReductionKernel(
        'complex128 w', 'float64 y',
        'w.real() * w.real() + w.imag() * w.imag()', 'a + b', 'y = a', '0', 'xr_sqnorm')


def _device_mats(H, banded):
    """``(perm, H)`` on the GPU (complex CSR in the banded order), cached on ``H``.

    cuSPARSE multiplies column-major blocks without a copy, so the GPU keeps
    the vectors column-major and the matrix complex (the interleaved real
    trick of the CPU would need a row-major block)."""
    mats = getattr(H, '_xr_gpu', None)
    if mats is None:
        perm, re, im = banded(H)
        Hc = re.astype(complex) if im is None else (re + 1j * im).tocsr()
        Hc.sort_indices()
        mats = (perm, csp.csr_matrix(Hc))
        H._xr_gpu = mats
    return mats


def _hmul(Hd, Q):
    return Hd @ Q


def _start(F):
    nrm = cp.sqrt(_sqnorm(F, axis=0))
    live = nrm > 1e-14
    Q = cp.empty_like(F)
    _scale(F, nrm, live, Q)
    return Q, nrm, live


def lanczos_coefficients(H, F, m, tol, banded):
    """GPU ``(alpha, beta, length, nrm)``; F is permuted to the banded order here."""
    perm, Hd = _device_mats(H, banded)
    F = cp.asfortranarray(cp.asarray(np.asarray(F[perm], dtype=complex)))
    dim, ncol = F.shape
    Q, nrm, live = _start(F)
    Qp = cp.zeros_like(F)
    alpha = cp.zeros((m, ncol))
    beta = cp.zeros((m, ncol))
    length = cp.where(live, m, 0)
    for k in range(m):
        W = _hmul(Hd, Q)
        a = _redot(Q, W, axis=0)
        alpha[k] = a
        _update(Q, Qp, a, beta[k], W)
        b = cp.sqrt(_sqnorm(W, axis=0))
        if k + 1 == m:
            break
        stop = live & (b < tol)
        length = cp.where(stop, k + 1, length)
        live = live & ~stop
        beta[k + 1] = cp.where(live, b, 0.0)
        Qp, Q = Q, Qp
        _scale(W, b, live, Q)
    return (cp.asnumpy(alpha), cp.asnumpy(beta), cp.asnumpy(length).astype(np.int64),
            cp.asnumpy(nrm))


def resolvent_pass2(H, B, nrm, alpha, beta, length, Y, banded):
    """GPU second pass of the block resolvent; returns ``out`` (dim, ncol, nz) in the
    original basis order."""
    perm, Hd = _device_mats(H, banded)
    B = cp.asfortranarray(cp.asarray(np.asarray(B[perm], dtype=complex)))
    dim, ncol = B.shape
    length_d = cp.asarray(length)
    Q = cp.empty_like(B)
    _scale(B, cp.asarray(nrm), length_d > 0, Q)
    Qp = cp.zeros_like(B)
    Yd = cp.asarray(Y)                                   # (m, ncol, nz)
    al, be = cp.asarray(alpha), cp.asarray(beta)
    out = cp.zeros((dim, ncol, Y.shape[2]), dtype=complex)
    kmax = int(length.max()) if len(length) else 0
    for k in range(kmax):
        out += Q[:, :, None] * Yd[k][None, :, :]        # Y[k, c] is 0 once column c ended
        if k + 1 == kmax:
            break
        W = _hmul(Hd, Q)
        _update(Q, Qp, al[k], be[k], W)
        Qp, Q = Q, Qp
        _scale(W, be[k + 1], (k + 1) < length_d, Q)
    res = np.empty((dim, ncol, Y.shape[2]), dtype=complex)
    res[perm] = cp.asnumpy(out)
    return res
