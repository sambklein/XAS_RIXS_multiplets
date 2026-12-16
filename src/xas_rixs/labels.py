"""
Ground-state labels of a solved ion: occupancies, configuration weights, spin.

:func:`ground_state_labels` turns the thermally populated initial states of
an :class:`~xas_rixs.IonSolution` into scalar labels for a dataset -- the
physical quantities a spectrum is supposed to encode:

* ``n_d``: impurity occupancy, and ``config``: the weight of every impurity
  occupancy (:math:`d^n`, :math:`d^{n+1}\\underline L`, ...), with
  ``n_holes_bath`` / ``n_electrons_bath`` per bath shell;
* ``S_total`` (impurity + bath, conserved up to spin-orbit coupling) and
  the impurity's ``S2``, ``S``, ``L2``, ``LS`` (:math:`\\langle\\mathbf L\\cdot\\mathbf S\\rangle`),
  ``Sz``, ``Lz`` of the impurity, and ``spin_state`` (``'high'``/``'low'``/
  ``'intermediate'`` by comparing ``S`` with the Hund's-rule value of the
  nominal :math:`d^n`, using ``S_total``);
* ``n_eg``, ``n_t2g`` for a d shell;
* with :func:`charge_transfer_energies`: the *effective* charge-transfer
  energy and Coulomb U between the lowest multiplets (``delta_eff``,
  ``U_eff``), as opposed to the multiplet-averaged input ``delta``;
* ``gs_degeneracy`` (within 1 microeV) and ``gap``: the first excitation more
  than 10 meV above the ground state, i.e. beyond spin-orbit fine structure
  (``None`` if the sparse solver did not reach it).

Everything is a Boltzmann average over the states that :func:`solve_ion`
populated, so the labels describe the same ensemble as the spectra.
"""

from __future__ import annotations

__all__ = ['ground_state_labels', 'hund_spin', 'charge_transfer_energies']

import numpy as np

import edrixs

from .bath import D_IRREPS, OH_OF_D4H
from .fock import two_fermion_sparse


def hund_spin(n: int, norb_orb: int) -> float:
    """Spin of :math:`l^n` by Hund's first rule (``norb_orb`` = 2l+1)."""
    n = int(n)
    up = min(n, norb_orb)
    return 0.5 * (up - (n - up))


def _impurity_op(mat: np.ndarray, info: dict, space, all_shells: bool = False):
    """One-body operator on the impurity (or on impurity and every bath shell)."""
    ntot = info['ntot']
    e = np.zeros((ntot, ntot), dtype=complex)
    k = info['norb_v']
    for b in range(1 + (info.get('n_shells', 0) if all_shells else 0)):
        e[b * k:(b + 1) * k, b * k:(b + 1) * k] = mat
    return two_fermion_sparse(e, space, space)


def _expect(op, V, gs, p) -> float:
    return float(sum(pg * np.real(np.vdot(V[:, g], op @ V[:, g]))
                     for g, pg in zip(gs, p)))


def ground_state_labels(ion) -> dict:
    """Thermal ground-state labels of a solved ion; see the module docstring."""
    info, space = ion.info, ion.space_i
    if space is None:
        raise ValueError("this IonSolution does not hold its Fock space")
    V, gs, p, E = ion.V_i, ion.gs, ion.p, ion.E_i
    norb_v = info['norb_v']
    ll = (norb_v // 2 - 1) // 2
    mask = info['v_mask']
    prob = sum(pg * np.abs(V[:, g]) ** 2 for g, pg in zip(gs, p))
    nd = space.occupation(mask)
    out = dict(n_d=float(np.sum(prob * nd)), n_nominal=int(info['nd']))
    out['config'] = {int(k): float(prob[nd == k].sum()) for k in np.unique(nd)}
    for b, sh in enumerate(info.get('shells', [])):
        o = norb_v * (b + 1)
        bm = ((1 << norb_v) - 1) << o
        occ = float(np.sum(prob * space.occupation(bm)))
        key = sh['label']
        if sh['filled']:
            out[f'n_holes_{key}'] = norb_v - occ
        else:
            out[f'n_electrons_{key}'] = occ

    # spin and orbital moments of the impurity
    S = [_impurity_op(m, info, space) for m in
         (edrixs.get_sx(ll), edrixs.get_sy(ll), edrixs.get_sz(ll))]
    L = [_impurity_op(m, info, space) for m in
         (edrixs.get_lx(ll, True), edrixs.get_ly(ll, True), edrixs.get_lz(ll, True))]

    def sq(ops):
        return float(sum(pg * sum(np.real(np.vdot(o @ V[:, g], o @ V[:, g])) for o in ops)
                         for g, pg in zip(gs, p)))

    S2, L2 = sq(S), sq(L)
    if info.get('n_shells', 0):
        S2_tot = sq([_impurity_op(m, info, space, all_shells=True) for m in
                     (edrixs.get_sx(ll), edrixs.get_sy(ll), edrixs.get_sz(ll))])
    else:
        S2_tot = S2
    out['S_total'] = float(0.5 * (np.sqrt(1.0 + 4.0 * S2_tot) - 1.0))
    LS = float(sum(pg * sum(np.real(np.vdot(L[a] @ V[:, g], S[a] @ V[:, g]))
                            for a in range(3)) for g, pg in zip(gs, p)))
    Seff = 0.5 * (np.sqrt(1.0 + 4.0 * S2) - 1.0)
    out.update(S2=S2, S=float(Seff), L2=L2, LS=LS,
               Sz=_expect(S[2], V, gs, p), Lz=_expect(L[2], V, gs, p))
    s_hund = hund_spin(info['nd'], norb_v // 2)
    s_min = 0.5 * (info['nd'] % 2)
    if s_hund == s_min:
        out['spin_state'] = 'unique'
    elif abs(out['S_total'] - s_hund) < 0.25:
        out['spin_state'] = 'high'
    elif abs(out['S_total'] - s_min) < 0.25:
        out['spin_state'] = 'low'
    else:
        out['spin_state'] = 'intermediate'

    if norb_v == 10:
        r2c = edrixs.tmat_r2c('d', True)
        for name in ('eg', 't2g'):
            sel = np.repeat([OH_OF_D4H[ir] == name for ir in D_IRREPS], 2).astype(float)
            proj = edrixs.cb_op(np.diag(sel).astype(complex), r2c)
            out[f'n_{name}'] = _expect(_impurity_op(proj, info, space), V, gs, p)

    tol = 1e-6
    out['gs_degeneracy'] = int(np.sum(np.abs(E - E[0]) < tol))
    # first excitation beyond the fine structure of the ground term (10 meV)
    above = E[E > E[0] + 0.010]
    out['gap'] = float(above[0] - E[0]) if len(above) else None
    out['n_states_averaged'] = int(len(gs))
    return out


def _lowest(H) -> float:
    import scipy.linalg as la
    import scipy.sparse.linalg as sla
    n = H.shape[0]
    if n <= 1200:
        return float(la.eigvalsh(H.toarray())[0])
    v0 = np.random.default_rng(0).standard_normal(n).astype(complex)
    return float(sla.eigsh(H, k=1, which='SA', v0=v0, tol=1e-12)[0][0])


def charge_transfer_energies(model) -> dict:
    """Effective (lowest-state) charge-transfer and Coulomb energies, atomic limit.

    The input ``delta`` is a *multiplet-averaged* quantity,
    :math:`\\Delta = E_{av}(d^{n+1}\\underline L) - E_{av}(d^n)` (the edrixs and
    Zaanen-Sawatzky-Allen parametrisation; no crystal field, hybridisation or
    multiplets).  What a spectrum "sees" as the charge-transfer gap is the
    energy between the *lowest* states of the two configurations, with
    multiplets, crystal fields, spin-orbit coupling and fields included and
    the hopping switched off -- the quantity of edrixs's
    ``example_05_charge_transfer``.  For NiO (Delta = 4.7, U = 7.3) it is
    5.48 eV.

    Returns
    -------
    dict
        ``delta``       : the input, multiplet-averaged Delta
        ``delta_eff``   : E_min(d^{n+1} + hole in the highest filled bath level)
        - E_min(d^n), or ``None`` without a filled shell
        ``delta_mlct_eff`` : E_min(d^{n-1} + electron in the lowest empty level)
        - E_min(d^n), or ``None`` without an empty shell
        ``U_eff``       : E_min(d^{n+1}) + E_min(d^{n-1}) - 2 E_min(d^n), impurity
        only (``None`` at an empty or full shell)
        ``E_min``       : {n: lowest impurity energy}
        ``ligand_top``, ``empty_bottom`` : the bath one-body levels used
    """
    from .fock import four_fermion_sparse, make_space, two_fermion_sparse
    from .model import build_hamiltonians
    H = build_hamiltonians(model)
    info = H['info']
    k, n = info['norb_v'], info['nd']
    emat = H['emat_i'][:k, :k]
    umat = H['umat_i'][:k, :k, :k, :k]
    E = {}
    for N in (n - 1, n, n + 1):
        if 0 <= N <= k:
            sp_ = make_space(k, N, 0, 0)
            E[N] = _lowest(four_fermion_sparse(umat, sp_) + two_fermion_sparse(emat, sp_, sp_))
    out = dict(delta=float(model.delta) if model.has_bath else None, E_min=E,
               U_eff=(E[n + 1] + E[n - 1] - 2 * E[n]) if (n - 1 in E and n + 1 in E)
               else None, delta_eff=None, delta_mlct_eff=None,
               ligand_top=None, empty_bottom=None)
    levels_f, levels_e = [], []
    for b, sh in enumerate(info.get('shells', [])):
        o = k * (b + 1)
        lev = np.linalg.eigvalsh(H['emat_i'][o:o + k, o:o + k])
        (levels_f if sh['filled'] else levels_e).append(lev)
    if levels_f and n + 1 in E:
        top = float(np.max(np.concatenate(levels_f)))
        out.update(ligand_top=top, delta_eff=E[n + 1] - top - E[n])
    if levels_e and n - 1 in E:
        bot = float(np.min(np.concatenate(levels_e)))
        out.update(empty_bottom=bot, delta_mlct_eff=E[n - 1] + bot - E[n])
    return out
