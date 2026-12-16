"""
Bath shells of the Anderson impurity (charge-transfer) model.

A bath *shell* is one set of orbitals with the symmetry of the impurity shell
(ten spin-orbitals for a d impurity) that hybridises with it orbital by
orbital.  Two kinds are common:

* a **filled ligand shell** (the default: ``IonModel(nbath=1)``), the
  ligand-to-metal charge-transfer (LMCT) model of oxides and halides with its
  :math:`d^n,\\ d^{n+1}\\underline{L},\\ d^{n+2}\\underline{L}^2,\\ldots`
  configurations;
* **empty shells** above the reference level -- metal-to-ligand charge
  transfer (MLCT, :math:`d^{n-1}\\bar L`), or the unoccupied half of a
  discretised metallic band.

Several shells at different energies discretise a band.  Every shell is a
dict; see :func:`resolve_shells` for the keys.

Energetics
----------
All energies are multiplet averages and are measured from the **bath
reference level** (``energy = 0``; for a metal, the Fermi level).  With the
nominal impurity occupancy :math:`n`, Coulomb :math:`U = U_{dd}` and the
charge-transfer energy :math:`\\Delta`, the impurity level is

.. math::  \\epsilon_d = \\Delta - nU,

so that moving an electron from a bath level :math:`\\epsilon_b` onto the
impurity costs

.. math::  E(d^{n+1}\\underline{b}) - E(d^n) = \\Delta - \\epsilon_b ,\\qquad
           E(d^{n+2}\\underline{b}^2) - E(d^{n+1}\\underline{b}) = \\Delta - \\epsilon_b + U,

and moving one from the impurity into an empty level costs
:math:`E(d^{n-1}\\bar b) - E(d^n) = \\epsilon_b - \\Delta + U`.  For one ligand
shell at :math:`\\epsilon_b = 0` this is the usual Zaanen-Sawatzky-Allen
:math:`\\Delta`.  A shell may instead be given its own charge-transfer energy
(``'delta'``), from which :math:`\\epsilon_b` follows.

This :math:`\\Delta` (edrixs's ``Delta``) excludes multiplet, crystal-field,
spin-orbit and ligand-splitting energies.  The gap between the *lowest*
states of the two configurations -- what is often quoted as "the"
charge-transfer energy -- is larger by about 0.5-1.5 eV; see
:func:`xas_rixs.labels.charge_transfer_energies`.

With a core hole the impurity level drops by the core-hole potential
:math:`Q = U_{dc}`; bath levels are unchanged.  So in the XAS intermediate
state :math:`E(\\underline{c}d^{n+2}\\underline{L}) -
E(\\underline{c}d^{n+1}) = \\Delta + U - Q` and in the XPS final state
:math:`E(\\underline{c}d^{n+1}\\underline{L}) - E(\\underline{c}d^{n}) =
\\Delta - Q`, the definitions of edrixs's ``CT_imp_bath`` and
``CT_imp_bath_core_hole``.
"""

from __future__ import annotations

__all__ = ['resolve_shells', 'impurity_level', 'band_shells', 'D_IRREPS', 'OH_OF_D4H']

from typing import Optional, Sequence

import numpy as np

#: irreducible representation (D4h) of the real d harmonics in edrixs order
#: (dz2, dzx, dzy, dx2-y2, dxy)
D_IRREPS = ('a1g', 'eg', 'eg', 'b1g', 'b2g')

#: the O_h parent of each D4h irrep
OH_OF_D4H = {'a1g': 'eg', 'b1g': 'eg', 'eg': 't2g', 'b2g': 't2g'}

_SHELL_KEYS = {'energy', 'delta', 'filled', 'v', 'v_eg', 'v_t2g', 'v_irrep', 'hyb',
               'v_scale', 'ten_dq', 'onsite', 'ext_B', 'label',
               'energy_n', 'delta_n', 'v_scale_n', 'v_eg_n', 'v_t2g_n'}


def _as_list(x, n: int, name: str) -> list:
    if np.ndim(x) == 0:
        return [float(x)] * n
    x = list(x)
    if len(x) != n:
        raise ValueError(f"{name} has {len(x)} entries but nbath = {n}")
    return [float(v) for v in x]


def _spin(mat: np.ndarray) -> np.ndarray:
    """Orbital matrix -> spin-orbital matrix, spin index fastest (edrixs order)."""
    n = mat.shape[0]
    out = np.zeros((2 * n, 2 * n), dtype=complex)
    out[0::2, 0::2] = mat
    out[1::2, 1::2] = mat
    return out


def _orbital_or_spin(m, norb_v: int, what: str) -> np.ndarray:
    m = np.asarray(m, dtype=complex)
    if m.ndim == 1:
        if m.shape[0] == norb_v // 2:
            return _spin(np.diag(m))
        if m.shape[0] == norb_v:
            return np.diag(m)
    elif m.shape == (norb_v // 2, norb_v // 2):
        return _spin(m)
    elif m.shape == (norb_v, norb_v):
        return m
    raise ValueError(f"{what} should be a {norb_v // 2}-vector or a "
                     f"{norb_v // 2}x{norb_v // 2} / {norb_v}x{norb_v} matrix "
                     f"in real harmonics; got shape {m.shape}")


def _hyb_matrix(spec: dict, norb_v: int, defaults: dict) -> np.ndarray:
    """Impurity x shell hopping in real harmonics (spin-orbitals)."""
    if spec.get('hyb') is not None:
        return _orbital_or_spin(spec['hyb'], norb_v, "'hyb'")
    if norb_v != 10:
        v = spec.get('v', defaults.get('v'))
        if v is None:
            raise ValueError(
                "e_g / t_2g hopping is only defined for a d shell; give each "
                "bath shell a single 'v' (or a full 'hyb' matrix), e.g. "
                "bath=[{'v': 0.3}]")
        return float(v) * np.eye(norb_v, dtype=complex)
    if spec.get('v') is not None:
        vec = [float(spec['v'])] * 5
    else:
        irrep = spec.get('v_irrep', defaults.get('v_irrep'))
        v_eg = spec.get('v_eg', defaults['v_eg'])
        v_t2g = spec.get('v_t2g', defaults['v_t2g'])
        vals = {'eg': float(v_eg), 't2g': float(v_t2g)}
        irrep = dict(irrep or {})
        unknown = set(irrep) - set(OH_OF_D4H)
        if unknown:
            raise ValueError(f"v_irrep keys must be among {sorted(OH_OF_D4H)}; "
                             f"got {sorted(unknown)}")
        vec = [float(irrep.get(ir, vals[OH_OF_D4H[ir]])) for ir in D_IRREPS]
    return _spin(np.diag(np.asarray(vec, dtype=complex)))


def _shell_cf(ten_dq: float, norb_v: int) -> np.ndarray:
    if not ten_dq:
        return np.zeros((norb_v, norb_v), dtype=complex)
    if norb_v != 10:
        raise ValueError("a shell 'ten_dq' is only defined for a d shell; use 'onsite'")
    lev = [0.6 * ten_dq if OH_OF_D4H[ir] == 'eg' else -0.4 * ten_dq for ir in D_IRREPS]
    return _spin(np.diag(np.asarray(lev, dtype=complex)))


def impurity_level(delta: float, U_dd: float, n: int) -> float:
    """:math:`\\epsilon_d = \\Delta - nU`; see the module docstring."""
    return float(delta) - int(n) * float(U_dd)


def resolve_shells(model, n: int, norb_v: int) -> list:
    """Turn ``model.bath`` (or ``nbath`` ligand shells) into explicit shells.

    Keys of a shell dict (all optional):

    ``energy``
        level :math:`\\epsilon_b` (eV) from the bath reference; default 0.
    ``delta``
        alternatively, the charge-transfer energy of *this* shell:
        :math:`E(d^{n+1}\\underline b)-E(d^n)` for a filled shell,
        :math:`E(d^{n-1}\\bar b)-E(d^n)` for an empty one.
    ``filled``
        ``True`` (default) for an occupied shell, ``False`` for an empty one.
    ``v_eg``, ``v_t2g``, ``v_irrep``, ``v``, ``hyb``
        hopping: O_h values, D4h values by irrep (``a1g``, ``b1g``, ``eg``,
        ``b2g``), one value for every orbital, or an explicit vector / matrix
        in real harmonics.  Default: the model's ``v_eg``, ``v_t2g``,
        ``v_irrep``.
    ``v_scale``
        multiplies the hopping (default 1).
    ``ten_dq``, ``onsite``
        cubic splitting of the shell, or its full one-body matrix in real
        harmonics.
    ``ext_B``
        exchange / Zeeman field on the shell spin (eV, couples to 2S like
        ``IonModel.ext_B``): an exchange-split band.
    ``energy_n``, ``delta_n``
        *core-hole-state override* (default: none, i.e. the level is the same
        with and without a core hole and the charge-transfer energies follow
        from ``U_dd`` and ``U_dc`` as in the module docstring).  ``energy_n``
        is the shell level in the core-hole Hamiltonians; ``delta_n`` is this
        shell's charge-transfer energy in the XAS/RIXS intermediate state,
        :math:`E(\\underline c d^{n+2}\\underline b)-E(\\underline c d^{n+1})`
        (filled) or :math:`E(\\underline c d^{n}\\bar b)-E(\\underline c
        d^{n+1})` (empty).  This reproduces multiplet codes (TT-multiplets,
        CTM4XAS) whose ground- and final-state configuration energies are
        independent parameters; the XPS final state uses the same level.
    ``v_scale_n``, ``v_eg_n``, ``v_t2g_n``
        core-hole-state hopping of this shell: a scale on the ground-state
        hopping, or new O_h values (e.g. sigma back-donation that only
        opens once the 2p -> e_g excitation fills an e_g orbital).

    Returns a list of dicts with ``energy``, ``energy_n``, ``filled``,
    ``hyb``, ``hyb_n`` (impurity x shell, real harmonics), ``onsite`` (real
    harmonics, without the level), ``ext_B`` and ``label``.
    """
    U = 0.0 if model.U_dd is None else float(model.U_dd)
    Q = 0.0 if model.U_dc is None else float(model.U_dc)
    defaults = dict(v_eg=model.v_eg, v_t2g=model.v_t2g, v_irrep=model.v_irrep)
    if model.bath is not None:
        if int(model.nbath) not in (0, len(model.bath)):
            raise ValueError(f"nbath={model.nbath} but bath lists {len(model.bath)} "
                             f"shells; leave nbath at 0 when bath is given")
        specs = [dict(s) for s in model.bath]
        # scalar model-level hopping may not be a per-shell list here
        for k in ('v_eg', 'v_t2g'):
            if np.ndim(defaults[k]):
                raise ValueError(f"with an explicit bath, {k} must be a scalar "
                                 f"default; give per-shell values in bath")
    else:
        nb = int(model.nbath)
        v_eg = _as_list(model.v_eg, nb, 'v_eg')
        v_t2g = _as_list(model.v_t2g, nb, 'v_t2g')
        dq = _as_list(model.ten_dq_bath, nb, 'ten_dq_bath')
        eb = _as_list(model.e_bath, nb, 'e_bath')
        specs = [dict(energy=eb[b], filled=True, v_eg=v_eg[b], v_t2g=v_t2g[b],
                      ten_dq=dq[b], label=f'L{b + 1}' if nb > 1 else 'L')
                 for b in range(nb)]
        if norb_v != 10 and nb:
            raise ValueError("for a non-d impurity give the ligand shells "
                             "explicitly, e.g. bath=[{'v': 0.3}]")
    shells = []
    for b, sp in enumerate(specs):
        bad = set(sp) - _SHELL_KEYS
        if bad:
            raise ValueError(f"bath shell {b}: unknown key(s) {sorted(bad)}; "
                             f"allowed: {sorted(_SHELL_KEYS)}")
        filled = bool(sp.get('filled', True))
        if sp.get('delta') is not None:
            if sp.get('energy') is not None:
                raise ValueError(f"bath shell {b}: give 'energy' or 'delta', not both")
            d_b = float(sp['delta'])
            energy = (model.delta - d_b) if filled else (d_b + model.delta - U)
        else:
            energy = float(sp.get('energy', 0.0) or 0.0)
        onsite = _shell_cf(float(sp.get('ten_dq', 0.0) or 0.0), norb_v)
        if sp.get('onsite') is not None:
            onsite = onsite + _orbital_or_spin(sp['onsite'], norb_v, "'onsite'")
        if sp.get('delta_n') is not None:
            if sp.get('energy_n') is not None:
                raise ValueError(f"bath shell {b}: give 'energy_n' or 'delta_n', not both")
            d_n = float(sp['delta_n'])
            energy_n = (model.delta + U - Q - d_n) if filled else (d_n + model.delta - Q)
        elif sp.get('energy_n') is not None:
            energy_n = float(sp['energy_n'])
        else:
            energy_n = energy
        hyb = _hyb_matrix(sp, norb_v, defaults) * float(sp.get('v_scale', 1.0))
        if sp.get('v_eg_n') is not None or sp.get('v_t2g_n') is not None:
            sp_n = {k: v for k, v in sp.items() if k not in ('hyb', 'v', 'v_irrep')}
            sp_n['v_eg'] = sp.get('v_eg_n', sp.get('v_eg', defaults['v_eg']))
            sp_n['v_t2g'] = sp.get('v_t2g_n', sp.get('v_t2g', defaults['v_t2g']))
            hyb_n = _hyb_matrix(sp_n, norb_v, dict(defaults, v_irrep=None)) * float(sp.get('v_scale', 1.0))
        else:
            hyb_n = hyb
        hyb_n = hyb_n * float(sp.get('v_scale_n', 1.0))
        shells.append(dict(energy=energy, energy_n=energy_n, filled=filled,
                           hyb=hyb, hyb_n=hyb_n, onsite=onsite,
                           ext_B=np.asarray(sp.get('ext_B', (0.0, 0.0, 0.0)), float),
                           label=sp.get('label') or f'b{b + 1}'))
    return shells


def shell_summary(shells: Sequence[dict]) -> list:
    """JSON-friendly description of resolved shells (for ``info``)."""
    out = []
    for s in shells:
        h = np.real(np.diag(s['hyb']))[0::2]
        out.append(dict(label=s['label'], energy=s['energy'], filled=s['filled'],
                        hyb_diag=[float(x) for x in h],
                        ext_B=[float(x) for x in s['ext_B']]))
    return out


def _dos(shape: str, x: np.ndarray) -> np.ndarray:
    """Band density of states on the reduced coordinate x in [-1, 1]."""
    if shape in ('semielliptic', 'semicircular', 'elliptic'):
        return np.sqrt(np.clip(1.0 - x * x, 0.0, None))
    if shape in ('flat', 'rectangular', 'box'):
        return np.ones_like(x)
    raise ValueError(f"unknown band shape {shape!r}; use 'semielliptic' or 'flat'")


def band_shells(e_min: float, e_max: float, n: int, *, v_eg: Optional[float] = None,
                v_t2g: Optional[float] = None, v: Optional[float] = None,
                fermi: Optional[float] = None, n_empty: Optional[int] = None,
                shape: str = 'semielliptic', ten_dq: float = 0.0,
                label: str = 'band', n_grid: int = 4001) -> list:
    """Discretise a band into bath shells, for ``IonModel(bath=...)``.

    The band runs from ``e_min`` to ``e_max`` (eV, from the bath reference)
    with a ``'semielliptic'`` or ``'flat'`` density of states.  Its total
    hybridisation is ``v_eg``/``v_t2g`` (or ``v``): every shell gets the
    weight :math:`w_k` of its energy window and the hopping
    :math:`V\\sqrt{w_k}`, so :math:`\\sum_k V_k^2 = V^2` and the one-shell
    limit (``n = 1`` and no Fermi level) is a ligand shell at the band
    centroid with hopping V.  Each shell sits at the centroid of its window.

    Without ``fermi`` the whole band is filled (a ligand band; ``n`` shells).
    With ``fermi`` it is split there: ``n`` filled shells below and
    ``n_empty`` (default ``n``) empty shells above -- a metallic band.

    Returns a list of shell dicts (see :func:`resolve_shells`).
    """
    if not e_max > e_min:
        raise ValueError('need e_max > e_min')
    half = 0.5 * (e_max - e_min)
    mid = 0.5 * (e_max + e_min)

    def moments(lo, hi):
        # integrate on x = cos(t) so square-root band edges are exact
        t = np.linspace(np.arccos(np.clip((hi - mid) / half, -1, 1)),
                        np.arccos(np.clip((lo - mid) / half, -1, 1)), n_grid)
        xx = np.cos(t)
        f = _dos(shape, xx) * np.sin(t) * half
        return np.trapezoid(f, t), np.trapezoid(f * (mid + half * xx), t)

    norm = moments(e_min, e_max)[0]

    def windows(lo, hi, m, filled, tag):
        out = []
        edges = np.linspace(lo, hi, m + 1)
        for k in range(m):
            w0, w1 = moments(edges[k], edges[k + 1])
            w = float(w0 / norm)
            ec = float(w1 / w0) if w0 > 0 else 0.5 * (edges[k] + edges[k + 1])
            if w <= 0:
                continue
            sh = dict(energy=ec, filled=filled, label=f'{label}{tag}{k + 1}',
                      ten_dq=ten_dq)
            s = float(np.sqrt(w))
            if v is not None:
                sh['v'] = v * s
            else:
                if v_eg is None:
                    raise ValueError('give v_eg (and v_t2g) or v')
                sh['v_eg'] = v_eg * s
                sh['v_t2g'] = (v_eg if v_t2g is None else v_t2g) * s
            out.append(sh)
        return out

    if fermi is None:
        return windows(e_min, e_max, int(n), True, '')
    if not e_min < fermi < e_max:
        raise ValueError('fermi must lie inside the band')
    m_e = int(n if n_empty is None else n_empty)
    return windows(e_min, fermi, int(n), True, '-') + windows(fermi, e_max, m_e, False, '+')
