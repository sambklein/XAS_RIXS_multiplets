#!/usr/bin/env python
"""
Validation tests for the Anderson impurity (charge-transfer) model.

References are exact limits and identities, plus edrixs's charge-transfer
level conventions:

* the configuration-averaged energies obey the Zaanen-Sawatzky-Allen
  definitions of Delta, U and Q (initial, XAS intermediate and XPS final
  states), and agree with :func:`edrixs.CT_imp_bath` /
  :func:`edrixs.CT_imp_bath_core_hole`;
* with zero hopping the impurity model reproduces the single-ion XAS and XPS;
* sum rules: isotropic XAS weight = <n_h>/3 per populated state and XPS weight
  = number of core electrons, *in the truncated model*;
* the sparse (deflated ARPACK) ground state and the Krylov RIXS final states agree
  with the dense solution;
* bath shells given explicitly reproduce the ``nbath`` ligand shell.

Run with ``pytest tests/test_aim.py -s`` to see every check.
"""
import warnings

import numpy as np
import pytest
import edrixs

import xas_rixs as xr
from xas_rixs.solver import build_operator

_FAILURES = []

NIO = dict(atom='Ni', valence=2, edge='L23', ten_dq=0.56, nbath=1, delta=4.7,
           U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21, ten_dq_bath=1.44,
           temperature=10)


def check(name, ok, detail=''):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ''))
    if not ok:
        _FAILURES.append(f"{name}   {detail}".rstrip())


@pytest.fixture(autouse=True)
def _report_checks():
    _FAILURES.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
    if _FAILURES:
        pytest.fail(f"{len(_FAILURES)} check(s) failed:\n  " + "\n  ".join(_FAILURES))


def _config_averages(model, process, which):
    """Mean diagonal energy of each impurity occupancy (multiplet average)."""
    H = xr.build_hamiltonians(model, process=process)
    Hm = build_operator(H, which)
    nd = H['space_' + which].occupation(H['info']['v_mask'])
    d = np.real(Hm.diagonal())
    return {int(k): float(d[nd == k].mean()) for k in np.unique(nd)}


def test_charge_transfer_energetics():
    """Delta, U and Q as configuration averages; edrixs's level conventions."""
    for atom, val, delta, U, Q in (('Ni', 2, 4.7, 7.3, 8.5), ('Cu', 2, 2.5, 8.0, 9.0),
                                   ('Fe', 3, 3.0, 6.5, 8.0), ('Ti', 4, 4.0, 4.5, 6.0)):
        m = xr.IonModel(atom=atom, valence=val, nbath=1, delta=delta, U_dd=U, U_dc=Q,
                        v_eg=0, v_t2g=0, scale_dd=0.0, scale_dc=0.0, scale_soc_v=0,
                        scale_soc_c=0, cf='none', max_holes=2)
        n = m.resolved()['nd']
        a = _config_averages(m, 'xas', 'i')
        check(f"{atom}{val}+ E(d{n+1}L)-E(d{n}) = Delta", abs(a[n + 1] - a[n] - delta) < 1e-9)
        if n + 2 in a:
            check(f"{atom}{val}+ E(d{n+2}L2)-E(d{n+1}L) = Delta+U",
                  abs(a[n + 2] - a[n + 1] - delta - U) < 1e-9)
        if n + 2 <= 10:
            b = _config_averages(m, 'xas', 'n')
            check(f"{atom}{val}+ XAS: E(c d{n+2}L)-E(c d{n+1}) = Delta+U-Q",
                  abs(b[n + 2] - b[n + 1] - (delta + U - Q)) < 1e-9)
        c = _config_averages(m, 'xps', 'n')
        check(f"{atom}{val}+ XPS: E(c d{n+1}L)-E(c d{n}) = Delta-Q",
              abs(c[n + 1] - c[n] - (delta - Q)) < 1e-9)
        # edrixs's levels: same e_L - e_d and the same core-hole shift
        e_d, e_L = edrixs.CT_imp_bath(U, delta, n)
        e_dc, e_Lc, _ = edrixs.CT_imp_bath_core_hole(U, Q, delta, n)
        info = xr.build_hamiltonians(m)['info']
        mine = 0.0 - info['e_d']                   # ligand level at 0
        check(f"{atom}{val}+ e_L - e_d = edrixs CT_imp_bath",
              abs(mine - (e_L - e_d)) < 1e-9, f"{mine:.4f} vs {e_L - e_d:.4f}")
        # edrixs's core-hole levels absorb -6Q and its F0_dc = Q + <...> adds
        # +Q per remaining core electron (5 of them): net -Q per d electron,
        # which is what this package puts on e_d directly (average F0_dc = 0)
        shift_edrixs = (e_dc - e_Lc) - (e_d - e_L) + 5 * Q
        shift_here = info['e_d_n'] - info['e_d']
        check(f"{atom}{val}+ core-hole shift of e_d - e_L = -Q, as edrixs",
              abs(shift_edrixs - shift_here) < 1e-9 and abs(shift_here + Q) < 1e-12,
              f"edrixs {shift_edrixs:.4f}, here {shift_here:.4f}")


def test_zero_hopping_is_single_ion():
    grid = np.linspace(-6, 25, 800)
    for atom, val, edge in (('Ni', 2, 'L23'), ('Fe', 3, 'L23'), ('Cu', 2, 'L23')):
        base = dict(atom=atom, valence=val, edge=edge, ten_dq=1.0, temperature=10)
        s0 = xr.solve_ion(xr.IonModel(**base), verbose=False)
        s1 = xr.solve_ion(xr.IonModel(**base, nbath=1, delta=5.0, U_dd=7.0, U_dc=8.0,
                                      v_eg=0.0, v_t2g=0.0, max_holes=1), verbose=False)
        d = np.abs(s0.xas(grid, gamma_c=0.3).intensity - s1.xas(grid, gamma_c=0.3).intensity).max()
        check(f"{atom}{val}+ {edge} XAS: V=0 impurity == single ion", d < 1e-10, f"{d:.1e}")
        x0 = xr.xps(xr.IonModel(**base), grid, gamma_c=0.3)
        x1 = xr.xps(xr.IonModel(**base, nbath=1, delta=5.0, U_dd=7.0, U_dc=8.0,
                                v_eg=0.0, v_t2g=0.0, max_holes=1), grid, gamma_c=0.3)
        d = np.abs(x0.intensity - x1.intensity).max()
        # the impurity XPS may run on Krylov (Ritz) poles: 1e-9, not round-off
        check(f"{atom}{val}+ 2p XPS: V=0 impurity == single ion", d < 1e-9, f"{d:.1e}")


def test_sum_rules():
    cases = [('NiO', NIO),
             ('CuO-like', dict(atom='Cu', valence=2, nbath=1, delta=2.5, U_dd=8.0,
                               U_dc=9.0, ten_dq=1.0)),
             ('Ti4+ d0', dict(atom='Ti', valence=4, nbath=1, delta=4.0, U_dd=4.5,
                              U_dc=6.0, v_eg=3.0, v_t2g=1.8, ten_dq=1.8)),
             ('Ni2+ two shells', dict(atom='Ni', valence=2, delta=4.0, U_dd=7.0, U_dc=8.0,
                                      bath=[dict(energy=-1.0), dict(energy=2.0, filled=False,
                                                                    v_scale=0.5)],
                                      max_excitations=2))]
    for name, kw in cases:
        ion = xr.solve_ion(xr.IonModel(**kw), verbose=False)
        lhs, rhs = ion.info['xas_sum_iso'], ion.info['n_holes'] / 3
        check(f"{name}: isotropic XAS weight = <n_h>/3", abs(lhs - rhs) < 1e-9,
              f"{lhs:.10f} vs {rhs:.10f}, <n_d> = {ion.info['n_d']:.3f}")
        x = xr.xps(xr.IonModel(**kw))
        check(f"{name}: 2p XPS weight = 6", abs(x.info['sum_weights'] - 6) < 1e-9,
              f"{x.info['sum_weights']:.10f}")


def test_sparse_ground_state_and_krylov_rixs():
    """Sparse initial states + Krylov final states vs the dense solution."""
    dense = xr.solve_ion(xr.IonModel(**NIO), verbose=False)
    sparse = xr.solve_ion(xr.IonModel(**NIO, max_dense_i=50, n_init=4), verbose=False)
    check("sparse solver used", not sparse.complete_i, sparse.info['initial_solver'])
    k = len(sparse.gs)
    dE = np.abs(dense.E_i[:k] - sparse.E_i[:k]).max()
    check("lowest initial energies agree", dE < 1e-9, f"{dE:.1e}")
    grid = np.linspace(-5, 25, 600)
    d = np.abs(dense.xas(grid).intensity - sparse.xas(grid).intensity).max()
    check("XAS agrees", d < 1e-8, f"{d:.1e}")
    for pin, pout in (('LH', 'unpolarized'), ('LV', 'LH')):
        kw = dict(eloss=np.linspace(-0.5, 10, 500), pol_in=pin, pol_out=pout,
                  thin=np.radians(30), thout=np.radians(60), gamma_f=0.1)
        a = xr.rixs(dense, [0.0, 1.5, 6.0], **kw)
        b = xr.rixs(sparse, [0.0, 1.5, 6.0], **kw)
        rel = np.abs(a.intensity - b.intensity).max() / a.intensity.max()
        check(f"RIXS {pin}->{pout}: Krylov final states vs exact", rel < 1e-3,
              f"relative {rel:.1e} (pole binning {b.info['pole_bin']} eV)")
        tot_a, tot_b = a.pole_w.sum(axis=1), b.pole_w.sum(axis=1)
        check(f"RIXS {pin}->{pout}: total weight", np.allclose(tot_a, tot_b, rtol=1e-8),
              f"{tot_a} vs {tot_b}")


def test_lanczos_intermediate_matches_exact():
    a = xr.solve_ion(xr.IonModel(**NIO), verbose=False)
    b = xr.solve_ion(xr.IonModel(**NIO, method='lanczos'), verbose=False)
    grid = np.linspace(-5, 25, 600)
    d = np.abs(a.xas(grid).intensity - b.xas(grid).intensity).max()
    check("NiO XAS: Lanczos intermediate == exact", d < 1e-9, f"{d:.1e}")
    kw = dict(eloss=np.linspace(-0.5, 10, 400), gamma_f=0.1)
    r = np.abs(xr.rixs(a, [0, 2], **kw).intensity - xr.rixs(b, [0, 2], **kw).intensity).max()
    check("NiO RIXS: Lanczos intermediate == exact", r < 1e-9, f"{r:.1e}")


def test_explicit_bath_equals_ligand_shell():
    grid = np.linspace(-5, 25, 500)
    a = xr.solve_ion(xr.IonModel(**NIO), verbose=False)
    kw = {k: v for k, v in NIO.items() if k not in ('nbath', 'v_eg', 'v_t2g', 'ten_dq_bath')}
    b = xr.solve_ion(xr.IonModel(**kw, bath=[dict(v_eg=2.06, v_t2g=1.21, ten_dq=1.44)]),
                     verbose=False)
    c = xr.solve_ion(xr.IonModel(**kw, bath=[dict(delta=4.7, v_irrep=dict(
        a1g=2.06, b1g=2.06, eg=1.21, b2g=1.21), ten_dq=1.44)]), verbose=False)
    for name, s in (('bath=[dict]', b), ("'delta' + v_irrep", c)):
        d = np.abs(a.xas(grid).intensity - s.xas(grid).intensity).max()
        check(f"{name} == nbath=1", d < 1e-10, f"{d:.1e}")
    # an empty shell given by its own MLCT energy sits where it should
    m = xr.IonModel(atom='Ni', valence=2, delta=4.0, U_dd=7.0, U_dc=8.0,
                    bath=[dict(delta=3.0, filled=False)])
    sh = xr.build_hamiltonians(m)['info']
    a = _config_averages(xr.replace_model(m, bath=[dict(delta=3.0, filled=False, v=0.0)],
                                          scale_dd=0, scale_dc=0, scale_soc_v=0,
                                          scale_soc_c=0, cf='none'), 'xas', 'i')
    check("MLCT shell: E(d7 b) - E(d8) = its delta", abs(a[7] - a[8] - 3.0) < 1e-9,
          f"{a[7] - a[8]:.4f}, level {sh['shells'][0]['energy']:.3f}")


def test_truncation_converges():
    """Ni2+ with one shell: max_holes=2 is the complete space."""
    a = xr.solve_ion(xr.IonModel(**NIO, max_holes=None), verbose=False)
    b = xr.solve_ion(xr.IonModel(**NIO, max_holes=2), verbose=False)
    check("NiO dim(max_holes=2) == complete", a.info['dim_i'] == b.info['dim_i'],
          f"{a.info['dim_i']}")
    c = xr.solve_ion(xr.IonModel(**NIO, max_holes=1), verbose=False)
    check("NiO <n_d>: 1 vs 2 ligand holes", abs(c.info['n_d'] - b.info['n_d']) < 0.04,
          f"{c.info['n_d']:.4f} vs {b.info['n_d']:.4f}")


def test_labels():
    ion = xr.solve_ion(xr.IonModel(**NIO), verbose=False)
    lab = xr.ground_state_labels(ion)
    check("NiO <n_d> label == solver", abs(lab['n_d'] - ion.info['n_d']) < 1e-12)
    check("NiO config weights sum to 1", abs(sum(lab['config'].values()) - 1) < 1e-12)
    check("NiO total spin S ~ 1 (3A2g)", abs(lab['S_total'] - 1.0) < 0.01,
          f"S_total = {lab['S_total']:.4f}, impurity S = {lab['S']:.4f}")
    check("NiO impurity spin reduced by covalency", lab['S'] < lab['S_total'])
    check("NiO sparse ground-state vectors orthonormal",
          np.allclose(ion.V_i.conj().T @ ion.V_i, np.eye(ion.V_i.shape[1]), atol=1e-12))
    check("NiO n_eg + n_t2g = n_d", abs(lab['n_eg'] + lab['n_t2g'] - lab['n_d']) < 1e-10)
    check("NiO t2g full", abs(lab['n_t2g'] - 6) < 0.05, f"{lab['n_t2g']:.4f}")
    check("NiO ligand holes = n_d - 8", abs(lab['n_holes_L'] - (lab['n_d'] - 8)) < 1e-10)
    for dq, want in ((0.5, 'high'), (3.0, 'low')):
        lab = xr.ground_state_labels(xr.solve_ion(xr.IonModel(
            atom='Co', valence=3, ten_dq=dq, temperature=10), verbose=False))
        check(f"Co3+ 10Dq={dq}: {want} spin", lab['spin_state'] == want,
              f"S = {lab['S']:.3f}")


def test_dataset_roundtrip(tmp_path):
    """Two samples through draw -> simulate -> shard -> load, reproducibly."""
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[('Ni', 2), ('Cu', 2)], rixs=True)
    spec['observables']['rixs_L3']['ominc'] = [0.0, 2.0]
    check("theta reproducible", ds.draw_theta(spec, 3) == ds.draw_theta(spec, 3))
    check("theta differs between samples", ds.draw_theta(spec, 3) != ds.draw_theta(spec, 4))
    ds.generate(spec, 3, str(tmp_path), n_workers=1, shard_size=2, verbose=False)
    d = ds.load_dataset(str(tmp_path))
    check("all samples ok", bool(d['ok'].all()), str(d['errors']))
    check("shapes", d['xas_L'].shape == (3, 3, 331) and d['rixs_L3'].shape == (3, 2, 251)
          and d['xps_2p'].shape == (3, 341), str({k: np.shape(v) for k, v in d.items()}))
    lab = dict(zip(d['label_names'], d['labels'][0]))
    th = dict(zip(d['theta_names'], d['theta'][0]))
    one = ds.simulate(ds.draw_theta(spec, 0), spec)
    check("stored spectrum == recomputed", np.allclose(d['xas_L'][0], one['xas_L'], rtol=1e-5,
                                                       atol=1e-7 * one['xas_L'].max()))
    check("config weights sum to 1", abs(lab['w_n'] + lab['w_n1'] + lab['w_n2'] - 1) < 1e-6)
    check("U_dc = U_dd + dQ is applied",
          abs(ds.model_from_theta(ds.draw_theta(spec, 0), spec, 'L23').U_dc
              - th['U_dd'] - th['dQ']) < 1e-12)


def test_sparse_keeps_degenerate_multiplets():
    """CoO: quartets must come out whole (plain ARPACK returned 3 of 4)."""
    m = xr.IonModel(atom='Co', valence=2, nbath=1, delta=4.1, U_dd=6.8, U_dc=8.6,
                    v_eg=2.0, v_t2g=1.2, ten_dq=0.25, temperature=300)
    d = xr.solve_ion(xr.replace_model(m, max_dense_i=5000), verbose=False)
    s = xr.solve_ion(xr.replace_model(m, method='lanczos', n_kryl=200, n_kryl_f=200),
                     verbose=False)
    check("sparse solver used", not s.complete_i and d.complete_i)
    k = len(s.E_i)
    dE = np.abs(s.E_i - d.E_i[:k]).max()
    check(f"lowest {k} energies (with degeneracies) == dense", dE < 1e-9, f"{dE:.1e}")
    check("same thermally populated set", len(s.gs) == len(d.gs), f"{len(s.gs)} vs {len(d.gs)}")
    kw = dict(eloss=np.linspace(-0.5, 10, 600), gamma_f=0.08, pol_in='LV')
    a = xr.rixs(d, [-1.0, 0.0, 3.0], **kw).intensity
    b = xr.rixs(s, [-1.0, 0.0, 3.0], **kw).intensity
    rel = np.abs(a - b).max() / a.max()
    check("RIXS: sparse + two-pass Lanczos vs exact", rel < 2e-4, f"{rel:.1e}")


def test_effective_charge_transfer_matches_edrixs_example05():
    """Lowest-state CT gap for edrixs's NiO example_03 inputs is 5.479 eV."""
    import edrixs
    zi = edrixs.utils.get_atom_data('Ni', '3d', 8, edge='L3')['v_soc_i'][0]
    B = tuple(0.162 / (2 * np.sqrt(6)) * np.array([1., 1., 2.]))
    m = xr.IonModel(atom='Ni', valence=2, param_source='edrixs', nbath=1,
                    delta=4.7, U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21,
                    ten_dq=0.56, ten_dq_bath=1.44, ext_B=B, soc_v_i=zi, soc_v_n=zi)
    ct = xr.charge_transfer_energies(m)
    assert abs(ct['delta_eff'] - 5.479) < 1e-3
    assert ct['delta'] == 4.7


def test_band_shells_discretisation():
    """Sum of V_k^2 is V^2; one window is a ligand shell at the band centroid."""
    for shape in ('semielliptic', 'flat'):
        b = xr.band_shells(-3.0, 3.0, 4, v_eg=2.0, v_t2g=1.2, shape=shape)
        assert abs(sum(s['v_eg'] ** 2 for s in b) - 4.0) < 1e-5
        assert abs(sum(s['v_t2g'] ** 2 for s in b) - 1.44) < 1e-5
        assert abs(sum(s['energy'] * s['v_eg'] ** 2 for s in b)) < 1e-5   # centroid 0
    m = xr.band_shells(-4.0, 2.0, 2, v=1.0, fermi=0.0, n_empty=3)
    assert [s['filled'] for s in m] == [True, True, False, False, False]
    assert abs(sum(s['v'] ** 2 for s in m) - 1.0) < 1e-5
    one = xr.band_shells(-1.5, 1.5, 1, v_eg=2.06, v_t2g=1.21)
    kw = dict(atom='Ni', valence=2, delta=4.7, U_dd=7.3, U_dc=8.5, ten_dq=0.56)
    a = xr.solve_ion(xr.IonModel(**kw, bath=one), verbose=False)
    b = xr.solve_ion(xr.IonModel(**kw, nbath=1, v_eg=2.06, v_t2g=1.21), verbose=False)
    assert np.allclose(a.E_i, b.E_i, atol=1e-8)


def test_core_hole_shell_overrides():
    """Per-shell delta / delta_n (LMCT and MLCT) are configuration averages."""
    kw = dict(atom='Fe', valence=2, delta=3.0, U_dd=4.0, U_dc=5.5, scale_dd=0.0,
              scale_dc=0.0, scale_soc_v=0, scale_soc_c=0, cf='none',
              max_holes=1, max_electrons=1)
    n = 6
    lm = xr.IonModel(**kw, bath=[dict(delta=4.06, delta_n=1.56, v=0.0)])
    a, b = _config_averages(lm, 'xas', 'i'), _config_averages(lm, 'xas', 'n')
    check("LMCT ground delta", abs(a[n + 1] - a[n] - 4.06) < 1e-9)
    check("LMCT core-hole delta_n", abs(b[n + 2] - b[n + 1] - 1.56) < 1e-9)
    ml = xr.IonModel(**kw, bath=[dict(delta=2.06, delta_n=1.56, filled=False, v=0.0)])
    a, b = _config_averages(ml, 'xas', 'i'), _config_averages(ml, 'xas', 'n')
    check("MLCT ground delta", abs(a[n - 1] - a[n] - 2.06) < 1e-9)
    check("MLCT core-hole delta_n", abs(b[n] - b[n + 1] - 1.56) < 1e-9)
    # without overrides the core-hole values follow U and Q
    ml0 = xr.IonModel(**kw, bath=[dict(delta=2.06, filled=False, v=0.0)])
    b = _config_averages(ml0, 'xas', 'n')
    check("MLCT core-hole default = delta - U + Q", abs(b[n] - b[n + 1] - (2.06 - 4.0 + 5.5)) < 1e-9)
    # core-hole hopping override changes only the core-hole Hamiltonian
    H0 = xr.build_hamiltonians(xr.IonModel(**kw, bath=[dict(delta=2.0, filled=False, v_eg=0.0, v_t2g=1.9)]))
    H1 = xr.build_hamiltonians(xr.IonModel(**kw, bath=[dict(delta=2.0, filled=False, v_eg=0.0, v_t2g=1.9, v_eg_n=1.0)]))
    assert np.allclose(H0['emat_i'], H1['emat_i'])
    assert not np.allclose(H0['emat_n'], H1['emat_n'])


def test_orbital_limit():
    """More spin-orbitals than a 64-bit Fock state holds is a clear error."""
    m = xr.IonModel(atom='Ni', valence=2, delta=1.0, U_dd=5.0, U_dc=6.0,
                    bath=xr.band_shells(-2.0, 2.0, 5, v=1.0), max_holes=1)
    with pytest.raises(ValueError, match='64-bit'):
        xr.build_hamiltonians(m)


def test_nio_band_bath_fluorescence_like_ct():
    """NiO (Haverkort set, Magnuson geometry): a 5 eV O 2p band puts the
    charge-transfer peak of spectrum D (856.5 eV) at the measured ~5.6 eV loss;
    one ligand level does not, and the ground state barely changes."""
    from pathlib import Path
    base = dict(atom='Ni', valence=2, ten_dq=0.56, delta=4.7, U_dd=7.3, U_dc=8.5,
                reference='peak', temperature=300)
    hyb = dict(v_eg=2.06, v_t2g=1.21, ten_dq=1.44)
    eloss = np.linspace(-1, 14, 900)
    kw = dict(pol_in='LH', pol_out='unpolarized', thin=np.radians(20), thout=np.radians(70),
              gamma_c=[[14.25, 0.3], [16.25, 0.4]], gamma_f=0.1, gauss_fwhm=0.65)
    cw = (eloss > 3.6) & (eloss < 11)
    dw = (eloss > 0.6) & (eloss < 3.6)
    out = {}
    for W in (0.0, 5.0):
        bath = [hyb] if W == 0 else xr.band_shells(-W / 2, W / 2, 4, **hyb)
        ion = xr.solve_ion(xr.IonModel(**base, bath=bath), verbose=False)
        y = xr.rixs(ion, [856.5 - 853.216], eloss, **kw).intensity[0]
        out[W] = (eloss[cw][np.argmax(y[cw])], y[cw].max() / y[dw].max(), ion.info['n_d'])
    check("band: D CT peak at 5.6 +- 0.3 eV", abs(out[5.0][0] - 5.6) < 0.3, f"{out[5.0][0]:.2f}")
    check("band: CT stronger than d-d at D", out[5.0][1] > 1.0, f"{out[5.0][1]:.2f}")
    check("one level: no CT peak near 5.6 eV at D", abs(out[0.0][0] - 5.6) > 1.0, f"{out[0.0][0]:.2f}")
    check("ground state almost unchanged", abs(out[5.0][2] - out[0.0][2]) < 0.05,
          f"{out[0.0][2]:.3f} -> {out[5.0][2]:.3f}")
    # the digitised spectrum D has its CT peak there too
    d = np.loadtxt(Path(__file__).resolve().parents[1] / 'data' / 'digitized' /
                   'magnuson2002_NiO_RIXS_D.csv', delimiter=',', comments='#')
    s = d[:, 1] > 3.6
    check("digitised D CT peak 5.6 +- 0.2 eV", abs(d[s, 1][np.argmax(d[s, 2])] - 5.6) < 0.2)


def test_digitized_data_have_sources():
    """Every digitised curve names its source (with a DOI) and loads as numbers."""
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / 'data' / 'digitized'
    files = sorted(folder.glob('*.csv'))
    assert len(files) >= 15
    for f in files:
        head = [ln for ln in f.read_text().splitlines()[:8] if ln.startswith('#')]
        check(f"{f.name}: source + doi", any('doi:' in ln for ln in head))
        d = np.loadtxt(f, delimiter=',', comments='#')
        check(f"{f.name}: numeric, >100 rows", d.ndim == 2 and len(d) > 100 and np.isfinite(d).all())


def test_dataset_band_width():
    """band_width = 0 is the single ligand level; > 0 builds n_band shells."""
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[('Ni', 2)], band=True)
    th = ds.draw_theta(spec, 3)
    assert 2.0 <= th['band_width'] <= 7.0
    m = ds.model_from_theta(th, spec, 'L23')
    assert len(m.bath) == 4
    v2 = sum(s_['v_eg'] ** 2 for s_ in m.bath)
    assert abs(v2 - th['v_eg'] ** 2) < 1e-6
    th0 = dict(th, band_width=0.0)
    a = xr.solve_ion(ds.model_from_theta(th0, spec, 'L23'), verbose=False)
    spec1 = ds.default_spec(ions=[('Ni', 2)])
    th1 = {k: v for k, v in th.items() if k != 'band_width'}
    b = xr.solve_ion(ds.model_from_theta(th1, spec1, 'L23'), verbose=False)
    assert np.allclose(a.E_i, b.E_i, atol=1e-8)
    out = ds.simulate(th, dict(spec, observables={k: v for k, v in spec['observables'].items()
                                                  if k == 'xas_L'}))
    assert np.isfinite(out['xas_L']).all() and abs(out['labels']['n_d'] - 8.1) < 0.4


def test_general_bath_topologies():
    """Mixed-topology driver: limits, conventions, ligand shifts, round trip."""
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[('Ni', 2)], topologies='all')
    # every topology appears, ligand classes shift delta as specified
    seen, lig_delta = set(), {}
    for i in range(400):
        th = ds.draw_theta(spec, i)
        seen.add(th['bath_type'])
        if th['bath_type'] == 'ligand':
            lig_delta.setdefault(th['ligand'], []).append(th['delta'])
    check("all four topologies drawn", seen == set(ds.BATH_TYPES), str(sorted(seen)))
    lo, hi = spec['priors']['delta'][1], spec['priors']['delta'][2]
    for lig, vals in lig_delta.items():
        sh = spec['ligands'][lig]['delta_shift']
        check(f"ligand {lig}: delta in shifted box", lo + sh - 1e-9 <= min(vals)
              and max(vals) <= hi + sh + 1e-9)
    base = dict(atom='Ni', valence=2, delta=4.0, U_dd=7.0, dQ=1.5, v_eg=2.0, r_t2g=0.55,
                ten_dq=0.6, ten_dq_bath=1.0, scale=0.8, temperature=300.0)
    # 'ligand' with zero width is the single ligand level
    a = xr.solve_ion(ds.model_from_theta(dict(base, bath_type='ligand', ligand='O',
                                              band_width=0.0), spec, 'L23'), verbose=False)
    b = xr.solve_ion(ds.model_from_theta(base, ds.default_spec(ions=[('Ni', 2)]), 'L23'),
                     verbose=False)
    check("ligand W=0 == one level", np.allclose(a.E_i, b.E_i, atol=1e-8))
    # two_ligand: group 2 sits ddelta2 higher in charge-transfer energy
    m = ds.model_from_theta(dict(base, bath_type='two_ligand', ligand='O', band_width=0.0,
                                 band_width2=0.0, ddelta2=1.3, v2_scale=0.5), spec, 'L23')
    check("two_ligand: second level -ddelta2", abs(m.bath[1]['energy'] + 1.3) < 1e-12
          and m.bath[0].get('energy', 0.0) == 0.0)
    check("two_ligand: v2 scaled", abs(m.bath[1]['v_eg'] - 1.0) < 1e-12)
    # donor_acceptor: the empty shell is placed at its own delta (V = 0 averages)
    m = ds.model_from_theta(dict(base, bath_type='donor_acceptor', ligand='pi_acceptor',
                                 band_width=0.0, delta_acc=2.5, v_acc=0.0, r_acc_eg=0.0,
                                 v_eg=0.0), spec, 'L23')
    av = _config_averages(m, 'xas', 'i')
    check("acceptor: E(d7 pi) - E(d8) = delta_acc", abs(av[7] - av[8] - 2.5) < 1e-9,
          f"{av[7] - av[8]:.6f}")
    check("donor: E(d9 L) - E(d8) = delta", abs(av[9] - av[8] - 4.0) < 1e-9)
    # metal: filled below and empty above the Fermi level, same total hopping
    m = ds.model_from_theta(dict(base, bath_type='metal', ligand='metal', band_width=4.0,
                                 fermi_frac=0.75), spec, 'L23')
    check("metal: 2 filled + 2 empty shells", [s_['filled'] for s_ in m.bath]
          == [True, True, False, False])
    check("metal: filled below E_F", all((s_['energy'] < 0) == s_['filled'] for s_ in m.bath))
    check("metal: sum V^2 = V^2", abs(sum(s_['v_eg'] ** 2 for s_ in m.bath) - 4.0) < 1e-5)


def test_general_bath_dataset_roundtrip(tmp_path):
    """A mixed shard keeps one theta layout, the topology strings and the labels."""
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[('Ni', 2), ('Cu', 2)], topologies='all')
    spec['observables'] = {'xas_L': spec['observables']['xas_L']}
    ds.generate(spec, n=8, out_dir=str(tmp_path), n_workers=2, shard_size=8, verbose=False)
    d = ds.load_dataset(str(tmp_path))
    check("all ok", bool(d['ok'].all()), str(d['errors']))
    check("theta layout", list(d['theta_names']) == ds.theta_names(spec))
    check("topology strings stored", set(d['bath_type']) <= set(ds.BATH_TYPES))
    names = list(d['label_names'])
    check("covalency labels", {'h_bath', 'e_bath', 'w_nm1'} <= set(names))
    nd = d['labels'][:, names.index('n_d')]
    check("sum rule on every sample", np.allclose(d['xas_sum_iso'], (10 - nd) / 3, atol=1e-6))
    again = [ds.draw_theta(spec, i)['bath_type'] for i in range(8)]
    check("reproducible draws", list(d['bath_type']) == again)


def test_arpack_stall_returns_converged_pairs():
    """A window ending inside a large degenerate level must not stall or raise.

    Regression: a metallic-bath Co³⁺ sample (25 states within 0.1 eV, then a
    15-fold level) made a deflation pass run ~10⁵ ARPACK iterations and raise.
    """
    import scipy.sparse as sp
    from xas_rixs import solver
    rng = np.random.default_rng(3)
    n = 600
    d = np.concatenate([np.repeat([0.0, 0.002, 0.008, 0.05, 0.09], [1, 3, 3, 3, 3]),
                        np.full(15, 0.445), np.linspace(1.0, 40.0, n - 28)])
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    H = sp.csr_matrix((Q * d) @ Q.conj().T)
    # forced stall: a 1-iteration cap still returns whatever converged, or retries
    e, v = solver._eigsh_sa(H, 8, 20, rng.standard_normal(n).astype(complex), maxiter=1)
    check("stalled eigsh returns pairs", len(e) >= 1 and v.shape == (n, len(e)))
    # k = 9 cuts the 0.05 triplet: its third member must be added
    E, V = solver.complete_lowest(H, 9)
    check("split multiplet completed", len(E) >= 10, f"{len(E)}")
    check("matches dense", np.abs(np.sort(E)[:10] - d[:10]).max() < 1e-9)
