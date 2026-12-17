#!/usr/bin/env python
"""
Anderson impurity model: validation against the literature and exact limits.

    python examples/aim_examples.py            # list the figures
    python examples/aim_examples.py all        # make every figure
    python examples/aim_examples.py 1 3        # some of them

Figures 12-15 overlay the models on spectra digitised from published figures
(``data/digitized/``, sources and DOIs in its README).

Writes ``docs/figures/aim_<n>_*.png`` and the extracted feature energies and
ratios to ``output/aim/metrics.json`` (used by ``docs/aim_validation.md``).

Every parameter set below is taken from a publication (``LIT``, with the
source); experimental feature energies (``EXP``) likewise.  Where a source
gave only part of a set, the missing values are marked ``illustrative`` in
the figure.  Nothing is fitted.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import xas_rixs as xr

warnings.filterwarnings('ignore', message='.*not tabulated.*')
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'docs' / 'figures'
OUT = ROOT / 'output' / 'aim'
METRICS = OUT / 'metrics.json'

# ---- style (same inks and validated categorical slots as the earlier reports)
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SERIES = [BLUE, ORANGE, AQUA]
SEQ = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd',
       '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
EXPC = '#52514e'
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Arial Unicode MS', 'DejaVu Sans'],
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'axes.linewidth': 0.6,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2,
    'ytick.labelcolor': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'legend.frameon': False,
    'lines.linewidth': 1.6,
})

# ----------------------------------------------------------------------------
# literature parameter sets (eV).  U = U_dd, Q = U_dc (core-hole potential).
# ----------------------------------------------------------------------------
LIT = {
    'NiO_H': dict(atom='Ni', valence=2, delta=4.7, U_dd=7.3, U_dc=8.5, v_eg=2.06,
                  v_t2g=1.21, ten_dq=0.56, ten_dq_bath=1.44,
                  src='Haverkort et al. PRB 85, 165113 (2012); EDRIXS AIM example'),
    'NiO_G': dict(atom='Ni', valence=2, delta=4.4, U_dd=6.5, U_dc=7.8, v_eg=2.1,
                  v_t2g=1.2, ten_dq=0.45, src='Ghiasi et al. PRB 100, 075146 (2019)'),
    'CoO_G': dict(atom='Co', valence=2, delta=4.1, U_dd=6.8, U_dc=8.6, v_eg=2.0,
                  v_t2g=1.2, ten_dq=0.25, src='Ghiasi et al. (2019)'),
    'Fe2O3_G': dict(atom='Fe', valence=3, delta=3.7, U_dd=6.4, U_dc=8.4, v_eg=2.5,
                    v_t2g=1.3, ten_dq=0.5, src='Ghiasi et al. (2019)'),
    'FeTiO3_G': dict(atom='Fe', valence=2, delta=3.5, U_dd=6.4, U_dc=8.0, v_eg=2.1,
                     v_t2g=1.3, ten_dq=0.25, src='Ghiasi et al. (2019)'),
    'MnO_H': dict(atom='Mn', valence=2, delta=8.0, U_dd=5.5, U_dc=7.2, v_eg=1.92,
                  v_t2g=1.15, ten_dq=0.67, ten_dq_bath=1.06, src='Haverkort et al. (2012)'),
    'SrTiO3_H': dict(atom='Ti', valence=4, delta=6.0, U_dd=6.0, U_dc=8.0, v_eg=4.03,
                     v_t2g=2.35, ten_dq=1.79, ten_dq_bath=1.98,
                     src='Haverkort et al. (2012)'),
    'SrTiO3_K': dict(atom='Ti', valence=4, delta=3.0, U_dd=4.5, U_dc=5.4, v_eg=4.01,
                     v_t2g=2.33, ten_dq=1.97, src='Hariki et al. PRB 106, 205138 (2022)'),
    'La2CuO4': dict(atom='Cu', valence=2, delta=2.3, U_dd=8.0, U_dc=9.0, v_eg=2.5,
                    v_t2g=1.25, ten_dq=1.0,
                    src='Delta: Tanaka et al. JPSJ 60, 3893 (1991); U, Q, V illustrative'),
}

#: measured features, relative to the main line (eV) unless stated
EXP = {
    'NiO_XAS': dict(shoulder=1.8, satellite=6.0, L2=(17.2, 18.4),
                    src='Magnuson et al. JPCM 14, 3669 (2002), Fig. 1 (+-0.3)'),
    'NiO_RIXS_dd': dict(bands=[(1.05, 1.15), (1.6, 1.8), (2.75, 3.0)],
                        src='Magnuson (2002); Haverkort PRL 99, 257401 (2007)'),
    'NiO_RIXS_ct': dict(lines=[5.7, 8.2], src='Magnuson (2002)'),
    'NiO_XPS': dict(satellite=(6.0, 7.0), src='Ghiasi et al. (2019): ~854 / ~861 eV'),
    'CoO_XPS': dict(satellite=(6.5, 7.5), src='Ghiasi et al. (2019): ~780 / ~787 eV'),
    'SrTiO3_XPS': dict(satellite=13.4, src='Hariki et al. (2022), Table I'),
    'La2CuO4_XPS': dict(satellite=8.75, ratio=0.41,
                        src='Vasquez et al. JPCM 13, 7977 (2001)'),
}


def model(key, **kw):
    p = {k: v for k, v in LIT[key].items() if k != 'src'}
    p.update(kw)
    p.setdefault('nbath', 1)
    p.setdefault('temperature', 300)
    return xr.IonModel(**p)


def single_ion(key, **kw):
    p = {k: v for k, v in LIT[key].items() if k not in ('src', 'delta', 'v_eg', 'v_t2g',
                                                         'ten_dq_bath', 'U_dd', 'U_dc')}
    p.update(kw)
    p.setdefault('temperature', 300)
    return xr.IonModel(**p)


def _metrics_update(key, value):
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    data[key] = value
    METRICS.write_text(json.dumps(data, indent=2, default=float))


#: also write a vector PDF next to each PNG (tools/nio_demo_figures.py sets this)
SAVE_PDF = False


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight')
    if SAVE_PDF:
        fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote docs/figures/{name}.png')


def _peaks(x, y, lo, hi, min_rel=0.02):
    """Local maxima of y in [lo, hi] above min_rel of the global maximum."""
    m = (x >= lo) & (x <= hi)
    i = np.flatnonzero(m)
    i = i[(i > 0) & (i < len(y) - 1)]
    i = i[(y[i] > y[i - 1]) & (y[i] >= y[i + 1]) & (y[i] > min_rel * y.max())]
    return x[i], y[i]


def _exp_tick(ax, x, label=None, y=0.985):
    ax.axvline(x, color=EXPC, lw=0.7, ls=(0, (2, 2)), zorder=0)
    if label:
        ax.annotate(label, (x, y), xycoords=('data', 'axes fraction'), ha='left',
                    va='top', fontsize=7, color=INK2, xytext=(2, 0),
                    textcoords='offset points')


def _exp_band(ax, lo, hi, label=None):
    ax.axvspan(lo, hi, color='#e4e3df', lw=0, zorder=0)
    if label:
        ax.annotate(label, (hi, 0.985), xycoords=('data', 'axes fraction'),
                    ha='left', va='top', fontsize=7, color=INK2, xytext=(2, 0),
                    textcoords='offset points')


def _gamma_L23(ion_or_model, g3=0.3, g2=0.55):
    """L3 / L2 Lorentzian widths as breakpoints on a peak-referenced axis."""
    zeta = xr.build_hamiltonians(ion_or_model)['info']['zeta_c']
    split = 1.5 * zeta
    return [[split - 3.0, g3], [split - 1.0, g2]]


# ----------------------------------------------------------------------------
# 1. NiO L2,3 XAS
# ----------------------------------------------------------------------------
NIO_B = (0.0, 0.0, 0.0)     # paramagnetic: no exchange field (see docs/aim_validation.md)


def example_1_nio_xas():
    """NiO L2,3 XAS: single ion vs impurity model vs measured features."""
    E0 = 853.3
    m_aim = model('NiO_H', ext_B=NIO_B, reference='peak', shift=E0)
    m_ion = single_ion('NiO_H', ext_B=NIO_B, reference='peak', shift=E0)
    gam = [[E0 + a, g] for (a, g) in _gamma_L23(m_aim, 0.24, 0.5)]
    grid = np.linspace(E0 - 5, E0 + 24, 2400)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    res = {}
    for c, (lbl, m) in zip(SERIES, (('single ion (V = 0)', m_ion),
                                    ('impurity model', m_aim))):
        ion = xr.solve_ion(m, verbose=False)
        spec = xr.xas(ion, grid, gamma_c=gam, gauss_fwhm=0.25)
        y = spec.intensity / spec.intensity.max()
        extra = f",  $\\langle n_d\\rangle$ = {ion.info['n_d']:.2f}" if m.has_bath else ''
        ax.plot(grid, y, color=c, label=lbl + extra)
        px, py = _peaks(grid, y, E0 - 1, E0 + 22)
        res[lbl] = dict(peaks=[round(float(p - E0), 3) for p in px],
                        heights=[round(float(h), 3) for h in py], n_d=ion.info['n_d'])
    e = EXP['NiO_XAS']
    _exp_tick(ax, E0)
    _exp_tick(ax, E0 + e['shoulder'], 'shoulder')
    _exp_tick(ax, E0 + e['satellite'], 'satellite')
    for k, x in enumerate(e['L2']):
        _exp_tick(ax, E0 + x, 'L₂ doublet' if k == 0 else None)
    ax.set_xlabel('photon energy (eV); strongest L₃ peak placed at 853.3 eV')
    ax.set_ylabel('absorption (normalised)')
    ax.set_ylim(0, 1.12)
    ax.set_title('NiO Ni L₂,₃ XAS, parameters of Haverkort et al. (2012)')
    ax.legend(loc='center right', fontsize=8)
    fig.text(0.01, -0.03, 'dashed lines: measured feature energies (Magnuson et al. 2002, '
             '±0.3 eV); nothing fitted', fontsize=7, color=INK2)
    _save(fig, 'aim_1_nio_xas')
    _metrics_update('nio_xas', res)


# ----------------------------------------------------------------------------
# 2. NiO L3 RIXS
# ----------------------------------------------------------------------------
def example_2_nio_rixs():
    """NiO L3 RIXS: d-d and charge-transfer excitations."""
    m = model('NiO_H', ext_B=NIO_B, reference='peak', temperature=20)
    ion = xr.solve_ion(m, verbose=False)
    ion0 = xr.solve_ion(single_ion('NiO_H', ext_B=NIO_B, reference='peak',
                                   temperature=20), verbose=False)
    ominc = np.linspace(-3, 9, 121)
    eloss = np.linspace(-0.5, 11, 700)
    kw = dict(pol_in='LH', pol_out='unpolarized', thin=np.radians(20),
              thout=np.radians(110), gamma_c=0.3, gamma_f=0.1, gauss_fwhm=0.1)
    rmap = xr.rixs(ion, ominc, eloss, **kw)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.0),
                                 gridspec_kw=dict(width_ratios=[1, 1.25]))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', ['#ffffff'] + SEQ)
    img = rmap.intensity / rmap.intensity.max()
    a1.pcolormesh(eloss, ominc, np.sqrt(img), cmap=cmap, shading='auto', rasterized=True)
    a1.set_xlabel('energy loss (eV)')
    a1.set_ylabel('incident energy (eV, L₃ peak = 0)')
    a1.set_title('impurity model, RIXS map (√ intensity)')
    for k, (lbl, io) in enumerate((('impurity model', ion), ('single ion (V = 0)', ion0))):
        r = xr.rixs(io, [0.0], eloss, **kw)
        y = r.intensity[0] / r.intensity[0][eloss > 0.6].max()
        a2.plot(eloss, y, color=MUTED if k else BLUE, lw=1.0 if k else 1.6, label=lbl)
        if k == 0:
            px, py = _peaks(eloss, y, 0.6, 10.5, min_rel=0.01)
            dd = [round(float(p), 3) for p, h in zip(px, py) if p < 4]
            ct = [round(float(p), 3) for p, h in zip(px, py) if p >= 4]
            # charge-transfer band: centroid of 4-10 eV at the satellite energy
            r2 = xr.rixs(io, [6.0], eloss, **kw)
            w = r2.intensity[0] * ((eloss > 4) & (eloss < 10.5))
            ct_centroid = float(np.sum(eloss * w) / w.sum())
    for (lo, hi) in EXP['NiO_RIXS_dd']['bands']:
        _exp_band(a2, lo, hi)
    for x in EXP['NiO_RIXS_ct']['lines']:
        _exp_tick(a2, x, 'CT (exp.)')
    a2.set_ylim(0, 1.15)
    a2.set_xlabel('energy loss (eV)')
    a2.set_ylabel('intensity (d–d max = 1)')
    a2.set_title('at the L₃ peak; π in, no analyser, 2θ = 130°')
    a2.legend(loc='center right', fontsize=8)
    fig.text(0.01, -0.03, 'grey bands: measured d–d excitations (RIXS, optical, IXS: '
             '~1.1, 1.6–1.8, 2.8–3.0 eV); dashed: charge-transfer losses (Magnuson 2002)',
             fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, 'aim_2_nio_rixs')
    _metrics_update('nio_rixs', dict(dd_peaks=dd, ct_peaks=ct,
                                     ct_centroid_at_satellite=ct_centroid))


# ----------------------------------------------------------------------------
# 3. NiO 2p XPS, configuration-resolved
# ----------------------------------------------------------------------------
def _xps_features(res, lo, hi, so_cut):
    """Main line, strongest satellite in [lo, hi] and the area ratio (2p3/2 only)."""
    x, y = res.omega, res.intensity
    px, py = _peaks(x, y, lo, hi, min_rel=0.01)
    sat = float(px[np.argmax(py)]) if len(px) else None
    e, w = res.poles[:, 0], res.poles[:, 1]
    ratio = None
    if sat is not None:
        mid = 0.5 * sat
        main_w = w[(e > -3) & (e < mid)].sum()
        sat_w = w[(e >= mid) & (e < so_cut)].sum()
        ratio = float(sat_w / main_w)
    return dict(satellite=sat, ratio=ratio)


def example_3_nio_xps():
    """NiO 2p XPS: the well-screened main line and the d8-like satellite."""
    m = model('NiO_G', reference='peak')
    gam = _gamma_L23(m, 0.35, 0.7)
    grid = np.linspace(-4, 26, 1500)
    res = xr.xps(m, grid, gamma_c=gam, gauss_fwhm=0.5)
    res0 = xr.xps(single_ion('NiO_G', reference='peak'), grid, gamma_c=gam, gauss_fwhm=0.5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    for c, (lbl, r) in zip(SERIES, (('single ion (V = 0)', res0),
                                    (f"impurity model, $\\langle n_d\\rangle$ = {res.info['n_d']:.2f}", res))):
        a1.plot(grid, r.intensity / r.intensity.max(), color=c, label=lbl)
    _exp_band(a1, *EXP['NiO_XPS']['satellite'], 'satellite (exp.)')
    a1.legend(loc='center right', fontsize=8)
    a1.set_ylim(0, 1.12)
    a1.set_title('NiO Ni 2p XPS, parameters of Ghiasi et al. (2019)')
    a1.set_xlabel('binding energy relative to the 2p₃/₂ main line (eV)')
    a1.set_ylabel('intensity (normalised)')
    parts = res.by_configuration(grid, gamma_c=gam, gauss_fwhm=0.5)
    tot = res.intensity / res.intensity.max()
    a2.plot(grid, tot, color=MUTED, lw=1.0)
    a2.annotate('total', (grid[np.argmax(tot)] + 0.6, 0.97), fontsize=7.5, color=INK2)
    names = {8: r'$d^8$', 9: r'$d^9\underline{L}$', 10: r'$d^{10}\underline{L}^2$'}
    for c, (n, y) in zip(SERIES, sorted(parts.items())):
        gsw = res.info['gs_config'].get(n, 0.0)
        a2.plot(grid, y / res.intensity.max(), color=c,
                label=f"final state {names.get(n, n)}  (ground state: {100 * gsw:.1f} %)")
    a2.legend(loc='upper right', fontsize=7.5)
    a2.set_title('split by the d count of the final state (core hole present)')
    a2.set_xlabel('binding energy (eV)')
    fig.tight_layout()
    _save(fig, 'aim_3_nio_xps')
    f = _xps_features(res, 3, 12, 14)
    f['gs_config'] = res.info['gs_config']
    _metrics_update('nio_xps', f)


# ----------------------------------------------------------------------------
# 4. the Delta series
# ----------------------------------------------------------------------------
def example_4_delta_series():
    """Ni2+: XAS, XPS and the ground state as the charge-transfer energy moves."""
    deltas = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
    cols = [SEQ[i] for i in np.linspace(0, len(SEQ) - 1, len(deltas)).astype(int)]
    gx = np.linspace(-4, 14, 1200)
    gp = np.linspace(-6, 20, 1400)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.0, 3.9))
    for k, (d, c) in enumerate(zip(deltas, cols)):
        m = model('NiO_H', delta=d, reference='peak')
        ion = xr.solve_ion(m, verbose=False)
        x = xr.xas(ion, gx, gamma_c=0.3, gauss_fwhm=0.25)
        a1.plot(gx, x.intensity / x.intensity.max() + 0.9 * k, color=c)
        a1.annotate(f'Δ = {d:g}', (12.5, 0.9 * k + 0.15), fontsize=7.5, color=INK2)
        p = xr.xps(m, gp, gamma_c=0.4, gauss_fwhm=0.4)
        a2.plot(gp, p.intensity / p.intensity.max() + 0.9 * k, color=c)
    for a, t, xl in ((a1, 'L₃ XAS', 'photon energy (eV)'),
                     (a2, '2p XPS', 'binding energy (eV)')):
        a.set_yticks([])
        a.set_title(f'Ni²⁺ {t} vs Δ')
        a.set_xlabel(xl)
    dd = np.linspace(-4, 10, 57)
    w = {8: [], 9: [], 10: []}
    for d in dd:
        lab = xr.ground_state_labels(xr.solve_ion(model('NiO_H', delta=d), verbose=False,
                                                  intermediate=False))
        for n in w:
            w[n].append(lab['config'].get(n, 0.0))
    for c, (n, lbl) in zip(SERIES, ((8, r'$d^8$'), (9, r'$d^9\underline{L}$'), (10, r'$d^{10}\underline{L}^2$'))):
        a3.plot(dd, w[n], color=c, label=lbl)
        i = int(np.argmax(w[n])) if n != 9 else len(dd) // 2
    a3.axvline(4.7, color=EXPC, lw=0.7, ls=(0, (2, 2)))
    a3.annotate('NiO', (4.8, 0.92), fontsize=7.5, color=INK2)
    a3.set_xlabel('Δ (eV)')
    a3.set_ylabel('weight in the ground state')
    a3.set_title('ground-state composition')
    a3.legend(loc='center right', fontsize=8)
    fig.tight_layout()
    _save(fig, 'aim_4_delta_series')
    _metrics_update('delta_series', dict(delta=dd.tolist(), w8=w[8], w9=w[9], w10=w[10]))


# ----------------------------------------------------------------------------
# 5. 2p XPS gallery
# ----------------------------------------------------------------------------
XPS_GALLERY = [('NiO_G', 'NiO  Ni²⁺', 'NiO_XPS', (3, 12)),
               ('CoO_G', 'CoO  Co²⁺', 'CoO_XPS', (3, 12)),
               ('FeTiO3_G', 'FeTiO₃  Fe²⁺', None, (3, 11)),
               ('Fe2O3_G', 'α-Fe₂O₃  Fe³⁺', None, (3, 11)),
               ('SrTiO3_K', 'SrTiO₃  Ti⁴⁺', 'SrTiO3_XPS', (7, 20)),
               ('La2CuO4', 'La₂CuO₄  Cu²⁺', 'La2CuO4_XPS', (4, 14))]


def example_5_xps_gallery():
    """2p XPS of six oxides from published impurity-model parameters."""
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    out = {}
    for ax, (key, title, ekey, win) in zip(axes.ravel(), XPS_GALLERY):
        t = time.time()
        m = model(key, reference='peak')
        if m.resolved()['nd'] in (5, 4, 3) or key.startswith('SrTiO3'):
            m = xr.replace_model(m, n_kryl=500)
        gam = _gamma_L23(m, 0.4, 0.8)
        grid = np.linspace(-5, 30, 1400)
        res = xr.xps(m, grid, gamma_c=gam, gauss_fwhm=0.6)
        res0 = xr.xps(single_ion(key, reference='peak'), grid, gamma_c=gam, gauss_fwhm=0.6)
        ax.plot(grid, res0.intensity / res0.intensity.max(), color=MUTED, lw=1.0,
                label='single ion')
        ax.plot(grid, res.intensity / res.intensity.max(), color=BLUE,
                label=f"impurity, $\\langle n_d\\rangle$ = {res.info['n_d']:.2f}")
        zeta = xr.build_hamiltonians(m, process='xps')['info']['zeta_c']
        f = _xps_features(res, win[0], win[1], 1.5 * zeta - 2)
        f.update(n_d=res.info['n_d'], dim=res.info['dim_n'], seconds=time.time() - t,
                 source=LIT[key]['src'])
        if ekey:
            e = EXP[ekey]
            s = e['satellite']
            if isinstance(s, tuple):
                _exp_band(ax, *s, 'sat. (exp.)')
            else:
                _exp_tick(ax, s, 'sat. (exp.)')
            f['exp'] = {k: v for k, v in e.items() if k != 'src'}
        out[key] = f
        ax.set_title(title)
        ax.set_yticks([])
        ax.legend(loc='upper right', fontsize=7, bbox_to_anchor=(1.0, 0.9))
        note = LIT[key]['src'].split(';')[-1].strip() if 'illustrative' in LIT[key]['src'] \
            else LIT[key]['src'].split(' PRB')[0].split(' JPSJ')[0]
        ax.annotate(note, (0.98, 0.62), xycoords='axes fraction', ha='right',
                    fontsize=6.5, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel('binding energy relative to 2p₃/₂ main line (eV)')
    fig.tight_layout()
    _save(fig, 'aim_5_xps_gallery')
    _metrics_update('xps_gallery', out)


# ----------------------------------------------------------------------------
# 6. L2,3 XAS gallery
# ----------------------------------------------------------------------------
XAS_GALLERY = [('SrTiO3_H', 'SrTiO₃  Ti⁴⁺'), ('MnO_H', 'MnO  Mn²⁺'),
               ('Fe2O3_G', 'α-Fe₂O₃  Fe³⁺'), ('CoO_G', 'CoO  Co²⁺'),
               ('NiO_H', 'NiO  Ni²⁺'), ('La2CuO4', 'La₂CuO₄  Cu²⁺ (O_h approx.)')]


def example_6_xas_gallery():
    """L2,3 XAS from the same parameter sets: where covalency shows."""
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0))
    out = {}
    for ax, (key, title) in zip(axes.ravel(), XAS_GALLERY):
        t = time.time()
        m = model(key, reference='peak')
        gam = _gamma_L23(m, 0.25, 0.5)
        grid = np.linspace(-6, 26, 1500)
        ion = xr.solve_ion(m, verbose=False)
        x = xr.xas(ion, grid, gamma_c=gam, gauss_fwhm=0.25)
        x0 = xr.xas(xr.solve_ion(single_ion(key, reference='peak'), verbose=False), grid,
                    gamma_c=gam, gauss_fwhm=0.25)
        ax.plot(grid, x0.intensity / x0.intensity.max(), color=MUTED, lw=1.0,
                label='single ion')
        ax.plot(grid, x.intensity / x.intensity.max(), color=BLUE,
                label=f"impurity, $\\langle n_d\\rangle$ = {ion.info['n_d']:.2f}")
        ax.set_title(title)
        ax.set_yticks([])
        ax.legend(loc='upper right', fontsize=7)
        lab = xr.ground_state_labels(ion)
        out[key] = dict(n_d=ion.info['n_d'], S_total=lab['S_total'],
                        config=lab['config'], dim_i=ion.info['dim_i'],
                        dim_n=ion.info['dim_n'], solver=ion.info['initial_solver'],
                        method=ion.info['method'], seconds=time.time() - t)
    for ax in axes[1]:
        ax.set_xlabel('photon energy relative to the strongest peak (eV)')
    fig.tight_layout()
    _save(fig, 'aim_6_xas_gallery')
    _metrics_update('xas_gallery', out)


# ----------------------------------------------------------------------------
# 7. ground-state maps
# ----------------------------------------------------------------------------
def example_7_ground_state_map():
    """<n_d> over (Delta, V): the covalency a dataset prior has to span."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', SEQ)
    deltas = np.linspace(-4, 10, 29)
    vs = np.linspace(0.5, 3.5, 13)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    out = {}
    for ax, (atom, val, n0, pts) in zip(axes, (
            ('Ni', 2, 8, [('NiO (Haverkort)', 4.7, 2.06), ('NiO (Ghiasi)', 4.4, 2.1)]),
            ('Cu', 3, 8, [('NaCuO₂ Δ', -2.5, None)]))):
        nd = np.zeros((len(vs), len(deltas)))
        for i, v in enumerate(vs):
            for j, d in enumerate(deltas):
                m = xr.IonModel(atom=atom, valence=val, nbath=1, delta=d, U_dd=7.3,
                                U_dc=8.5, v_eg=v, v_t2g=0.58 * v, ten_dq=0.56,
                                ten_dq_bath=1.44, temperature=300)
                ion = xr.solve_ion(m, verbose=False, intermediate=False)
                nd[i, j] = ion.info['n_d']
        pc = ax.pcolormesh(deltas, vs, nd - n0, cmap=cmap, shading='auto', vmin=0,
                           vmax=2)
        cs = ax.contour(deltas, vs, nd - n0, levels=[0.1, 0.5, 1.0, 1.5],
                        colors=INK2, linewidths=0.6)
        ax.clabel(cs, fontsize=6.5, fmt='%.1f')
        for name, d, v in pts:
            if v is None:
                ax.axvline(d, color=INK, lw=0.8, ls=(0, (2, 2)))
                ax.annotate(name, (d + 0.15, 3.3), fontsize=7.5)
            else:
                ax.plot(d, v, 'o', ms=6, mfc='white', mec=INK, mew=1.0)
                dy = 0.12 if 'Haverkort' in name else -0.2
                ax.annotate(name, (d + 0.25, v + dy), fontsize=7.5)
        ax.set_xlabel('Δ (eV)')
        ax.set_ylabel('V_eg (eV),  V_t2g = 0.58 V_eg')
        ax.set_title(f'{atom}{val}+ (d{n0}):  $\\langle n_d\\rangle$ − {n0}')
        out[f'{atom}{val}'] = dict(delta=deltas.tolist(), v=vs.tolist(), n_d=nd.tolist())
    fig.colorbar(pc, ax=axes, shrink=0.85, label='$\\langle n_d\\rangle - n$ (ligand holes)')
    _save(fig, 'aim_7_ground_state_map')
    # NaCuO2 check: d9L dominates for Delta < 0 (Mizokawa 1991)
    lab = xr.ground_state_labels(xr.solve_ion(xr.IonModel(
        atom='Cu', valence=3, nbath=1, delta=-2.5, U_dd=8.0, U_dc=9.0, v_eg=2.5,
        v_t2g=1.45, ten_dq=1.0, temperature=300), verbose=False, intermediate=False))
    out['NaCuO2'] = dict(config=lab['config'], n_d=lab['n_d'], S_total=lab['S_total'])
    _metrics_update('ground_state_map', out)


# ----------------------------------------------------------------------------
# 8. numerics
# ----------------------------------------------------------------------------
def example_8_numerics():
    """Exact limits, sum rules and the sparse solvers, on one page."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    out = {}
    # (a) V = 0 limit
    a = axes[0, 0]
    grid = np.linspace(-6, 24, 1200)
    base = dict(atom='Fe', valence=3, ten_dq=1.5, temperature=20)
    s0 = xr.solve_ion(xr.IonModel(**base), verbose=False)
    s1 = xr.solve_ion(xr.IonModel(**base, nbath=1, delta=5.0, U_dd=6.5, U_dc=8.0,
                                  v_eg=0.0, v_t2g=0.0, max_holes=1), verbose=False)
    y0 = s0.xas(grid, gamma_c=0.3).intensity
    y1 = s1.xas(grid, gamma_c=0.3).intensity
    a.plot(grid, y0 / y0.max(), color=BLUE, label='single ion')
    a.plot(grid, y1 / y0.max(), color=ORANGE, ls=(0, (3, 2)), label='impurity, V = 0')
    out['v0_maxdiff'] = float(np.abs(y0 - y1).max() / y0.max())
    a.set_title(f"(a) Fe³⁺ L₂,₃: V = 0 limit, max diff {out['v0_maxdiff']:.0e}")
    a.legend(fontsize=7.5)
    a.set_yticks([])
    a.set_xlabel('photon energy (eV)')
    # (b) Krylov RIXS vs exact
    a = axes[0, 1]
    m = model('NiO_H', temperature=10)
    d = xr.solve_ion(m, verbose=False)
    s = xr.solve_ion(xr.replace_model(m, max_dense_i=50), verbose=False)
    el = np.linspace(-0.5, 10, 800)
    kw = dict(eloss=el, gamma_f=0.08, pol_in='LH', pol_out='unpolarized')
    ra = xr.rixs(d, [0.0], **kw).intensity[0]
    rb = xr.rixs(s, [0.0], **kw).intensity[0]
    a.plot(el, ra / ra.max(), color=BLUE, label='dense: all 190 final states')
    a.plot(el, rb / ra.max(), color=ORANGE, ls=(0, (3, 2)),
           label='sparse ground state + Krylov final states')
    out['krylov_rixs_maxdiff'] = float(np.abs(ra - rb).max() / ra.max())
    a.set_title(f"(b) NiO L₃ RIXS: Krylov vs exact, max diff "
                f"{out['krylov_rixs_maxdiff']:.0e}")
    a.set_ylim(0, 0.25)
    a.set_yticks([])
    a.set_xlabel('energy loss (eV)  (elastic line off scale)')
    a.legend(fontsize=7.5)
    # (c) sum rules
    a = axes[1, 0]
    cases = [('NiO', model('NiO_H')), ('CoO', model('CoO_G')),
             ('Fe₂O₃', model('Fe2O3_G', max_holes=1)), ('La₂CuO₄', model('La2CuO4')),
             ('SrTiO₃', model('SrTiO3_K', max_holes=1)),
             ('Ni²⁺ 2 shells', xr.IonModel(atom='Ni', valence=2, delta=4.0, U_dd=7.0,
                                            U_dc=8.0, max_excitations=2,
                                            bath=[dict(energy=-1.0),
                                                  dict(energy=2.0, filled=False,
                                                       v_scale=0.5)]))]
    names, err_x, err_p = [], [], []
    for nm, mm in cases:
        ion = xr.solve_ion(mm, verbose=False)
        err_x.append(abs(ion.info['xas_sum_iso'] - ion.info['n_holes'] / 3)
                     / (ion.info['n_holes'] / 3))
        p = xr.xps(mm)
        err_p.append(abs(p.info['sum_weights'] - 6) / 6)
        names.append(nm)
    yy = np.arange(len(names))
    a.barh(yy + 0.18, np.maximum(err_x, 1e-17), height=0.34, color=BLUE,
           label='XAS: weight vs $\\langle n_h\\rangle$/3')
    a.barh(yy - 0.18, np.maximum(err_p, 1e-17), height=0.34, color=ORANGE,
           label='XPS: weight vs 6 core electrons')
    a.set_xscale('log')
    a.set_xlim(1e-17, 1e-6)
    a.set_yticks(yy, names)
    a.set_xlabel('relative error of the sum rule (exact zeros drawn at 1e-17)')
    a.set_title('(c) sum rules in the truncated impurity model')
    a.legend(fontsize=7.5, loc='lower right')
    out['sum_rule_xas'] = dict(zip(names, err_x))
    out['sum_rule_xps'] = dict(zip(names, err_p))
    # (d) a metallic bath: filled + empty shells around E_F
    a = axes[1, 1]
    gridm = np.linspace(-5, 20, 1200)
    for c, (lbl, bath) in zip(SERIES, (
            ('ligand shell only', [dict(energy=0.0)]),
            ('band: shells at −1.5, −0.5 (full), +0.5, +1.5 eV (empty)',
             [dict(energy=-1.5, v_scale=0.5), dict(energy=-0.5, v_scale=0.5),
              dict(energy=0.5, filled=False, v_scale=0.5),
              dict(energy=1.5, filled=False, v_scale=0.5)]))):
        mm = xr.IonModel(atom='Ni', valence=2, delta=3.0, U_dd=6.0, U_dc=7.0, v_eg=1.5,
                         v_t2g=0.9, ten_dq=0.5, bath=bath, max_holes=1, max_electrons=1,
                         temperature=20)
        ion = xr.solve_ion(mm, verbose=False)
        y = ion.xas(gridm, gamma_c=0.3).intensity
        a.plot(gridm, y / y.max(), color=c, label=f"{lbl}\n$\\langle n_d\\rangle$ = {ion.info['n_d']:.2f}, "
                                               f"{ion.info['dim_n']} states")
    a.set_title('(d) multi-shell bath (filled and empty shells)')
    a.set_yticks([])
    a.set_xlabel('photon energy (eV)')
    a.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, 'aim_8_numerics')
    _metrics_update('numerics', out)


# ----------------------------------------------------------------------------
# 9. cost per sample (reads output/aim/benchmark.json from tools/benchmark_aim.py)
# ----------------------------------------------------------------------------
def example_9_benchmark():
    """Seconds per dataset sample, per 3d ion and truncation."""
    path = OUT / 'benchmark.json'
    if not path.exists():
        print('  run tools/benchmark_aim.py first')
        return
    rows = json.loads(path.read_text())
    ions = list(dict.fromkeys(r['ion'] for r in rows))
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    y = np.arange(len(ions))[::-1]
    for c, mh, dy in ((BLUE, 1, 0.19), (ORANGE, 2, -0.19)):
        sel = {r['ion']: r for r in rows if r['max_holes'] == mh}
        t = [sel[i]['total'] if i in sel else np.nan for i in ions]
        ax.barh(y + dy, t, height=0.36, color=c,
                label=f'max_holes = {mh}' + (' (default)' if mh == 1 else ''))
        for yy, i in zip(y, ions):
            if i in sel:
                r = sel[i]
                ax.annotate(f"{r['dim_i']} / {r['dim_n']}", (r['total'], yy + dy),
                            xytext=(3, 0), textcoords='offset points', va='center',
                            fontsize=6.5, color=INK2)
    ax.set_xscale('log')
    ax.set_yticks(y, [f"{i}  d{next(r['nd'] for r in rows if r['ion'] == i)}" for i in ions])
    ax.set_xlabel('seconds per sample on one core (XAS ×3 pol., 2p XPS, 11-energy L₃ RIXS)')
    ax.set_title('cost of one impurity-model sample (labels: initial / core-hole states)')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    _save(fig, 'aim_9_benchmark')



# ----------------------------------------------------------------------------
# 10. LMCT + MLCT: ferro- and ferricyanide (filled sigma shell + empty pi* shell)
# ----------------------------------------------------------------------------
#: Hocking et al., JACS 128, 10442 (2006).  TT-multiplets three-configuration
#: decks (SI p. S14-S15): configuration 1 = d^(N-1)L- (MLCT), 2 = d^N,
#: 3 = d^(N+1)L, with EG1 = 0, so EG_k = E_av(conf k) - E_av(conf 1).  Hence
#:   MLCT (pi*, empty) : delta = -EG2,       delta_n = -EF2
#:   LMCT (sigma)      : delta = EG3 - EG2,  delta_n = EF3 - EF2
#: (negative MLCT delta: the d^(N-1)L- average lies below d^N; covalency then
#: comes from the large pi hopping).  Fe(II): Table 3 fit "b".  Fe(III): SI
#: Table S3 (EG3/EF3 = -1.0/-1.5; main-text Table 3 prints +1.0/+1.5, which
#: gives a spectrum unlike experiment), its hoppings and 10Dq = 3.9 (Ds = 0,
#: Dt = -0.012 dropped).  MLCT T_eg "0.0/1.0" = ground/final (sigma
#: back-donation once 2p -> e_g fills an e_g orbital).
CYANIDE = {
    'K4Fe(CN)6': dict(valence=2, ten_dq=3.9, sigma=dict(delta=-4.06, delta_n=-1.56, v_eg=1.9, v_t2g=0.0),
                      pi=dict(delta=-2.06, delta_n=-1.56, v_eg=0.0, v_eg_n=1.0, v_t2g=1.6)),
    'K3Fe(CN)6': dict(valence=3, ten_dq=3.9, sigma=dict(delta=-2.0, delta_n=-2.0, v_eg=2.1, v_t2g=0.5),
                      pi=dict(delta=-1.0, delta_n=-0.5, v_eg=0.0, v_eg_n=0.9, v_t2g=2.2)),
}
#: measured L3 features relative to the e_g main peak (eV)
CYANIDE_EXP = {
    'K4Fe(CN)6': dict(pi=(1.5, 1.7), L2=721.6 - 709.2, L2pi=723.4 - 709.2,
                      src='Hocking 2006 Table 1 (L3 709.2, L2 721.6) and Fig. 2 (pi* ~ +1.5, '
                          'figure-read); Engel et al. JPCB 118, 1555 (2014), aqueous: +1.7'),
    'K3Fe(CN)6': dict(t2g=-4.1, pi=2.3, L2=722.5 - 709.9,
                      src='Hocking 2006 Table 1 (L3 709.9, L2 722.5) and Fig. 2 '
                          '(t2g pre-peak ~705.8, pi* ~712.2; figure-read, +-0.3)'),
}


def cyanide_model(key, mlct=True, lmct=True, scale=0.8, **over):
    p = CYANIDE[key]
    bath = []
    if lmct:
        bath.append(dict(p['sigma'], label='sigma'))
    if mlct:
        bath.append(dict(p['pi'], filled=False, label='pi*'))
    kw = dict(atom='Fe', valence=p['valence'], edge='L23', ten_dq=p['ten_dq'],
              scale_dd=scale, scale_dc=scale, temperature=10, reference='peak')
    if bath:
        # U and Q drop out: every configuration energy is set per shell and the
        # basis is TT's three configurations (max_excitations=1)
        kw.update(bath=bath, delta=0.0, U_dd=0.0, U_dc=0.0, max_holes=1,
                  max_electrons=1, max_excitations=1)
    kw.update(over)
    return xr.IonModel(**kw)


def example_10_cyanides():
    """Fe L2,3 XAS of K4/K3[Fe(CN)6]: sigma donation + pi back-bonding (two shells)."""
    grid = np.linspace(-8, 20, 2801)
    gam = [[5.0, 0.1], [7.0, 0.2]]          # Hocking: Lorentzian FWHM 0.2 (L3) / 0.4 (L2)
    fig = plt.figure(figsize=(11.5, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9])
    out = {}
    for j, key in enumerate(CYANIDE):
        ax = fig.add_subplot(gs[j])
        e = CYANIDE_EXP[key]
        if 't2g' in e:
            _exp_tick(ax, e['t2g'], 't$_{2g}$')
        _exp_tick(ax, 0.0)
        if isinstance(e['pi'], tuple):
            _exp_band(ax, *e['pi'], label=r'$\pi^*$')
        else:
            _exp_tick(ax, e['pi'], r'$\pi^*$')
        _exp_tick(ax, e['L2'], 'L$_2$')
        if 'L2pi' in e:
            _exp_tick(ax, e['L2pi'], r'$\pi^*$')
        rows = (('single ion (crystal field only)', dict(mlct=False, lmct=False), MUTED, 0.9),
                (r'$\sigma$ donor shell only', dict(mlct=False), ORANGE, 1.0),
                (r'$\sigma$ donor + empty $\pi^*$ shell', {}, BLUE, 1.4))
        res = {}
        for lab, kw, c, lw in rows:
            ion = xr.solve_ion(cyanide_model(key, **kw), verbose=False)
            x = xr.xas(ion, grid, gamma_c=gam, gauss_fwhm=0.2)
            y = x.intensity / x.intensity.max()
            ax.plot(grid, y, color=c, lw=lw, label=lab)
            pe, ph = _peaks(grid, y, -7, 5, min_rel=0.08)
            res[lab] = dict(peaks=[[float(a), float(b)] for a, b in zip(pe, ph)],
                            n_d=ion.info['n_d'], dim_i=ion.info['dim_i'])
            if kw == {}:
                cfg = xr.ground_state_labels(ion)['config']
                n = CYANIDE[key]['valence']
                nd0 = 8 - n
                txt = (f"d$^{{{nd0 - 1}}}\\bar L$ {100 * cfg.get(nd0 - 1, 0):.0f}%, "
                       f"d$^{{{nd0}}}$ {100 * cfg.get(nd0, 0):.0f}%, "
                       f"d$^{{{nd0 + 1}}}\\underline{{L}}$ {100 * cfg.get(nd0 + 1, 0):.0f}%")
                ax.text(0.66, 0.90, 'ground state:\n' + txt, transform=ax.transAxes,
                        ha='center', va='top', fontsize=7, color=INK2)
                res['config'] = {int(k): float(v) for k, v in cfg.items()}
        out[key] = res
        ax.set_title(key.replace('(CN)6', '(CN)$_6$').replace('K4', 'K$_4$').replace('K3', 'K$_3$')
                     + (' (low-spin d$^6$)' if j == 0 else ' (low-spin d$^5$)'))
        ax.set_xlim(-7, 17)
        ax.set_yticks([])
        ax.set_xlabel('photon energy relative to the e$_g$ peak (eV)')
        if j == 0:
            ax.legend(loc='center right', fontsize=7, frameon=False, bbox_to_anchor=(1.0, 0.55))
    # the sign convention of the TT configuration energies decides the answer
    ax = fig.add_subplot(gs[2])
    g3 = np.linspace(-4, 6, 1001)
    _exp_tick(ax, 0.0)
    _exp_band(ax, *CYANIDE_EXP['K4Fe(CN)6']['pi'], label=r'$\pi^*$')
    p = CYANIDE['K4Fe(CN)6']
    # the other reading, EG_k = E(conf 1) - E(conf k): MLCT +2.06/+1.56, LMCT +4.06/+1.56
    other = [dict(p['sigma'], delta=4.06, delta_n=1.56, label='sigma'),
             dict(p['pi'], delta=2.06, delta_n=1.56, filled=False, label='pi*')]
    scan = {}
    for lab, bath, c, lw in (
            (r'EG$_k$ = E(conf$_k$) $-$ E(conf$_1$) (TT decks)', None, BLUE, 1.4),
            (r'opposite sign', other, ORANGE, 1.0)):
        m = cyanide_model('K4Fe(CN)6') if bath is None else cyanide_model('K4Fe(CN)6', bath=bath)
        x = xr.xas(xr.solve_ion(m, verbose=False), g3, gamma_c=0.1, gauss_fwhm=0.2)
        y = x.intensity / x.intensity.max()
        ax.plot(g3, y, color=c, lw=lw, label=lab)
        pe, ph = _peaks(g3, y, 0.4, 5.5, min_rel=0.05)
        scan[lab] = [[float(a), float(b)] for a, b in zip(pe, ph)]
    ax.set_xlim(-3, 5)
    ax.set_yticks([])
    ax.set_xlabel('photon energy relative to the e$_g$ peak (eV)')
    ax.set_title(r'K$_4$Fe(CN)$_6$ L$_3$: reading the published table')
    ax.legend(loc='center left', fontsize=7, frameon=False, bbox_to_anchor=(0.0, 0.62))
    out['K4_reading'] = scan
    fig.tight_layout()
    _save(fig, 'aim_10_cyanides')
    _metrics_update('cyanides', out)



# ----------------------------------------------------------------------------
# 11. Ni metal: a band bath, ferromagnetic, XAS / XMCD / 2p XPS
# ----------------------------------------------------------------------------
#: van der Laan et al., PRB 46, 9336 (1992) (same model: van der Laan & Thole,
#: JPCM 4, 4181 (1992)): basis d8, d9v, d10v2 at average energies 0, D-U, 2D-U
#: with D = -0.75, U = 1.5, Q = 2.5 (XAS) / 4.5 eV (XPS), V(eg) = 1.6,
#: V(t2g) = 0.8, molecular field g muB H = -0.5 eV on S (d and band), 80 % HF.
#: In this package's convention delta = E(d9v) - E(d8) = D - U = -2.25 eV;
#: g muB H S = 0.5 S is ext_B = 0.25 eV (ext_B couples to 2S).
NI_METAL = dict(atom='Ni', valence=2, edge='L23', delta=-2.25, U_dd=1.5, cf='none',
                temperature=10, max_holes=2, reference='peak')
NI_B = 0.25
NI_V = dict(v_eg=1.6, v_t2g=0.8)
#: measured (eV, relative to the main line)
NI_EXP = dict(xas_sat=6.3, branching=0.72, mcd_ratio=-1.61, mcd_sat=3.7, L2=17.3,
              xps_sat=(5.0, 6.0), xps_sat2=14.0,
              src='JPCM 4, 4181 (XAS satellite A 6.3 eV, branching 0.72, MCD L3/L2 -1.61, '
                  'MCD satellite B 3.7 eV); PRB 46, 9336 (L3-L2 17.3 eV); PRB 61, 12277 '
                  '(2p XPS satellites ~5 and ~14 eV); XPS satellite "6 eV" (folklore)')


def ni_metal_model(width=0.0, n_shells=1, anchor='centroid', Q=2.5, **kw):
    """Single bulk shell (width 0) or a filled band of n_shells, same total V."""
    if width == 0:
        bath = [dict(NI_V, ext_B=(0, 0, NI_B), label='band')]
    else:
        lo, hi = (-width / 2, width / 2) if anchor == 'centroid' else (-width, 0.0)
        bath = xr.band_shells(lo, hi, n_shells, **NI_V)
        for sh in bath:
            sh['ext_B'] = (0, 0, NI_B)
    return xr.IonModel(**NI_METAL, U_dc=Q, ext_B=(0, 0, NI_B), bath=bath, **kw)


def _ni_observables(m, g):
    ion = xr.solve_ion(m, verbose=False)
    iso = xr.xas(ion, g, gamma_c=0.3, gauss_fwhm=0.3)
    L = xr.xas(ion, g, pol='left', gamma_c=0.3, gauss_fwhm=0.3).intensity
    R = xr.xas(ion, g, pol='right', gamma_c=0.3, gauss_fwhm=0.3).intensity
    split = 1.5 * xr.build_hamiltonians(m)['info']['zeta_c']
    l3 = g < split - 3
    y = iso.intensity / iso.intensity.max()
    # satellite: weight centroid of the sticks 3-9 eV above the L3 peak
    pol = iso.poles
    win = (pol[:, 0] > 3.0) & (pol[:, 0] < 9.0)
    sat = float((pol[win, 0] * pol[win, 1]).sum() / pol[win, 1].sum()) if win.any() else np.nan
    sat_w = float(pol[win, 1].sum() / pol[pol[:, 0] < split - 3, 1].sum())
    pe, ph = _peaks(g, y, 3.0, 9.0, min_rel=0.002)
    mcd = L - R
    return dict(ion=ion, iso=y, mcd=mcd / np.abs(mcd).max(), sat=sat, sat_weight=sat_w,
                sat_peaks=[[float(a), float(b)] for a, b in zip(pe, ph)],
                branching=float(iso.intensity[l3].sum() / iso.intensity.sum()),
                mcd_ratio=float(mcd[l3].sum() / mcd[~l3].sum()),
                config={int(k): float(v) for k, v in xr.ground_state_labels(ion)['config'].items()})


def example_11_ni_metal():
    """Ni metal: Anderson model with a (discretised) band, XAS, XMCD and 2p XPS."""
    g = np.linspace(-6, 28, 3401)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6))
    out = {}
    # (a) XAS + XMCD
    ax = axes[0, 0]
    _exp_tick(ax, NI_EXP['xas_sat'], 'sat. A')
    _exp_tick(ax, NI_EXP['L2'], 'L$_2$', y=0.76)
    _exp_tick(ax, NI_EXP['mcd_sat'], 'MCD B', y=0.14)
    one = _ni_observables(ni_metal_model(), g)
    bnd = _ni_observables(ni_metal_model(2.0, 4), g)
    ax.plot(g, one['iso'], color=BLUE, label='isotropic XAS, one bulk shell')
    ax.plot(g, bnd['iso'], color=BLUE, lw=0.9, ls=(0, (3, 1.5)),
            label='isotropic XAS, 2 eV band (4 shells)')
    zoom = (g > 2.5) & (g < 12)
    ax.plot(g[zoom], 10 * one['iso'][zoom], color=BLUE, lw=0.8, alpha=0.6)
    ax.annotate('×10', (11.5, 10 * one['iso'][zoom][-1]), xytext=(2, 4),
                textcoords='offset points', fontsize=7, color=INK2)
    ax.plot(g, 0.5 * one['mcd'] - 0.6, color=ORANGE, label='XMCD (left $-$ right), one shell')
    ax.plot(g, 0.5 * bnd['mcd'] - 0.6, color=ORANGE, lw=0.9, ls=(0, (3, 1.5)),
            label='XMCD, 2 eV band')
    ax.axhline(-0.6, color=MUTED, lw=0.5)
    ax.set_xlim(-4, 26)
    ax.set_yticks([])
    ax.set_xlabel('photon energy relative to the L$_3$ peak (eV)')
    ax.set_title('Ni metal L$_{2,3}$ XAS and XMCD')
    ax.legend(loc='upper right', fontsize=6.5, frameon=False)
    ax.text(0.40, 0.17, (f"branching {one['branching']:.3f} (meas. {NI_EXP['branching']})\n"
                         f"MCD L$_3$/L$_2$ {one['mcd_ratio']:.2f} (meas. {NI_EXP['mcd_ratio']})\n"
                         f"d$^8$/d$^9$/d$^{{10}}$ "
                         f"{100 * one['config'].get(8, 0):.0f}/{100 * one['config'].get(9, 0):.0f}/"
                         f"{100 * one['config'].get(10, 0):.0f} % (paper: 16/49/35)"),
            transform=ax.transAxes, ha='left', va='top', fontsize=7, color=INK2)
    out['one_shell'] = {k: v for k, v in one.items() if k not in ('ion', 'iso', 'mcd')}
    out['band_2eV'] = {k: v for k, v in bnd.items() if k not in ('ion', 'iso', 'mcd')}
    # (b) 2p XPS
    ax = axes[0, 1]
    _exp_band(ax, *NI_EXP['xps_sat'], label='sat.')
    _exp_tick(ax, NI_EXP['xps_sat2'], 'pd$^8$', y=0.6)
    _exp_tick(ax, NI_EXP['L2'], '2p$_{1/2}$')
    xg = np.linspace(-4, 28, 1601)
    xps_out = {}
    for lab, m, ls, lw in (('one bulk shell', ni_metal_model(Q=4.5), '-', 1.4),
                           ('2 eV band (4 shells)', ni_metal_model(2.0, 4, Q=4.5), (0, (3, 1.5)), 0.9)):
        r = xr.xps(m, xg, gamma_c=[[-5.0, 0.25], [1.0, 0.5]], gauss_fwhm=0.4, verbose=False)
        y = r.intensity / r.intensity.max()
        ax.plot(xg, y, color=BLUE, ls=ls, lw=lw, label=lab)
        pe, ph = _peaks(xg, y, 1.0, 15.0, min_rel=0.01)
        xps_out[lab] = [[float(a), float(b)] for a, b in zip(pe, ph)]
    ax.set_xlim(-3, 26)
    ax.set_yticks([])
    ax.set_xlabel('binding energy relative to the 2p$_{3/2}$ main line (eV)')
    ax.set_title('Ni metal 2p XPS (Q = 4.5 eV)')
    ax.legend(loc='upper right', fontsize=7, frameon=False)
    out['xps_peaks'] = xps_out
    # (c, d) band width: what the single bulk level stands for
    widths = [0.0, 1.0, 2.0, 3.0, 4.0]
    series = {}
    for anchor, c in (('centroid', BLUE), ('top', ORANGE)):
        res = [_ni_observables(ni_metal_model(w, 4, anchor=anchor), g) if w else one
               for w in widths]
        series[anchor] = dict(sat=[r['sat'] for r in res], mcd_ratio=[r['mcd_ratio'] for r in res],
                              config=[r['config'] for r in res])
        lab = 'band centroid fixed' if anchor == 'centroid' else 'band top fixed'
        axes[1, 0].plot(widths, series[anchor]['sat'], '-o', color=c, ms=4, mec='white',
                        mew=1, label=lab)
        axes[1, 1].plot(widths, series[anchor]['mcd_ratio'], '-o', color=c, ms=4, mec='white',
                        mew=1, label=lab)
    axes[1, 0].axhline(NI_EXP['xas_sat'], color=EXPC, lw=0.7, ls=(0, (2, 2)))
    axes[1, 0].annotate('measured', (4.0, NI_EXP['xas_sat']), xytext=(0, 3),
                        textcoords='offset points', ha='right', fontsize=7, color=INK2)
    axes[1, 1].axhline(NI_EXP['mcd_ratio'], color=EXPC, lw=0.7, ls=(0, (2, 2)))
    axes[1, 1].annotate('measured', (4.0, NI_EXP['mcd_ratio']), xytext=(0, 3),
                        textcoords='offset points', ha='right', fontsize=7, color=INK2)
    axes[1, 0].set_ylabel('L$_3$ satellite centroid, 3-9 eV (eV)')
    axes[1, 1].set_ylabel('XMCD L$_3$ / L$_2$ area')
    for ax in axes[1]:
        ax.set_xlabel('band width W (eV), 4 shells, same total hybridisation')
        ax.legend(loc='best', fontsize=7, frameon=False)
    axes[1, 0].set_title('a single bulk level is a narrow band')
    axes[1, 1].set_title('XMCD ratio vs band width')
    out['band_width'] = dict(widths=widths, **series)
    fig.tight_layout()
    _save(fig, 'aim_11_ni_metal')
    _metrics_update('ni_metal', out)


# ============================================================================
# 12-15: models on top of digitised experimental spectra (data/digitized/)
# ============================================================================
DIG = ROOT / 'data' / 'digitized'
EXPD = '#0b0b0b'                 # experimental points


def load_digitized(name):
    """A digitised curve from ``data/digitized`` (rows sorted by the first column)."""
    d = np.loadtxt(DIG / name, delimiter=',', comments='#')
    return d[np.argsort(d[:, 0])]


def _arctan_step(e, e3, e2, h, w=0.6):
    """2:1 L3/L2 edge step of total height h."""
    return h * (2 / 3 * (0.5 + np.arctan((e - e3) / w) / np.pi)
                + 1 / 3 * (0.5 + np.arctan((e - e2) / w) / np.pi))


def _shirley(e, y, lo, hi, it=50):
    """Shirley background on an increasing binding-energy axis."""
    m = (e >= lo) & (e <= hi)
    ee, yy = e[m], y[m]
    a, b = yy[0], yy[-1]
    bg = np.full_like(yy, a)
    for _ in range(it):
        s_ = yy - bg
        cum = np.concatenate([[0], np.cumsum(0.5 * (s_[1:] + s_[:-1]) * np.diff(ee))])
        bg = a + (b - a) * cum / cum[-1]
    return np.interp(e, ee, bg, left=a, right=b)


def example_12_cyanide_overlay():
    """Fe cyanides: digitised Hocking (2006) XAS on top of the two-shell model."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    g = np.linspace(-12, 30, 4201)
    out = {}
    for ax, key, f, lab in ((axes[0], 'K4Fe(CN)6', 'hocking2006_K4FeCN6_FeL23_XAS.csv',
                             r'K$_4$[Fe(CN)$_6$]'),
                            (axes[1], 'K3Fe(CN)6', 'hocking2006_K3FeCN6_FeL23_XAS.csv',
                             r'K$_3$[Fe(CN)$_6$]')):
        d = load_digitized(f)
        ex, ey = d[:, 0], d[:, 1]
        e_eg = {'K4Fe(CN)6': 709.2, 'K3Fe(CN)6': 709.9}[key]     # Hocking Table 1 (L3 e_g)
        pre = (ex > 700) & (ex < 704)
        base = float(np.median(ey[pre])) if pre.any() else 0.1
        ax.plot(ex, ey, '.', color=EXPD, ms=2.0, label='experiment (Hocking 2006, digitised)')
        rows = ((r'$\sigma$ donor shell only', cyanide_model(key, mlct=False), ORANGE, 1.0),
                (r'$\sigma$ donor + empty $\pi^*$ shell', cyanide_model(key), BLUE, 1.5))
        for lbl, m, c, lw in rows:
            x = xr.xas(xr.solve_ion(m, verbose=False), g, gamma_c=[[5.0, 0.2], [7.0, 0.35]],
                       gauss_fwhm=0.4)
            y = x.intensity
            h = np.interp(e_eg, ex, ey) - base       # scale on the e_g peak only
            ax.plot(g + e_eg, base + y / np.interp(0.0, g, y) * h, color=c, lw=lw, label=lbl)
        ax.set_xlim(700, 735)
        ax.set_yticks([])
        ax.set_xlabel('photon energy (eV)')
        ax.set_title(lab + r': model e$_g$ peak on the measured one (Hocking Table 1)')
        ax.legend(loc='upper right', fontsize=7)
        out[key] = dict(e_eg=e_eg)
    axes[0].set_ylabel('absorption (normalised)')
    fig.text(0.01, -0.04, 'Experiment includes the L-edge continuum step (not modelled). Model: Hocking '
             'et al. parameters (Fe(II) Table 3; Fe(III) SI Table S3), 80 % Hartree-Fock Slater '
             'integrals; Lorentzian HWHM 0.2/0.35 eV (L3/L2), Gaussian 0.4 eV.', fontsize=7,
             color=INK2)
    fig.tight_layout()
    _save(fig, 'aim_12_cyanide_overlay')


def example_13_ni_overlay():
    """Ni metal: digitised XAS, XMCD (Chen 1990) and 2p XPS (van der Laan 2000) on the model."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    g = np.linspace(-8, 30, 3801)
    GX, SX = 0.45, 0.9            # matched to the measured L3 width

    def spec(m):
        ion = xr.solve_ion(m, verbose=False)
        iso = xr.xas(ion, g, gamma_c=GX, gauss_fwhm=SX).intensity
        L = xr.xas(ion, g, pol='left', gamma_c=GX, gauss_fwhm=SX).intensity
        R = xr.xas(ion, g, pol='right', gamma_c=GX, gauss_fwhm=SX).intensity
        return iso / iso.max(), L - R

    rows = (('one bulk level', ni_metal_model(), '-', 1.5),
            ('2 eV band, 4 shells', ni_metal_model(2.0, 4), (0, (3, 1.5)), 1.0))
    sp = [spec(m) for _, m, *_ in rows]
    d = load_digitized('vanderlaan1992_Ni_L23_XAS.csv')
    ex, ey = d[:, 0], d[:, 1]
    base, post = np.median(ey[ex < -4]), np.median(ey[ex > 24])
    es = ey - base - _arctan_step(ex, 0.8, 18.1, post - base)
    ax = axes[0]
    ax.plot(ex, es / es.max(), '.', color=EXPD, ms=2.2, label='experiment, edge step removed')
    for (lbl, _, ls, lw), (iso, _) in zip(rows, sp):
        ax.plot(g, iso, color=BLUE, ls=ls, lw=lw, label='model, ' + lbl)
    _exp_tick(ax, NI_EXP['xas_sat'], 'satellite')
    ax.set_title('(a) Ni L$_{2,3}$ XAS')
    d = load_digitized('vanderlaan1992_Ni_L23_XMCD.csv')
    ax = axes[1]
    ax.plot(d[:, 0], d[:, 1] / abs(d[:, 1].min()), '.', color=EXPD, ms=2.2, label='experiment')
    for (lbl, _, ls, lw), (_, mcd) in zip(rows, sp):
        ax.plot(g, mcd / abs(mcd.min()), color=ORANGE, ls=ls, lw=lw, label='model, ' + lbl)
    ax.axhline(0, color=MUTED, lw=0.5)
    _exp_tick(ax, NI_EXP['mcd_sat'], 'B')
    ax.set_title('(b) Ni XMCD (L$_3$ minimum = −1)')
    for a in axes[:2]:
        a.set_xlim(-6, 28)
        a.set_xlabel('photon energy relative to L$_3$ (eV)')
    d = load_digitized('vanderlaan2000_Ni_2p_XPS.csv')
    ex, ey = d[:, 0], d[:, 1]
    ex = ex - ex[np.argmax(ey)]
    ys = ey - _shirley(ex, ey, -8.5, 40.0)
    ax = axes[2]
    ax.plot(ex, ys / ys.max(), '.', color=EXPD, ms=2.2, label='experiment, Shirley removed')
    xg = np.linspace(-8, 40, 2401)
    for lbl, m, ls, lw in (('one bulk level', ni_metal_model(Q=4.5), '-', 1.5),
                           ('2 eV band', ni_metal_model(2.0, 4, Q=4.5), (0, (3, 1.5)), 1.0)):
        r = xr.xps(m, xg, gamma_c=[[-5.0, 0.3], [1.5, 1.0]], gauss_fwhm=0.6, verbose=False)
        ax.plot(xg, r.intensity / r.intensity.max(), color=BLUE, ls=ls, lw=lw, label='model, ' + lbl)
    ax.set_xlim(-6, 38)
    ax.set_xlabel('binding energy relative to 2p$_{3/2}$ (eV)')
    ax.set_title('(c) Ni 2p XPS (Q = 4.5 eV)')
    for a in axes:
        a.set_yticks([])
        a.legend(fontsize=6.5, loc='upper right')
    fig.text(0.01, -0.05, 'Experiment: Chen et al. PRB 42, 7262 (1990) via van der Laan & Thole '
             'JPCM 4, 4181 (1992) Fig. 1 insets (energy: two-point calibration L3 = 0, L2 = 17.3 eV); '
             'van der Laan et al. PRB 61, 12277 (2000) Fig. 2. Model: van der Laan (1992) parameters.',
             fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, 'aim_13_ni_overlay')


# ---- NiO: Magnuson (2002) XAS/RIXS and Ghiasi (2019) XPS -------------------
#: excitation energies of the Magnuson (2002) RIXS spectra (eV)
NIO_EXC = dict(A=852.0, B=853.3, C=855.1, D=856.5, E=859.3, F=870.5, G=871.7)
#: their geometry: 20 deg incidence, 90 deg scattering, pi incident, no analyser
NIO_RIXS_GEOM = dict(pol_in='LH', pol_out='unpolarized', thin=np.radians(20),
                     thout=np.radians(70))
NIO_BAND_W = 5.0                 # O 2p band width that matches spectrum D (see example 15)


def nio_model(key='NiO_H', W=0.0, n=4, **kw):
    """NiO with a published parameter set: ``W=None`` single ion, ``W=0`` one
    ligand level, ``W>0`` a semi-elliptic O 2p band of width W split into ``n``
    shells around the same level, with the same total hopping."""
    if W is None:
        return single_ion(key, ext_B=NIO_B, reference='peak', **kw)
    p = {k: v for k, v in LIT[key].items() if k not in ('src', 'v_eg', 'v_t2g', 'ten_dq_bath')}
    hyb = dict(v_eg=LIT[key]['v_eg'], v_t2g=LIT[key]['v_t2g'],
               ten_dq=LIT[key].get('ten_dq_bath', 0.0))
    bath = [hyb] if W == 0 else xr.band_shells(-W / 2, W / 2, n, **hyb)
    kw.setdefault('temperature', 300)
    return xr.IonModel(**p, bath=bath, ext_B=NIO_B, reference='peak', **kw)


NIO_ROWS = (('single ion (V = 0)', None, MUTED, 1.0, (0, (3, 1.5))),
            ('one ligand level', 0.0, ORANGE, 1.1, '-'),
            (f'O 2p band, W = {NIO_BAND_W:g} eV (4 shells)', NIO_BAND_W, BLUE, 1.5, '-'))


def _nio_exp_xas():
    d = load_digitized('magnuson2002_NiO_NiL23_XAS.csv')
    ex, ey = d[:, 0], d[:, 1]
    pre = np.median(ey[ex < 849])
    post = np.median(ey[(ex > 860) & (ex < 863)]) - pre
    eB = float(ex[np.argmax(ey)])
    w = (ex > 868) & (ex < 874)
    L2 = float(ex[w][np.argmax(ey[w])])
    ey = ey - pre - _arctan_step(ex, eB + 1.5, L2 + 1.0, post)
    return ex, ey / ey.max(), eB


def _nio_exp_rixs(k):
    d = load_digitized(f'magnuson2002_NiO_RIXS_{k}.csv')
    lo, iy = d[:, 1], d[:, 2]
    o = np.argsort(lo)
    lo, iy = lo[o], iy[o]
    s_ = (lo > -1) & (lo < 14)
    lo, iy = lo[s_], iy[s_]
    iy = iy - np.percentile(iy, 3)
    return lo, iy / iy[lo > 0.6].max()


def example_14_nio_overlay():
    """NiO XAS and RIXS (Magnuson 2002) vs single ion, one ligand level and an O 2p band."""
    ex, ey, eB = _nio_exp_xas()
    gam = [[14.25, 0.3], [16.25, 0.4]]        # 0.6 / 0.8 eV FWHM (L3 / L2), as in the paper
    ions = [xr.solve_ion(nio_model(W=r[1]), verbose=False) for r in NIO_ROWS]
    fig = plt.figure(figsize=(11.5, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.2], width_ratios=[1.4, 1],
                          hspace=0.3, wspace=0.16, bottom=0.1)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(ex, ey, '.', color=EXPD, ms=2.0, label='experiment (Magnuson 2002, digitised; edge step removed)')
    grid = np.linspace(-8, 24, 2400)
    for (lbl, W, c, lw, ls), ion in zip(NIO_ROWS, ions):
        sp = xr.xas(ion, grid, gamma_c=gam, gauss_fwhm=0.4)
        ax.plot(grid + eB, sp.intensity / sp.intensity.max(), color=c, lw=lw, ls=ls,
                label=rf"{lbl}, $\langle n_d\rangle$ = {ion.info['n_d']:.2f}")
    for k, e in NIO_EXC.items():
        ax.annotate(k, (e, 1.04), ha='center', fontsize=7.5, color=INK2)
        ax.axvline(e, color=MUTED, lw=0.5, ls=':', zorder=0)
    ax.set_xlim(845, 876)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlabel('photon energy (eV); model L$_3$ peak placed on the measured one')
    ax.set_ylabel('absorption (L$_3$ = 1)')
    ax.set_title('(a) Ni L$_{2,3}$ XAS; letters: RIXS excitation energies')
    ax.legend(loc='center', bbox_to_anchor=(0.63, 0.55), fontsize=7.5)
    eloss = np.linspace(-1, 14, 900)
    rk = dict(NIO_RIXS_GEOM, gamma_c=gam, gamma_f=0.1, gauss_fwhm=0.65)
    keys = list(NIO_EXC)
    spec = [xr.rixs(io, [NIO_EXC[k] - eB for k in keys], eloss, **rk).intensity for io in ions]
    out = {}
    for col, sub in ((0, 'ABCDE'), (1, 'FG')):
        a = fig.add_subplot(gs[1, col])
        for j, k in enumerate(sub[::-1]):
            off = 1.25 * j
            lo, iy = _nio_exp_rixs(k)
            a.plot(lo, iy + off, '.', color=EXPD, ms=1.5, label='experiment' if j == 0 else None)
            i = keys.index(k)
            for (lbl, W, c, lw, ls), sp in zip(NIO_ROWS, spec):
                y = sp[i] / sp[i][eloss > 0.6].max()
                a.plot(eloss, y + off, color=c, lw=lw * 0.85, ls=ls,
                       label=lbl.split(' (')[0] if j == 0 else None)
            a.text(13.8, off + 0.4, f'{k}  {NIO_EXC[k]:.1f} eV', ha='right', fontsize=7.5, color=INK2)
        for x in (1.1, 1.7, 2.9):
            a.axvline(x, color=MUTED, lw=0.5, ls=':', zorder=0)
        a.axvspan(4, 10, color='#ececec', zorder=-1, lw=0)
        a.set_xlim(-1, 14)
        a.set_yticks([])
        a.set_xlabel('energy loss (eV)')
        a.set_title('(b) RIXS at L$_3$' if col == 0 else '(c) RIXS at L$_2$', pad=30)
        a.legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=7, ncol=2, borderaxespad=0.3)
        if col == 0:
            a.set_ylabel('intensity (max above 0.6 eV loss = 1), offset')
    for (lbl, W, *_), sp in zip(NIO_ROWS, spec):
        c = (eloss > 3.6) & (eloss < 11)
        out[lbl] = {k: round(float(eloss[c][np.argmax(sp[i][c])]), 3) for i, k in enumerate(keys)}
    out['experiment'] = {k: round(float(_nio_exp_rixs(k)[0][(_nio_exp_rixs(k)[0] > 3.6)][
        np.argmax(_nio_exp_rixs(k)[1][_nio_exp_rixs(k)[0] > 3.6])]), 3) for k in 'DE'}
    fig.text(0.01, 0.0, 'Haverkort et al. (2012) Δ, U, Q, V unchanged; model L$_3$ peak aligned to '
             'experiment. Broadening as in Magnuson (2002): Lorentzian 0.6/0.8 eV FWHM, Gaussian 0.4 eV '
             '(XAS), 0.65 eV (RIXS). Dotted: d–d losses 1.1/1.7/2.9 eV; grey: charge-transfer region.\n'
             'The elastic line and, at L$_2$, L$_3$ fluorescence after Coster–Kronig decay are in the '
             'experiment but not in the model.', fontsize=7, color=INK2)
    _save(fig, 'aim_14_nio_overlay')
    _metrics_update('nio_overlay_ct_peaks', out)


def example_15_nio_band():
    """NiO: a band bath gives fluorescence-like CT emission (RIXS) and moves the XPS satellite."""
    eB = _nio_exp_xas()[2]
    gam = [[14.25, 0.3], [16.25, 0.4]]
    eloss = np.linspace(-1, 14, 900)
    rk = dict(NIO_RIXS_GEOM, gamma_c=gam, gamma_f=0.1, gauss_fwhm=0.65)
    cw = (eloss > 3.6) & (eloss < 11)
    dw = (eloss > 0.6) & (eloss < 3.6)
    exp_ct = {}
    for k in 'DE':
        lo, iy = _nio_exp_rixs(k)
        s_ = lo > 3.6
        exp_ct[k] = float(lo[s_][np.argmax(iy[s_])])
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw=dict(width_ratios=[1.1, 0.9, 1.25]))
    # (a) CT peak vs incident energy
    a = axes[0]
    inc = np.arange(854.6, 861.01, 0.1)
    out = dict(incident=inc.round(2).tolist())
    for lbl, W, c, lw, ls in NIO_ROWS[1:]:
        ion = xr.solve_ion(nio_model(W=W), verbose=False)
        r = xr.rixs(ion, inc - eB, eloss, **rk).intensity
        pk = np.array([eloss[cw][np.argmax(y[cw])] for y in r])
        rel = np.array([y[cw].max() / y[dw].max() for y in r])
        ok = (rel > 0.25) & (pk > 3.7)     # a CT peak, not the edge of the window
        a.plot(inc[ok], pk[ok], 'o', color=c, ms=3, label=lbl)
        out[lbl] = np.where(ok, pk, np.nan).round(3).tolist()
    a.plot([NIO_EXC['D'], NIO_EXC['E']], [exp_ct['D'], exp_ct['E']], 's', color=EXPD, ms=6,
           mfc='none', mew=1.3, label='experiment (D, E)')
    a.plot(inc, inc - 850.9, color=MUTED, lw=0.8, ls='--', label='constant emission, 850.9 eV')
    a.set_xlabel('incident energy (eV)')
    a.set_ylabel('charge-transfer peak loss (eV)')
    a.set_title('(a) CT peak: fixed loss vs fixed emission')
    a.legend(fontsize=6.5, loc='upper left')
    # (b) spectrum-D CT peak vs band width
    a = axes[1]
    widths = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    pkD, ratD = [], []
    for W in widths:
        ion = xr.solve_ion(nio_model(W=W), verbose=False)
        y = xr.rixs(ion, [NIO_EXC['D'] - eB], eloss, **rk).intensity[0]
        pkD.append(float(eloss[cw][np.argmax(y[cw])]))
        ratD.append(float(y[cw].max() / y[dw].max()))
    lo, iy = _nio_exp_rixs('D')
    exp_rat = float(iy[lo > 3.6].max() / iy[(lo > 0.6) & (lo < 3.6)].max())
    a.plot(widths, pkD, '-o', color=BLUE, ms=4, mec='white', mew=1)
    for w, p_, r_ in zip(widths, pkD, ratD):
        a.annotate(f'{r_:.1f}', (w, p_), xytext=(4, 4), textcoords='offset points', fontsize=7,
                   color=INK2)
    a.axhline(exp_ct['D'], color=EXPD, lw=0.7, ls=(0, (2, 2)))
    a.annotate(f'measured (CT/d–d = {exp_rat:.1f})', (0.0, exp_ct['D']), xytext=(0, 3),
               textcoords='offset points', ha='left', fontsize=7, color=INK2)
    a.set_ylim(3.7, 6.6)
    a.set_xlabel('O 2p band width W (eV), 4 shells')
    a.set_ylabel('CT peak loss at D (eV)')
    a.set_title('(b) spectrum D (856.5 eV) vs band width')
    a.text(0.02, 0.02, 'numbers: CT / d–d peak-height ratio', transform=a.transAxes, fontsize=6.5,
           color=INK2)
    out['width_scan'] = dict(widths=widths, peak_D=pkD, ratio_D=ratD, exp=exp_ct, exp_ratio_D=exp_rat)
    # (c) Ni 2p XPS vs Ghiasi (2019)
    a = axes[2]
    d = load_digitized('ghiasi2019_NiO_Ni2p_XPS.csv')
    be, iy = d[:, 0], d[:, 1]
    keep = be < 869.6                 # 2p3/2 only: the figure cuts through 2p1/2
    be, iy = be[keep], iy[keep]
    iy = iy - _shirley(be, iy, 851.0, 869.5)
    w = (be > 850) & (be < 858)
    e_main = float(be[w][np.argmax(iy[w])])
    a.plot(be, iy / iy[w].max(), '.', color=EXPD, ms=1.5, label='experiment (Ghiasi 2019, Shirley removed)')
    xg = np.linspace(-6, 30, 1800)
    xps_out = {}
    for lbl, W, c, lw, ls in NIO_ROWS:
        m = nio_model('NiO_G', W=W)
        r = xr.xps(m, xg, gamma_c=_gamma_L23(m, 0.35, 0.7), gauss_fwhm=1.0, verbose=False)
        y = r.intensity / r.intensity[xg < 3].max()
        a.plot(xg + e_main, y, color=c, lw=lw, ls=ls, label=lbl)
        px, py = _peaks(xg, y, 3.0, 12.0, min_rel=0.05)
        xps_out[lbl] = float(px[np.argmax(py)]) if len(px) else None
    a.set_xlim(849, 870)
    a.invert_xaxis()
    a.set_yticks([])
    a.set_xlabel('binding energy (eV); model main line on the measured one')
    a.set_title('(c) Ni 2p$_{3/2}$ XPS, Ghiasi et al. (2019) parameters')
    a.legend(fontsize=6.5, loc='upper left')
    out['xps_satellite'] = xps_out
    fig.text(0.01, -0.05, 'Band: semi-elliptic, centred on the one-level energy, Σ V$_k^2$ = V$^2$, 4 shells. '
             'RIXS: Haverkort (2012) set, geometry and broadening of Magnuson (2002). XPS: Ghiasi (2019) set, '
             'Gaussian 1.0 eV FWHM; experiment = HAXPES of Taguchi et al. PRL 100, 206401 (2008).',
             fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, 'aim_15_nio_band')
    _metrics_update('nio_band', out)



# ---- 16: general bath topologies of the dataset driver ----------------------
YELLOW = '#f2a600'           # validated categorical slot 4
TOPO_DEMO = {                # one Ni2+ parameter set (Haverkort NiO), four baths
    'ligand': dict(band_width=5.0),
    'two_ligand': dict(band_width=0.0, band_width2=0.0, ddelta2=2.0, v2_scale=0.6),
    'donor_acceptor': dict(band_width=0.0, delta_acc=3.0, v_acc=1.5, r_acc_eg=0.2),
    'metal': dict(band_width=6.0, fermi_frac=0.7),
}
TOPO_LABEL = {'ligand': 'ligand band (W = 5 eV, 4 shells)',
              'two_ligand': r'two ligand levels ($\Delta_2 = \Delta + 2$ eV, $V_2 = 0.6\,V$)',
              'donor_acceptor': r'donor level + empty $\pi^*$ ($\Delta_{acc}$ = 3 eV)',
              'metal': r'metallic band (W = 6 eV, split at $E_F$)'}


def example_16_bath_topologies():
    """One Ni2+ parameter set in the four bath topologies of the dataset driver."""
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[('Ni', 2)], topologies='all')
    base = dict(atom='Ni', valence=2, delta=4.7, U_dd=7.3, dQ=1.2, v_eg=2.06,
                r_t2g=1.21 / 2.06, ten_dq=0.56, ten_dq_bath=1.44, scale=0.8, temperature=300.0)
    gam = [[14.25, 0.3], [16.25, 0.4]]
    g = np.linspace(-4, 22, 1600)
    eloss = np.linspace(-0.5, 12, 700)
    xg = np.linspace(-4, 26, 1500)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    out = {}
    for (bt, extra), c in zip(TOPO_DEMO.items(), [BLUE, ORANGE, AQUA, YELLOW]):
        th = dict(base, bath_type=bt, ligand='O', **extra)
        m = ds.model_from_theta(th, spec, 'L23')
        ion = xr.solve_ion(m, verbose=False)
        lab = ds._labels(ion)
        x = xr.xas(ion, g, gamma_c=gam, gauss_fwhm=0.4)
        axes[0].plot(g, x.intensity / x.intensity.max(), color=c, lw=1.4)
        r = xr.rixs(ion, [3.3], eloss, **NIO_RIXS_GEOM, gamma_c=gam, gamma_f=0.1,
                    gauss_fwhm=0.65).intensity[0]
        axes[1].plot(eloss, r / r[eloss > 0.6].max(), color=c, lw=1.4)
        p = xr.xps(m, xg, gamma_c=_gamma_L23(m, 0.35, 0.7), gauss_fwhm=1.0, verbose=False)
        axes[2].plot(xg, p.intensity / p.intensity.max(), color=c, lw=1.4,
                     label=f"{TOPO_LABEL[bt]}\n"
                           rf"$\langle n_d\rangle$ = {lab['n_d']:.2f}, ligand holes {lab['h_bath']:.2f}, "
                           f"back-donated {lab['e_bath']:.2f}")
        out[bt] = {k: lab[k] for k in ('n_d', 'h_bath', 'e_bath', 'w_nm1')}
    axes[0].set_xlabel('photon energy, strongest peak = 0 (eV)')
    axes[0].set_title('(a) L$_{2,3}$ XAS')
    axes[1].set_xlabel('energy loss (eV)')
    axes[1].set_title('(b) RIXS 3.3 eV above the L$_3$ peak')
    axes[2].set_xlabel('binding energy relative to the main line (eV)')
    axes[2].set_title('(c) 2p XPS')
    for a in axes:
        a.set_yticks([])
    axes[2].legend(fontsize=6.5, loc='upper right')
    fig.text(0.01, -0.04, 'Ni2+ with Haverkort (2012) Δ, U, Q, V and 10Dq in every panel; only the bath '
             'changes (dataset.model_from_theta with the bath_type shown). Same geometry and broadening as '
             'figure 14.', fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, 'aim_16_bath_topologies')
    _metrics_update('bath_topologies', out)



EXAMPLES = [example_1_nio_xas, example_2_nio_rixs, example_3_nio_xps,
            example_4_delta_series, example_5_xps_gallery, example_6_xas_gallery,
            example_7_ground_state_map, example_8_numerics, example_9_benchmark,
            example_10_cyanides, example_11_ni_metal, example_12_cyanide_overlay,
            example_13_ni_overlay, example_14_nio_overlay, example_15_nio_band,
            example_16_bath_topologies]

if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        for n, f in enumerate(EXAMPLES, 1):
            print(f'{n}: {f.__doc__.strip().splitlines()[0]}')
        sys.exit(0)
    todo = EXAMPLES if args == ['all'] else [EXAMPLES[int(a) - 1] for a in args]
    for f in todo:
        t = time.time()
        print(f'[{f.__name__}]')
        f()
        print(f'  {time.time() - t:.1f} s')
