#!/usr/bin/env python
"""Figures and numbers for docs/nio_demo.pdf (NiO RIXS and XPS, three models vs experiment).

    PYTHONPATH=<edrixs> python tools/nio_demo_figures.py
    tectonic docs/tex/nio_demo.tex --outdir docs

Writes docs/figures/aim_14_nio_overlay.{png,pdf}, aim_15_nio_band.{png,pdf},
nio_demo_xps.{png,pdf} and output/aim/nio_demo.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples'))
import aim_examples as A          # noqa: E402
import xas_rixs as xr             # noqa: E402
plt = A.plt


def xps_detail():
    """2p3/2 XPS of the three models on the HAXPES spectrum, and the band model by configuration."""
    d = A.load_digitized('ghiasi2019_NiO_Ni2p_XPS.csv')
    be, iy = d[:, 0], d[:, 1]
    k = be < 869.6
    be, iy = be[k], iy[k]
    iy = iy - A._shirley(be, iy, 851.0, 869.5)
    iy /= iy.max()
    e_main = float(be[np.argmax(iy)])
    px, py = A._peaks(be, iy, e_main + 4, 868, min_rel=0.1)
    exp_sat = float(px[np.argmax(py)] - e_main)
    xg = np.linspace(-6, 16, 1400)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
    a1.plot(be, iy, '.', color=A.EXPD, ms=1.6, label='experiment (HAXPES, Shirley removed)')
    out = dict(exp=dict(main=e_main, satellite=exp_sat), models={})
    res_band = None
    for lbl, W, c, lw, ls in A.NIO_ROWS:
        m = A.nio_model('NiO_G', W=W, method='exact')     # exact: configuration split
        gam = A._gamma_L23(m, 0.35, 0.7)
        r = xr.xps(m, xg, gamma_c=gam, gauss_fwhm=1.0, verbose=False)
        y = r.intensity / r.intensity[xg < 3].max()
        a1.plot(xg + e_main, y, color=c, lw=lw, ls=ls, label=lbl)
        pe, ph = A._peaks(xg, y, 3.0, 12.0, min_rel=0.05)
        half = xg[(y >= 0.5) & (xg < 3)]
        out['models'][lbl] = dict(satellite=float(pe[np.argmax(ph)]) if len(pe) else None,
                                  main_fwhm=float(half.max() - half.min()),
                                  n_d=float(r.info['n_d']),
                                  gs_config={int(a): float(b) for a, b in r.info['gs_config'].items()})
        if W:
            res_band, m_band, gam_band = r, m, gam
    a1.set_xlim(849, 869)
    a1.invert_xaxis()
    a1.set_yticks([])
    a1.set_xlabel('binding energy (eV); model main line on the measured one')
    a1.set_title('(a) Ni 2p$_{3/2}$ XPS of NiO, Ghiasi (2019) parameters')
    a1.legend(fontsize=7, loc='upper left')
    parts = res_band.by_configuration(xg, gamma_c=gam_band, gauss_fwhm=1.0)
    tot = res_band.intensity / res_band.intensity[xg < 3].max()
    a2.plot(xg, tot, color=A.MUTED, lw=1.0, label='total')
    names = {8: r'$\underline{c}\,d^8$', 9: r'$\underline{c}\,d^9\underline{L}$',
             10: r'$\underline{c}\,d^{10}\underline{L}^2$'}
    for c, (n, y) in zip(A.SERIES, sorted(parts.items())):
        a2.plot(xg, y / res_band.intensity[xg < 3].max(), color=c, lw=1.3,
                label=f'final state {names.get(n, n)}')
    a2.set_xlim(-3, 13)
    a2.set_xlabel('binding energy relative to the main line (eV)')
    a2.set_yticks([])
    a2.set_title(f'(b) O 2p band model (W = {A.NIO_BAND_W:g} eV), split by final state')
    a2.legend(fontsize=7, loc='upper right')
    fig.text(0.01, -0.04, 'Lorentzian HWHM 0.35 eV (2p3/2), Gaussian FWHM 1.0 eV (Ghiasi: 0.5 eV HWHM). '
             'Experiment: Taguchi et al. PRL 100, 206401 (2008), as shown in Ghiasi et al. PRB 100, 075146 (2019) Fig. 1(b).',
             fontsize=7, color=A.INK2)
    fig.tight_layout()
    A._save(fig, 'nio_demo_xps')
    return out


if __name__ == '__main__':
    A.SAVE_PDF = True
    A.example_14_nio_overlay()
    A.example_15_nio_band()
    xps = xps_detail()
    ct = {}
    for lbl, W, *_ in A.NIO_ROWS:
        m = A.nio_model('NiO_H', W=W)
        e = xr.charge_transfer_energies(m) if W is not None else {}
        ion = xr.solve_ion(m, verbose=False)
        lab = xr.ground_state_labels(ion)
        ct[lbl] = dict(n_d=float(ion.info['n_d']), delta_eff=e.get('delta_eff'),
                       config={int(a): float(b) for a, b in lab['config'].items()},
                       ligand_top=e.get('ligand_top'))
    metrics = json.loads(A.METRICS.read_text())
    out = dict(xps=xps, ground_state_NiO_H=ct, rixs_ct=metrics['nio_overlay_ct_peaks'],
               band=metrics['nio_band'])
    (A.OUT / 'nio_demo.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(dict(xps=xps, gs=ct), indent=1, default=float))
