"""Figure for docs/delta_convention: NiO decomposition and literature sets.

Run:  PYTHONPATH=<edrixs> python tools/delta_convention_figure.py
Writes docs/figures/delta_convention.pdf (vector, for the LaTeX note) and .png.
"""
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import edrixs
import xas_rixs as xr

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'examples'))
import aim_examples as A  # noqa: E402  (style + LIT parameter sets)

INK, INK2, MUTED, BLUE, ORANGE = A.INK, A.INK2, A.MUTED, A.BLUE, A.ORANGE

# ---- NiO decomposition (edrixs example_03 inputs) -------------------------
zeta = edrixs.utils.get_atom_data('Ni', '3d', 8, edge='L3')['v_soc_i'][0]
B = tuple(0.162 / (2 * np.sqrt(6)) * np.array([1., 1., 2.]))
base = dict(atom='Ni', valence=2, param_source='edrixs', nbath=1, delta=4.7,
            U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21)
steps = [('multiplets', dict(ten_dq=0, ten_dq_bath=0, soc_v_i=0, soc_v_n=0)),
         ('10Dq', dict(ten_dq=0.56, ten_dq_bath=0, soc_v_i=0, soc_v_n=0)),
         ('3d SOC', dict(ten_dq=0.56, ten_dq_bath=0, soc_v_i=zeta, soc_v_n=zeta)),
         (r'10Dq$_L$', dict(ten_dq=0.56, ten_dq_bath=1.44, soc_v_i=zeta, soc_v_n=zeta)),
         ('exch. field', dict(ten_dq=0.56, ten_dq_bath=1.44, soc_v_i=zeta,
                              soc_v_n=zeta, ext_B=B))]
vals = [4.7] + [xr.charge_transfer_energies(xr.IonModel(**base, **kw))['delta_eff']
                for _, kw in steps]

# ---- literature sets -------------------------------------------------------
names = {'NiO_H': 'NiO (Haverkort)', 'NiO_G': 'NiO (Ghiasi)', 'CoO_G': 'CoO',
         'Fe2O3_G': r'$\alpha$-Fe$_2$O$_3$', 'FeTiO3_G': r'FeTiO$_3$',
         'MnO_H': 'MnO', 'SrTiO3_H': r'SrTiO$_3$ (Haverkort)',
         'SrTiO3_K': r'SrTiO$_3$ (Hariki)', 'La2CuO4': r'La$_2$CuO$_4$'}
lit = [(names[k], A.LIT[k]['delta'] if 'delta' in A.LIT[k] else A.model(k).delta,
        xr.charge_transfer_energies(A.model(k))['delta_eff']) for k in names]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1.15]))

# (a) waterfall
labels = [r'$\Delta$ (input)'] + [s[0] for s in steps] + [r'$\Delta_{\rm eff}$']
x = np.arange(len(labels))
a.bar(0, vals[0], width=0.6, color=BLUE, edgecolor='white', linewidth=1)
for i in range(1, len(vals)):
    lo, hi = sorted((vals[i - 1], vals[i]))
    up = vals[i] >= vals[i - 1]
    a.bar(i, max(hi - lo, 0.02), bottom=lo, width=0.6,
          color=INK2 if up else MUTED, edgecolor='white', linewidth=1)
    a.text(i, hi + 0.08, f'{vals[i] - vals[i - 1]:+.2f}', ha='center', va='bottom',
           fontsize=7, color=INK2)
    a.plot([i - 1 + 0.3, i - 0.3], [vals[i - 1]] * 2, color=MUTED, lw=0.6)
a.bar(len(vals), vals[-1], width=0.6, color=ORANGE, edgecolor='white', linewidth=1)
a.plot([len(vals) - 1.3, len(vals) - 0.3], [vals[-1]] * 2, color=MUTED, lw=0.6)
a.text(0, vals[0] + 0.08, f'{vals[0]:.2f}', ha='center', va='bottom', fontsize=7, color=INK)
a.text(len(vals), vals[-1] + 0.08, f'{vals[-1]:.3f}', ha='center', va='bottom',
       fontsize=7, color=INK)
a.set_xticks(x, labels, rotation=35, ha='right')
a.set_ylim(4.0, 6.7)
a.set_ylabel('energy (eV)')
a.set_title('(a) NiO, edrixs example_03 inputs', loc='left')

# (b) dumbbell
y = np.arange(len(lit))[::-1]
for yi, (n, d, de) in zip(y, lit):
    b.plot([d, de], [yi, yi], color=MUTED, lw=1.2, zorder=1)
    b.scatter([d], [yi], s=34, color=BLUE, edgecolor='white', linewidth=1.5, zorder=2)
    b.scatter([de], [yi], s=34, color=ORANGE, edgecolor='white', linewidth=1.5, zorder=2)
    b.text(max(d, de) + 0.25, yi, f'{de - d:+.2f}', va='center', fontsize=7, color=INK2)
b.set_yticks(y, [n for n, _, _ in lit])
b.set_xlim(1.5, 10.6)
b.set_xlabel('energy (eV)')
b.scatter([], [], s=34, color=BLUE, label=r'$\Delta$ (input, averaged)')
b.scatter([], [], s=34, color=ORANGE, label=r'$\Delta_{\rm eff}$ (lowest states)')
b.legend(loc='lower right', frameon=False, fontsize=7)
b.set_title('(b) literature parameter sets', loc='left')
b.grid(axis='x', color='#e6e5e1', lw=0.5)
b.set_axisbelow(True)

fig.tight_layout()
out = ROOT / 'docs' / 'figures' / 'delta_convention'
fig.savefig(out.with_suffix('.pdf'))
fig.savefig(out.with_suffix('.png'), dpi=200)
print('NiO steps', [round(v, 3) for v in vals])
print('lit', [(n, d, round(de, 2)) for n, d, de in lit])
