# The charge-transfer energy Δ: which one is it?

PDF version with figures: [delta_convention.pdf](delta_convention.pdf) (source `docs/tex/delta_convention.tex`, figure from `tools/delta_convention_figure.py`).

There are two different quantities that both get called "the charge-transfer
energy". `xas_rixs` takes the first one as input and reports the second one.

| name | definition | in `xas_rixs` |
|---|---|---|
| **Δ** (averaged) | E_av(dⁿ⁺¹L̲) − E_av(dⁿ): the difference between configuration averages, with no multiplets, crystal field, spin-orbit coupling, ligand splitting or hopping | input `IonModel(delta=...)` |
| **Δ_eff** (lowest-state) | E_min(dⁿ⁺¹L̲) − E_min(dⁿ): the gap between the *lowest* states of the two configurations, with multiplets, crystal fields, spin-orbit coupling and fields included but the hopping switched off | output `charge_transfer_energies(model)['delta_eff']` |

The averaged Δ is the parameter of Zaanen–Sawatzky–Allen cluster models,
EDRIXS (`Delta` in `edrixs.utils.CT_imp_bath`) and the Quanty-based papers
this repository takes its parameter sets from (Haverkort et al. 2012, Ghiasi
et al. 2019, Hariki et al. 2022). Δ_eff is what EDRIXS's
[`example_05_charge_transfer`](https://edrixs.github.io/edrixs/stable/auto_examples/example_05_charge_transfer.html)
calls the charge-transfer energy.

## How the averaged Δ enters the Hamiltonian

With nominal occupancy n, U = U_dd and core-hole potential Q = U_dc, the
impurity level is set so that the configuration averages come out at

| configuration | average energy |
|---|---|
| dⁿ | 0 |
| dⁿ⁺¹L̲ | Δ |
| dⁿ⁺²L̲² | 2Δ + U |
| c̲dⁿ⁺¹ (XAS/RIXS intermediate) | Δ_c = Δ − Q relative to c̲dⁿ |
| c̲dⁿ⁺²L̲ | 2Δ + U − Q relative to c̲dⁿ |

This is ε_d = Δ − nU, with the d level lowered by Q when a core hole is
present (see `xas_rixs.bath`). It is the same set of levels EDRIXS gets from
`CT_imp_bath` and `CT_imp_bath_core_hole`. In EDRIXS the core-hole level
absorbs −6Q and the averaged F⁰_dc adds back +5Q, which nets to the same −Q.
So, for the same inputs, **Δ in `xas_rixs` means the same thing as Δ in
EDRIXS.**

## Why Δ_eff differs from Δ

Δ_eff − Δ collects every energy that the configuration average leaves out:

1. **Multiplets.** Hund's coupling pulls the lowest term of each
   configuration below its average, and by different amounts in dⁿ and
   dⁿ⁺¹. A single-hole d⁹ has no multiplet splitting at all.
2. **Crystal field.** The lowest crystal-field state of each configuration
   moves by a different multiple of 10Dq.
3. **Ligand splitting (10Dq_L or T_pp).** This raises the top ligand level,
   so moving an electron out of it costs less.
4. **Spin-orbit coupling and exchange fields.** Usually small.

The hopping V is off for Δ_eff, and U and Q do not affect it. Because Δ only
shifts ε_d rigidly, **Δ_eff − Δ does not depend on Δ, U or Q.** It depends
only on the ion, the Slater integrals, the crystal fields, spin-orbit
coupling and the bath splitting. That makes converting between the two a
single subtraction (see below).

## Worked example: NiO (Ni²⁺ d⁸), EDRIXS example_03 inputs

The inputs are Δ = 4.7, U = 7.3, Q = 8.5, 10Dq = 0.56, 10Dq_L = 1.44,
EDRIXS Slater integrals (F²_dd = 9.79, F⁴_dd = 6.08), ζ_3d = 0.083 and the
example's exchange field (0.162 eV on 2S along [1,1,2]). Turning the terms
on one at a time:

| step | Δ_eff (eV) | change | origin |
|---|---|---|---|
| averaged Δ | 4.700 | | input |
| + multiplets | 5.918 | +1.218 | d⁸ ³F lies 1.22 eV below the d⁸ average; d⁹ has one term only |
| + 10Dq = 0.56 | 6.254 | +0.336 | d⁸ ³A₂g gains −1.2·10Dq, d⁹ ²E_g gains −0.6·10Dq; difference −0.6·10Dq lowers dⁿ more |
| + 3d spin-orbit | 6.263 | +0.009 | |
| + 10Dq_L = 1.44 | 5.399 | −0.864 | top ligand (e_g) level raised by 0.6·10Dq_L = 0.864 |
| + exchange field | **5.479** | +0.080 | |

The final **5.479 eV is exactly EDRIXS example_05's number.** That example
then adds T_pp = 1 eV for the ligand p–p hopping in its own convention and
reports 6.479 eV. The same calculation also gives U_eff =
E_min(d⁹) + E_min(d⁷) − 2E_min(d⁸) = 7.86 eV, against U = 7.3.

Reproduce it with:

```python
import numpy as np, edrixs, xas_rixs as xr
zeta = edrixs.utils.get_atom_data('Ni', '3d', 8, edge='L3')['v_soc_i'][0]
B = tuple(0.162 / (2 * np.sqrt(6)) * np.array([1., 1., 2.]))
m = xr.IonModel(atom='Ni', valence=2, param_source='edrixs', nbath=1,
                delta=4.7, U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21,
                ten_dq=0.56, ten_dq_bath=1.44, ext_B=B,
                soc_v_i=zeta, soc_v_n=zeta)
xr.charge_transfer_energies(m)   # delta_eff = 5.479, U_eff = 7.856
```

The regression test is
`tests/test_aim.py::test_effective_charge_transfer_matches_edrixs_example05`.

## The literature sets used in the validation

These use the parameters in `examples/aim_examples.py` (80 % Hartree–Fock
Slater integrals, no exchange field):

| system | dⁿ | Δ (input) | Δ_eff | Δ_eff − Δ | main reason |
|---|---|---|---|---|---|
| NiO (Haverkort 2012) | d⁸ | 4.7 | 5.40 | +0.70 | multiplets +, 10Dq_L − |
| NiO (Ghiasi 2019) | d⁸ | 4.4 | 5.90 | +1.50 | multiplets +, no 10Dq_L |
| CoO (Ghiasi 2019) | d⁷ | 4.1 | 5.21 | +1.11 | multiplets |
| α-Fe₂O₃ (Ghiasi 2019) | d⁵ | 3.7 | 5.94 | +2.24 | the high-spin d⁵ ⁶S is far below its average |
| FeTiO₃ (Ghiasi 2019) | d⁶ | 3.5 | 4.58 | +1.08 | multiplets |
| MnO (Haverkort 2012) | d⁵ | 8.0 | 9.19 | +1.19 | ⁶S offset, partly cancelled by 10Dq_L |
| SrTiO₃ (Haverkort 2012) | d⁰ | 6.0 | 4.10 | −1.90 | −0.4·10Dq (d¹ t₂g) − 0.6·10Dq_L = −0.72 − 1.19 |
| SrTiO₃ (Hariki 2022) | d⁰ | 3.0 | 2.21 | −0.79 | −0.4·10Dq only |
| La₂CuO₄ (illustrative) | d⁹ | 2.3 | 2.91 | +0.61 | crystal field on d⁹; d¹⁰ has no multiplets |

The offset ranges from −1.9 to +2.2 eV, so the two conventions cannot be
used interchangeably. Two patterns:

- **Mid-shell high-spin ions (d⁵–d⁸)** have Δ_eff > Δ by 1–2 eV, because
  Hund's coupling stabilises the lowest dⁿ term more than the dⁿ⁺¹ one.
- **d⁰ ions** have no dⁿ multiplets. The d¹ crystal field and the ligand
  splitting can only lower the gap, so Δ_eff < Δ.

## Practical rules

1. **Inputs** to `IonModel(delta=...)`, the dataset priors and every
   parameter table in `docs/` are averaged Δ values.
2. **A literature value defined as a lowest-state gap** (from optical gaps,
   some cluster papers, or EDRIXS example_05-style numbers) must be
   converted before use. Compute the offset once with any Δ, then subtract
   it:
   ```python
   off = xr.charge_transfer_energies(m)['delta_eff'] - m.delta
   delta_input = delta_eff_from_paper - off
   ```
   Watch for extra terms such as example_05's +T_pp.
3. **Check each paper's definition.** Papers do not always say which Δ they
   mean. The tell-tale signs of the averaged convention are "multiplet
   averaged", "configuration averaged", or a Hamiltonian written with ε_d =
   Δ − nU (or EDRIXS's `CT_imp_bath`).
4. **Datasets store both.** The prior samples the averaged `delta`, and
   each sample's labels include `delta_eff` and `U_eff` (see
   `docs/aim_dataset.md`). A model trained on the data can therefore target
   whichever one the application needs. Δ_eff is the one closer to what a
   spectrum shows directly, such as the position of the charge-transfer
   features.
