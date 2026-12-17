# Impurity-model spectral datasets with `xas_rixs.dataset`

How to generate large, labelled sets of Anderson-impurity-model spectra: many
sampled Hamiltonian parameter sets θ, each turned into L-edge XAS, 2p XPS
and (optionally) L₃ RIXS on fixed grids, plus the ground-state labels the
spectra are meant to encode. The campaign plan (model tiers, cost, budget,
phases) is [aim_workflow.md](aim_workflow.md). For the single-ion model, see
[single_ion_workflow.md](single_ion_workflow.md).

## 1. Quick start

```bash
# write the default spec, edit it, then run (resumable: rerun the same line)
python -m xas_rixs.dataset --out data/aim_run1 --n 0 --write-spec
python -m xas_rixs.dataset --out data/aim_run1 --n 20000 --spec data/aim_run1/spec.json \
                           --workers 12
```

```python
from xas_rixs import dataset as ds

spec = ds.default_spec(ions=[('Ni', 2), ('Co', 2), ('Fe', 3)], rixs=True, max_holes=1)
spec['priors']['delta'] = ('uniform', 0.0, 8.0)            # edit freely
ds.generate(spec, n=20000, out_dir='data/aim_run1', n_workers=12)   # in a __main__ guard
data = ds.load_dataset('data/aim_run1')
data['theta'], data['theta_names']          # (n, p) sampled parameters
data['xas_L']                               # (n, 3, 331): isotropic, LH, LV
data['xps_2p'], data['rixs_L3']             # (n, 341), (n, 11, 251)
data['labels'], data['label_names']         # n_d, S_total, w_n, w_n1, w_n2, ...
data['xas_L_sticks'], data['xps_2p_sticks'] # poles (energy, weight), NaN-padded
data['ok'], data['errors']                  # failures are recorded, not fatal
```

`generate` uses worker processes, so call it under
`if __name__ == '__main__':` in a script (macOS and Windows spawn workers by
re-importing the main module).

## 2. What one sample is

`draw_theta(spec, i)` picks an ion uniformly from `spec['ions']` and draws
every prior. Sample `i` always gets the same θ, from the seed `(spec['seed'], i)`.
`simulate(θ, spec)` then:

1. builds the `IonModel` (`model_from_theta`: `U_dc = U_dd + dQ`,
   `v_t2g = r_t2g · v_eg`, `scale_dd = scale_dc = scale`, plus `spec['fixed']`);
2. solves the L₂,₃ edge once (`solve_ion`) and computes XAS in each
   polarisation and the RIXS map from that solution;
3. computes the 2p XPS (`xps`), which needs its own final-state space;
4. computes the ground-state labels (`ground_state_labels`).

| label | meaning |
|---|---|
| `n_d` | thermal ⟨n_d⟩ of the impurity |
| `w_n`, `w_n1`, `w_n2` | weights of dⁿ, dⁿ⁺¹L̲, dⁿ⁺²L̲² |
| `S_total`, `S` | spin of impurity + ligand (conserved up to SOC), and of the impurity alone |
| `L2`, `LS` | ⟨L²⟩, ⟨L·S⟩ of the impurity |
| `n_eg`, `n_t2g` | e_g and t₂g occupations |
| `gs_degeneracy`, `gap` | ground-state degeneracy; first excitation > 10 meV (NaN if not reached) |
| `delta_eff`, `U_eff` | lowest-state charge-transfer gap and Coulomb U at zero hopping (the sampled `delta` is the multiplet-averaged edrixs Δ) |
| `w_nm1` | weight of dⁿ⁻¹ (metal-to-ligand charge transfer; non-zero only with an empty bath shell) |
| `h_bath`, `e_bath` | total holes in the filled bath shells and electrons in the empty ones |

With `--topologies`, each shard also stores the string arrays `bath_type` and
`ligand` (section 3.1).

## 3. Default priors

These are the defaults in `DEFAULT_PRIORS` and `DEFAULT_ION_PRIORS`, in eV. The
ranges span the published fits collected in
[aim_validation.md](aim_validation.md).

| parameter | range | note |
|---|---|---|
| `delta` | −2 … 9 | −4 … 3 for Cu³⁺, Fe⁴⁺, Co⁴⁺; −3 … 4 for Ni³⁺ |
| `U_dd` | 4 … 9 | |
| `dQ` = `U_dc − U_dd` | 0.5 … 2.5 | in every published set, Q exceeds U by 1–2 eV |
| `v_eg` | 1.2 … 3.5 | 2.5 … 4.5 for Ti⁴⁺ and V⁵⁺ |
| `r_t2g` = `v_t2g / v_eg` | 0.45 … 0.65 | 0.5 (Kotani school) to 0.58 (2pdπ / √3 pdσ) |
| `ten_dq` | 0.2 … 1.8 | 1.0 … 2.5 for Ti⁴⁺ and V⁵⁺; the impurity-model 10Dq is smaller than a single-ion one (CoO, FeTiO₃: 0.25) |
| `ten_dq_bath` | 0 … 2 | ligand-orbital splitting (2T_pp) |
| `scale` | 0.6 … 1.0 | Slater-integral reduction, dd and core–d together |
| `temperature` | 300 K | fixed |
| `band_width` | 2 … 7 | only with `default_spec(band=True)` / `--band`: a semi-elliptic O 2p band in `fixed['n_band']` = 4 shells instead of one level; provisional range (NiO needs 4–6 eV) |

### 3.1 General baths (`--topologies`)

`default_spec(topologies='all')` (CLI `--topologies all`, or a comma list)
draws a bath topology per sample (uniform weights by default; set `spec["bath_types"]` to reweight), then a
ligand class, and stores both as labels. Layouts are in `DEFAULT_BATH_LAYOUT`
and stay within the 4-shell limit.

| `bath_type` | shells, truncation | extra parameters |
|---|---|---|
| `ligand` | 4-shell filled band, `max_holes=1` | `band_width` 2–7 |
| `two_ligand` | 2 + 2 filled shells | `band_width`, `band_width2` 1–5; `ddelta2` −3…3 (Δ of band 2 relative to band 1); `v2_scale` 0.3–1 |
| `donor_acceptor` | 3-shell filled σ band + 1 empty π\* shell, one hole and one electron | `band_width` 1–4; `delta_acc` 1–6 (cost of dⁿ → dⁿ⁻¹L⁺); `v_acc` 0.5–2.5 (t₂g); `r_acc_eg` 0–0.5 |
| `metal` | band split at E_F: 2 filled + 2 empty shells | `band_width` 2–8; `fermi_frac` 0.3–0.9; `delta` −3…3; `U_dd` 1–6; `v_eg` 0.8–2.5 |

Ligand classes (`DEFAULT_LIGANDS`) shift Δ and replace the band-width prior
for `ligand` and `two_ligand` samples:

| ligand | Δ shift (eV) | weight | band width |
|---|---|---|---|
| F | +2.0 | 1 | 1.5–4 |
| O | 0 | 2 | default |
| N | −0.5 | 0.5 | default |
| Cl | −1.0 | 1 | 2–5 |
| Br | −1.5 | 1 | 2–5 |
| I | −2.5 | 0.5 | 2–5 |
| S | −2.0 | 1 | 3–7 |
| Se | −2.5 | 0.5 | 3–7 |
| Te | −3.0 | 0.5 | 3–7 |

These shifts follow the electronegativity trend (Zaanen–Sawatzky–Allen); they
are not fitted values. Only oxides, the Fe cyanides (`donor_acceptor`) and Ni
metal (`metal`) have been compared with experiment. Ligand spin-orbit coupling
(important for Br, I, Te) is not included. `theta` is the union of all
parameter names; parameters a topology doesn't use are NaN.

The priors are uniform and independent. A realistic θ distribution, for
example one correlated with the ion's oxidation state, is for you to set.

## 4. Cost

`tools/benchmark_aim.py` times one sample per ion and truncation. Each
sample covers XAS in three polarisations, XPS, and an 11-energy RIXS map,
all on one core. The results are in [aim_validation.md](aim_validation.md#benchmark).
Rules of thumb:

* **`max_holes=1`** (dⁿ + dⁿ⁺¹L̲) is the default. Mid-shell ions take tens
  of seconds per sample with RIXS and a few seconds without.
  **`max_holes=2`** adds dⁿ⁺²L̲². That changes ⟨n_d⟩ by about 0.02 for NiO,
  but it multiplies the core-hole space of d³–d⁵ ions by 5–10.
* The Krylov sizes `n_kryl = n_kryl_f = 200` reproduce the 400-step
  spectra to ≤ 4·10⁻⁵ (relative) at the default broadenings. Tested on Fe³⁺
  and Mn³⁺.
* RIXS is the most expensive observable for mid-shell ions, because their
  ground multiplet is degenerate (e.g. 6 states for ⁶A₁) and every
  degenerate state is a separate Kramers–Heisenberg sum. Fewer incident
  energies make it proportionally cheaper.
* Use one worker per physical core. Workers run single-threaded BLAS
  (`OMP_NUM_THREADS=1` is set before they start).

## 5. Physics caveats for a dataset

* **One ligand shell** compresses the O 2p band into a single level
  (`band=True` samples a band instead; it is needed for charge-transfer RIXS). That is
  adequate for late transition-metal oxides. It overestimates the
  charge-transfer satellite energy of d⁰ ions, which have large V (SrTiO₃:
  17.6 vs 13.4 eV measured; see the validation). Non-local screening from
  neighbouring metal sites (the split NiO XPS main line) is absent.
* **The energy axis is relative.** Every spectrum is referenced to its
  strongest peak (`reference='peak'`), so the chemical shift between ions is
  not in the data. To keep it, set `fixed['reference'] = 'raw'` and choose a
  grid wide enough for the raw energies. In the impurity model those depend
  on Δ, U and Q.
* **The RIXS core-hole width** cannot be changed after generation (it sits in
  the Kramers–Heisenberg denominator). The XAS and XPS widths can be changed
  from the stored sticks.
* **D₄ₕ hopping** is available (`v_irrep`) but has no default prior. The
  default spec is O_h.
