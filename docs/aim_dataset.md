# Impurity-model spectral datasets with `xas_rixs.dataset`

How to generate large, labelled sets of Anderson-impurity-model spectra: many
sampled Hamiltonian parameter sets θ, each turned into L-edge XAS, 2p XPS
and (optionally) L₃ RIXS on fixed grids, plus the ground-state labels the
spectra are meant to encode. For the single-ion model, see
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
| `ten_dq` | 0.3 … 1.8 | 1.0 … 2.5 for Ti⁴⁺ and V⁵⁺ |
| `ten_dq_bath` | 0 … 2 | ligand-orbital splitting (2T_pp) |
| `scale` | 0.6 … 1.0 | Slater-integral reduction, dd and core–d together |
| `temperature` | 300 K | fixed |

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

* **One ligand shell** compresses the O 2p band into a single level. That is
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
