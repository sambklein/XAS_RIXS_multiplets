# Impurity-model spectral data generation: campaign plan

This is the plan for the Anderson-impurity-model (AIM) class of the multiplet
spectral-data campaign: 3d transition-metal ions Ti–Cu, many sampled
Hamiltonian parameter sets θ, every spectrum labelled with the θ that produced
it and with the ground-state quantities it is meant to encode. It is written
for the models this package implements today. Where the campaign proposal asks
for more (all 8 observables, four site symmetries, Zarr/Tiled output), §1
says what exists, what is available but unvalidated, and what is missing. The
single-ion plan is [single_ion_workflow.md](single_ion_workflow.md).

Related documents:

- [aim_dataset.md](aim_dataset.md): driver reference (spec, arrays, labels,
  default priors).
- [aim_validation.md](aim_validation.md): exact checks, literature sets and
  comparisons with measured spectra.
- [delta_convention.pdf](delta_convention.pdf): which Δ is sampled.
- [nio_demo.pdf](nio_demo.pdf): one ligand level against an O 2p band.

Status marks: ✅ available and validated · ⚠️ available, not validated ·
❌ not implemented.

## 1. Coverage

**Observables.** The proposal's grid is 2 edges × 4 techniques. Every
observable marked ✅ or ⚠️ runs in the dataset driver: an entry in
`spec['observables']` names its `kind` (`xas`, `rixs`, `xps`) and its `edge`,
and observables of the same edge share one solve.

| | XAS | XPS | XES | RIXS |
|---|---|---|---|---|
| **L edge (2p)** | ✅ L₂,₃ XAS, XMCD, XLD | ✅ 2p XPS (charge-transfer satellites) | ❌ Lα,β | ✅ L₃ / L₂ RIXS (d–d, charge transfer) |
| **K edge (1s)** | ⚠️ pre-edge (1s→3d quadrupole), `edge='K'`; ❌ main edge (1s→4p) | ⚠️ 1s XPS, `edge='K'` | ❌ Kα, Kβ | ⚠️ 1s→3d→1s, `edge='K'` |
| **other core levels** | | ⚠️ 3s, 3p XPS (`edge='M1'`, `'M23'`) | | |

- **✅** means validated: exact limits, sum rules, the sparse solvers, and
  comparisons with NiO (measured XAS, RIXS, XPS), CoO (2p satellite), the
  Fe cyanides and Ni metal
  ([aim_validation.md](aim_validation.md)).
- **⚠️ K edge:** runs with every bath type (NiO, one ligand level: K-XAS in
  0.1 s, 1s XPS in 0.2 s, satellite at +5.9 eV). It is not compared with
  experiment, and the core-hole potential is the same `U_dc` at both edges;
  the proposal's separate U_1s needs a per-edge override (§10).
  The T_d pre-edge lacks 3d–4p dipole mixing, as in the single-ion model.
- **❌ XES and the K main edge** need new drivers: a thermalised core-hole
  initial state (XES) and a 4p shell (main edge). Kα XES shares its final
  states with 2p XPS, so the 2p-hole spaces already exist.

**Ions.** The 16 ions of the first campaign are `dataset.IONS_3D`:

| element | in `IONS_3D` | in the proposal, not yet in the default list |
|---|---|---|
| Ti | 3+ 4+ | 2+ |
| V | 3+ 4+ | 2+ 5+ |
| Cr | 3+ | 2+ 4+ |
| Mn | 2+ 3+ 4+ | |
| Fe | 2+ 3+ | 4+ |
| Co | 2+ 3+ | 4+ |
| Ni | 2+ 3+ | |
| Cu | 2+ 3+ | 1+ (d¹⁰: no L or K pre-edge absorption; XPS only) |

Any tabulated ion can be added to `spec['ions']`. The default priors already
carry entries for V⁵⁺, Fe⁴⁺ and Co⁴⁺ (§5). The extra ions are d⁰–d⁵ or d¹⁰, so
the d²–d⁴ ones cost as much as the mid-shell ions of §3.

**Site symmetry.** The proposal samples O_h, T_d, D₄h and D₃d.

| symmetry | in the model (with a bath) | in the driver |
|---|---|---|
| O_h | `cf='cubic'`, `v_eg`, `v_t2g` | ✅ default, validated |
| T_d | negative `ten_dq`, and `v_t2g` > `v_eg` (t₂ bonds more strongly than e) | ⚠️ runs; no prior, not validated |
| D₄h tetragonal / square planar | `cf='tetragonal'` (`cf_d1`, `cf_d3`) or `'square_planar'`; hopping per D₄h irrep with `v_irrep` | ⚠️ runs; `cf_d1`, `cf_d3` can be sampled as priors, but `v_irrep` cannot yet |
| D₃d trigonal | `cf='matrix'` and an explicit `hyb` matrix per shell | ❌ no built-in form |

Any `IonModel` field named in `spec['priors']` is passed to the model, so a
scalar crystal-field parameter needs only a prior; `cf` itself goes in
`spec['fixed']`.

**Bath types.** The model accepts any list of filled and empty shells. The
dataset driver samples five topologies:

| bath | driver | validated against experiment |
|---|---|---|
| one ligand level (e_g, t₂g), O_h | default (`nbath=1`) | ✅ NiO (measured spectra), CoO (2p satellite); ⚠️ MnO, Fe₂O₃, FeTiO₃ run with published parameters; ❌ SrTiO₃ 2p satellite 4 eV too high; La₂CuO₄ parameters illustrative |
| filled ligand band, 2–4 shells (oxides, halides, chalcogenides, nitrides) | `bath_type='ligand'` with a ligand class, or `--band` | ✅ NiO charge-transfer RIXS; ⚠️ other ligands only through priors |
| two filled ligand groups (mixed-ligand, apical / in-plane) | `bath_type='two_ligand'` | ⚠️ exact checks only |
| filled σ-donor + empty π\* shell (back-bonding: CN, CO, bipyridine) | `bath_type='donor_acceptor'` | ✅ K₄[Fe(CN)₆]; ⚠️ K₃[Fe(CN)₆] features about 0.5–1 eV off (10Dq, Slater scaling); both with the published parameters, not the driver priors |
| band split at E_F (metals, intermetallics) | `bath_type='metal'` | ✅ Ni metal (filled shells); split band exact checks only |
| D₄ₕ hopping | `v_irrep` in the model | no driver prior yet |
| non-local screening (several metal sites) | — | ❌ out of scope (NiO 2p XPS shoulder) |

## 2. Model tiers

The validation shows which level of model each observable needs. The plan
uses three tiers, all built from the same θ.

| tier | model | observables | why |
|---|---|---|---|
| **A** | one ligand level, `max_holes=1` (dⁿ + dⁿ⁺¹L̲) | L-XAS (iso, LH, LV), 2p XPS | XAS and XPS are converged at this level for late-TM oxides; cheapest |
| **B** | general bath, mixed topologies (§2.1), ≤ 4 shells | A + L₃ RIXS | only a band reproduces the fluorescence-like charge-transfer RIXS (NiO spectrum D: 5.61 eV vs 5.60 eV measured; one level: none); the other topologies cover non-oxides |
| **C** | one ligand level, `max_holes=2` (+ dⁿ⁺²L̲²) | A (+ RIXS) | convergence check of tiers A and B on a subset |

What is known about convergence:

- **Second ligand hole:** for NiO it changes ⟨n_d⟩ by about 0.02 and leaves
  the spectra almost unchanged. Tier C on 1–5 % of the samples measures this
  for every ion, including the mid-shell ions, where it has not been checked.
- **Band vs one level:** the band leaves XAS and the d–d RIXS almost
  unchanged (NiO). It moves the charge-transfer RIXS and the XPS satellite
  (+5.7 → +6.2 eV for NiO).

### 2.1 General bath topologies (mixed datasets)

`default_spec(topologies='all')` (CLI: `--topologies all`) makes one mixed
dataset. Each sample draws a topology from `spec['bath_types']` (weights)
and, for the ligand topologies, a ligand class from `spec['ligands']`. Both
are stored as strings (`bath_type`, `ligand`). θ is padded with NaN to one
fixed parameter list (`dataset.theta_names(spec)`), so all topologies share
one array.

![bath topologies](figures/aim_16_bath_topologies.png)

*Figure 16 (`examples/aim_examples.py 16`): one Ni²⁺ parameter set in the
four topologies. Only the band gives the fluorescence-like charge-transfer
RIXS. The π\* and metal baths back-donate 0.15–0.25 electrons, which lowers
⟨n_d⟩ to 7.8–7.9. The XPS satellite structure differs between all four.*

| topology | shells (default) | truncation | extra θ (priors, eV) |
|---|---|---|---|
| `ligand` | 4 filled (one level if W < 0.05) | `max_holes=1` | `band_width` 2…7 (per ligand class below) |
| `two_ligand` | 2 + 2 filled | `max_holes=1` | `band_width`, `band_width2` 1…5; `ddelta2` −3…3 (Δ₂ − Δ); `v2_scale` 0.3…1 (V₂/V₁) |
| `donor_acceptor` | 3 filled + 1 empty | `max_holes=1`, `max_electrons=1`, `max_excitations=1` | `band_width` 1…4; `delta_acc` 1…6 = E(dⁿ⁻¹π̄) − E(dⁿ); `v_acc` 0.5…2.5 (t₂g π hopping); `r_acc_eg` 0…0.5 |
| `metal` | 2 filled + 2 empty | as `donor_acceptor` | `band_width` 2…8; `fermi_frac` 0.3…0.9; overrides `delta` −3…3, `U_dd` 1…6, `v_eg` 0.8…2.5, `ten_dq` 0…0.6, `ten_dq_bath` 0 |

Ligand classes (`dataset.DEFAULT_LIGANDS`, for `ligand` and `two_ligand`):

| class | Δ shift (eV) | band width (eV) | weight |
|---|---|---|---|
| F | +2.0 | 1.5…4 | 1 |
| O | 0 | 2…7 (default) | 2 |
| N | −0.5 | 2…7 | 0.5 |
| Cl | −1.0 | 2…5 | 1 |
| Br | −1.5 | 2…5 | 1 |
| I | −2.5 | 2…5 | 0.5 |
| S | −2.0 | 3…7 | 1 |
| Se | −2.5 | 3…7 | 0.5 |
| Te | −3.0 | 3…7 | 0.5 |

The shift is added to the ion's Δ prior, so iodides, selenides and
tellurides reach negative Δ for most ions. **These numbers are provisional.**
They encode the Zaanen–Sawatzky–Allen electronegativity trend
(F > O > N, Cl > Br > S > I, Se > Te), not fits; a per-ligand table from
verified sources is the first item of §10. Precedence: `priors` <
`ion_priors` < `bath_priors[type]` < ligand `priors`.

What the ligand class does and does not do:

- It acts **only through the priors** (Δ, band width). The model has no
  ligand spin–orbit coupling, which is large for I 5p, Te 5p and Se 4p, and
  no ligand-specific multiplets.
- A topology label is learnable only when its spectral signature is clear.
  The π\* and metal topologies change ⟨n_d⟩ and the satellites. A weakly
  coupled second ligand group (`v2_scale` → 0.3) is close to a single band,
  and its label will be ambiguous by construction.
- **Truncation:** `donor_acceptor` and `metal` keep TT-multiplets' three
  configurations (dⁿ, dⁿ⁺¹L̲, dⁿ⁻¹ē; `max_excitations=1`). Donation and
  back-donation therefore compete within one excitation, so tier C should
  check them on a subset.

New labels for mixed datasets:

- `h_bath`: holes in all filled shells (σ donation / covalency).
- `e_bath`: electrons in all empty shells (back-donation).
- `w_nm1`: weight of dⁿ⁻¹.

The exact checks are in `tests/test_aim.py` (`test_general_bath_*`):

- `ligand` with W = 0 is the single level.
- The second group sits at Δ + `ddelta2`.
- The acceptor sits at `delta_acc` and the donor at Δ (configuration
  averages at V = 0).
- The metal band is split at E_F with Σ V_k² = V².
- A mixed shard keeps one θ layout, and the sum rule holds on every sample.

## 3. Throughput and budget

`tools/benchmark_aim.py` times one sample on one core: XAS in three
polarisations, 2p XPS, and an 11-energy L₃ RIXS map, at one θ per ion.
`--band` runs tier B and `--mh1` runs tier A. Tiers A and B were timed
back to back under the same load: six samples in parallel on a 14-core
laptop already busy with other work. So absolute times are pessimistic, but
the two tiers are comparable. The tier-C column is the cost ratio from an
earlier, more heavily loaded run of both truncations; ratios below 1 are
timing noise.

| ion | tier A: XAS + XPS | tier A + RIXS | tier B: band + RIXS | tier C / tier A (with RIXS) |
|---|---|---|---|---|
| Ti⁴⁺ | 0.4 s | 0.6 s | 1.9 s (10,860 core-hole states) | ×24.9 |
| Ti³⁺ | 4.0 s | 13.7 s | 16.6 s (29,070 core-hole states) | ×3.6 |
| V³⁺ | 14.4 s | 22.3 s | 97.8 s (51,120 core-hole states) | ×5.8 |
| V⁴⁺ | 3.8 s | 14.0 s | 16.6 s (29,070 core-hole states) | ×5.6 |
| Cr³⁺ | 10.6 s | 16.8 s | 67.6 s (61,740 core-hole states) | ×6.3 |
| Mn²⁺ | 11.9 s | 18.6 s | 72.0 s (30,060 core-hole states) | ×2.3 |
| Mn³⁺ | 19.8 s | 31.0 s | 131.8 s (51,912 core-hole states) | ×3.1 |
| Mn⁴⁺ | 9.7 s | 13.8 s | 73.5 s (61,740 core-hole states) | ×4.1 |
| Fe²⁺ | 3.2 s | 3.9 s | 99.3 s (11,520 core-hole states) | ×3.0 |
| Fe³⁺ | 9.0 s | 13.4 s | 55.0 s (30,060 core-hole states) | ×2.3 |
| Co²⁺ | 3.9 s | 4.0 s | 9.6 s (2,670 core-hole states) | ×1.9 |
| Co³⁺ | 3.3 s | 4.1 s | 53.4 s (11,520 core-hole states) | ×1.7 |
| Ni²⁺ | 2.4 s | 2.4 s | 2.3 s (300 core-hole states) | ×1.3 |
| Ni³⁺ | 3.4 s | 3.5 s | 9.4 s (2,670 core-hole states) | ×0.9 |
| Cu²⁺ | 0.5 s | 0.5 s | 0.9 s (6 core-hole states) | ×0.7 |
| Cu³⁺ | 2.0 s | 2.0 s | 2.0 s (300 core-hole states) | ×0.8 |
| **mean** | **6.4 s** | **10.3 s** | **44.4 s** | |

Where the cost comes from:

- It is set by the core-hole space. Tier A reaches up to 16 000 states for
  d²–d⁵. A 4-shell band multiplies the bath by four, and tier C reaches
  81 000 states (V³⁺).
- RIXS cost grows with the ground-state degeneracy, because each degenerate
  state is a separate Kramers–Heisenberg sum (Mn³⁺ has 10).
- Ions late in the series (Ni, Cu) and d⁰ ions cost a few seconds or less.

**Budget for 10⁵ samples per ion, 16 ions (1.6 × 10⁶ samples)**, from the
mean of the table:

| run | mean s/sample | core-hours | 64-core node | 14-core laptop |
|---|---|---|---|---|
| tier A, XAS + XPS | 6.4 | 2,840 | 1.8 days | 8 days |
| tier A + RIXS | 10.3 | 4,575 | 3.0 days | 14 days |
| tier B (band + RIXS) | 44.4 | 19,714 | 12.8 days | 59 days |

A tier-B run of 2 × 10⁴ samples per ion (3.2 × 10⁵ samples) costs a fifth of
the tier-B row. Mid-shell ions (V³⁺, Cr³⁺, Mn, Fe, Co³⁺) dominate every row;
Ni, Cu and Ti⁴⁺ together are 2–9 % of the cost.


**General-bath topologies (§2.1), with RIXS.** Timed the same way with
`--topology NAME` (one θ per ion, six in parallel, same laptop). The
`ligand` column is the tier-B band run above.

| ion | `ligand` (4-shell band) | `two_ligand` | `donor_acceptor` | `metal` |
|---|---|---|---|---|
| Ti⁴⁺ | 1.9 s | 2.5 s | 2.5 s | 3.5 s |
| Ti³⁺ | 16.6 s | 13.9 s | 18.4 s | 46.8 s |
| V³⁺ | 97.8 s | 54.4 s | 54.4 s | 61.0 s |
| V⁴⁺ | 16.6 s | 13.7 s | 18.1 s | 45.5 s |
| Cr³⁺ | 67.6 s | 40.5 s | 45.0 s | 52.7 s |
| Mn²⁺ | 72.0 s | 44.3 s | 61.0 s | 111.6 s |
| Mn³⁺ | 131.8 s | 91.0 s | 85.0 s | 143.4 s |
| Mn⁴⁺ | 73.5 s | 46.1 s | 41.8 s | 52.2 s |
| Fe²⁺ | 99.3 s | 56.5 s | 15.4 s | 242.2 s |
| Fe³⁺ | 55.0 s | 41.0 s | 45.5 s | 89.7 s |
| Co²⁺ | 9.6 s | 18.5 s | 15.8 s | 83.3 s |
| Co³⁺ | 53.4 s | 39.1 s | 11.7 s | 256.4 s |
| Ni²⁺ | 2.3 s | 1.5 s | 4.9 s | 22.5 s |
| Ni³⁺ | 9.4 s | 11.5 s | 10.1 s | 58.6 s |
| Cu²⁺ | 0.9 s | 0.6 s | 2.5 s | 8.8 s |
| Cu³⁺ | 2.0 s | 1.4 s | 4.0 s | 11.1 s |
| **mean** | **44.4 s** | **29.8 s** | **27.3 s** | **80.6 s** |

- `two_ligand` and `donor_acceptor` have spaces of the same order as the
  4-shell band (`two_ligand` is identical in size). Their lower means come
  mostly from the one θ drawn per ion, so treat the three as equal until the
  pilot measures the spread.
- `metal` is the most expensive (Fe²⁺ and Co³⁺ about 250 s). Its small U
  and the band crossing E_F give many nearly degenerate low states, so more
  initial states are thermally populated and each is a separate RIXS sum.
- A mixed dataset with equal topology weights averages
  **45 s/sample**: 20,219 core-hours for 1.6 × 10⁶ samples,
  or 13.2 days on a 64-core node. Down-weighting `metal`
  (`spec['bath_types']`) is the cheapest way to cut that.
- This benchmark found an ARPACK stall in a metal Co³⁺ sample (a deflation
  window ending inside a 15-fold level). It is fixed: the iteration count
  is capped and the converged lowest pairs are kept; a regression test
  covers it.

The θ-dependence of the cost (10Dq across a spin crossover, large V) is not
in these single-θ numbers. The pilot (§9) measures the distribution.

**Storage.** A compressed `.npz` sample takes about 31 kB with one ligand
level and 40 kB with the band. This includes XAS ×3 on 331 points, XPS on
341, RIXS 11 × 251, and the XAS and XPS stick lists padded to 4 000. So 10⁶
samples need 30–40 GB. Dropping the stick lists (`sticks=False`) saves space,
but then the XAS and XPS broadening cannot be changed afterwards.

The proposal's delivery format is Zarr/HDF5 served through Tiled, with θ,
labels and every spectrum on one shared leading axis. The shards already
have that layout (row i of `theta` ↔ row i of every array), so the export is
a conversion step, not a new driver (§10). h5py and zarr are not
dependencies yet.

**Parallelism.** Use one worker per physical core, with single-threaded BLAS
(the driver sets `OMP_NUM_THREADS=1`).

- **One node:** `generate` with `n_workers` = the number of cores.
- **Several nodes:** give each node its own output directory and its own
  `spec['seed']`. θ is a pure function of `(seed, index)`, so every sample
  stays reproducible, and the directories concatenate. Never reuse a seed
  across nodes.
- **Resuming:** rerun the same command. Finished shards are skipped, and
  failures are recorded per sample (`ok`, `errors`) instead of aborting the
  run.

## 4. Recommended workflow

```bash
# 1. write the spec, edit it (ions, priors, grids, tier), keep it under version control
python -m xas_rixs.dataset --out runs/tierA --n 0 --write-spec
python -m xas_rixs.dataset --out runs/tierB --n 0 --write-spec --rixs --topologies all

# 2. pilot (section 9), then production; rerun the same line to resume
python -m xas_rixs.dataset --out runs/tierA --n 1600000 --spec runs/tierA/spec.json --workers 64
```

```python
from xas_rixs import dataset as ds

spec = ds.default_spec(rixs=True, topologies='all')      # tier B: mixed general baths
spec['seed'] = 101                                        # one seed per node / run
spec['fixed']['reference'] = 'peak'                       # see 6.2
spec['observables']['rixs_L3']['gamma_c'] = 0.3           # fixed at generation, see 6.3
ds.generate(spec, n=20000, out_dir='runs/tierB_node01', n_workers=64)   # under __main__
```

What every sample stores (`load_dataset`):

| key | shape | content |
|---|---|---|
| `theta`, `theta_names` | (n, p) | sampled parameters plus `valence`; `atom` separately |
| `xas_L` | (n, 3, 331) | isotropic, LH, LV on −8…25 eV (`reference` axis) |
| `xps_2p` | (n, 341) | −6…28 eV binding energy relative to the main line |
| `rixs_L3` | (n, 11, 251) | incident −2…8 eV × loss −0.5…12 eV (tier B) |
| `xas_L_sticks`, `xps_2p_sticks` | (n, 4000, 2) | poles (energy, weight), NaN-padded |
| `labels`, `label_names` | (n, 14) | n_d, w_n / w_n1 / w_n2, S_total, S, L2, LS, n_eg, n_t2g, gap, gs_degeneracy, delta_eff, U_eff |
| `xas_sum_iso`, `dim_n`, `seconds` | (n,) | sum-rule check, core-hole dimension, cost |
| `ok`, `errors` | (n,) | failures are recorded, not fatal |

**Provenance** (in each shard's `spec` and in the run directory): the full
spec, the package version and git commit, the EDRIXS commit, and the machine.
Record the git commit next to every run; the driver does not do this yet.

**Per-sample quality checks** (cheap, run after each shard):

- **Sum rule:** `xas_sum_iso` = (10 − n_d)/3. It holds to 1e-10 in the
  truncated model, so a deviation larger than 1e-6 flags a solver problem.
- **Failures:** `ok == False` rows, and finite spectra everywhere.
- **Truncation:** `gap` and `gs_degeneracy` must make sense. A degeneracy
  that differs from the ion's term flags an ARPACK miss, which deflation
  prevents.

## 5. Priors

The defaults are in `dataset.DEFAULT_PRIORS` and `DEFAULT_ION_PRIORS`; the
full table is in [aim_dataset.md](aim_dataset.md#3-default-priors). All are
uniform and independent, in eV.

| parameter | default | campaign note |
|---|---|---|
| `delta` (averaged Δ) | −2 … 9; −4 … 3 for Cu³⁺, Fe⁴⁺, Co⁴⁺; −3 … 4 for Ni³⁺ | the EDRIXS convention; the label `delta_eff` is the lowest-state gap |
| `U_dd` | 4 … 9 | |
| `dQ` = Q − U | 0.5 … 2.5 | |
| `v_eg` | 1.2 … 3.5; 2.5 … 4.5 for Ti⁴⁺, V⁵⁺ | |
| `r_t2g` = V_t2g / V_eg | 0.45 … 0.65 | |
| `ten_dq` | 0.2 … 1.8; 1.0 … 2.5 for Ti⁴⁺, V⁵⁺ | the impurity-model (ionic) 10Dq, smaller than a single-ion fit value; lowered from 0.3 so that CoO and FeTiO₃ (0.25) are inside |
| `ten_dq_bath` | 0 … 2 | |
| `scale` (κ_dd = κ_pd) | 0.6 … 1.0 | |
| `band_width` (tier B) | 2 … 7 | provisional: NiO needs 4–6 eV for its charge-transfer RIXS; no published per-ion values were used; per ligand class in §2.1 |
| topology and ligand class | §2.1 | weights `bath_types`, `ligands`; topology-specific θ (`ddelta2`, `delta_acc`, `fermi_frac`, …) are listed there |
| `temperature` | 300 K, fixed | |

**Against the proposal's prior table:**

| proposal | this plan | why |
|---|---|---|
| Δ −3 … 9 eV | −2 … 9 (ion-specific lower bounds down to −4) | same span; negative-Δ ions get their own box |
| U_dd 4 … 9 eV | 4 … 9 | same |
| U_core / U_dd 1.1 … 1.4 | Q − U = `dQ` 0.5 … 2.5, i.e. Q/U 1.06 … 1.63 | every published set has Q − U ≈ 1–2 eV; sampling the ratio instead is a one-line change |
| U_1s / U_2p sampled | equal (one `U_dc`) | needs the per-edge override (§10) |
| V_eg 1.5 … 3.5 eV, V_t2g ≈ V_eg/2 | 1.2 … 3.5, `r_t2g` 0.45 … 0.65 | NiO, CoO and FeTiO₃ fits use V_t2g/V_eg = 0.5–0.59 |
| 10Dq 0 … 3.5 (O_h), 0 … 1.5 (T_d) | 0.2 … 1.8 | the impurity-model 10Dq is the ionic part; covalency adds the rest |
| κ 0.6 … 1.0 | 0.6 … 1.0, one `scale` for κ_dd and κ_pd | splitting them is a prior change |
| ζ scaled 0.9 … 1.1 | fixed at 1 | add `scale_soc_v`, `scale_soc_c` priors if wanted |
| H_ex 0 … 0.1 eV, T 10 … 300 K | paramagnetic, 300 K | `temperature` can be a prior; `ext_B` is a vector and is not sampled |
| Sobol / Latin hypercube | independent draws from `(seed, index)` | reproducible per sample; quasi-random designs are in §10 |
| Γ ± 30 %, stored as sticks | XAS/XPS sticks stored; RIXS Γ_c fixed per run | §6.3 |

**Literature coverage.** All nine published oxide sets used in the
validation lie inside the default box: NiO (×2), CoO, Fe₂O₃, FeTiO₃, MnO,
SrTiO₃ (×2) and La₂CuO₄. Before the 10Dq change, CoO and FeTiO₃ fell just
outside. The cyanide and Ni-metal sets are outside by design: different
chemistry, and baths that are not in the driver.

**Choices to make before production:**

- **Δ–U regimes.** Uniform Δ and U give about equal weight to the
  Mott–Hubbard (Δ > U), charge-transfer (0 < Δ < U) and negative-Δ regimes
  for the late ions. Reweight if the target materials are mostly
  charge-transfer oxides.
- **Oxidation-state correlation.** Δ falls and V rises with oxidation state.
  Independent priors waste samples on unphysical corners (Mn²⁺ with Δ = −2,
  for example). A per-ion Δ prior (`ion_priors`) is the simplest fix.
- **D₄ₕ.** There is no default tetragonal prior. Cuprates and Jahn–Teller
  ions need `v_irrep` and a tetragonal crystal field; see the single-ion
  plan for the crystal-field bounds.

## 6. Physics points to settle before generating data

### 6.1 Which Δ is sampled

`delta` is the configuration-averaged E(dⁿ⁺¹L̲) − E(dⁿ), the EDRIXS
convention. Literature values defined as lowest-state gaps must be converted
before they are used as prior bounds ([delta_convention.pdf](delta_convention.pdf)).
Both values are stored (`delta` in θ, `delta_eff` in the labels). With a
band, `delta_eff` is measured to the band top, so it is smaller than the
single-level value (NiO: 3.64 vs 5.40 eV).

### 6.2 Energy reference

The default `reference='peak'` puts each spectrum's strongest peak at zero.
That removes the chemical shift between ions, and also between samples of
one ion: in the impurity model the raw energies move with Δ, U and Q. For a
dataset meant for absolute energies, use `reference='raw'`, store
`centroid_raw`, and widen the grids. This mirrors §4.2 of the single-ion
plan, but matters more here.

### 6.3 Widths fixed at generation

The RIXS core-hole width sits in the Kramers–Heisenberg denominator, so it
cannot be changed after generation; sample it in θ if it matters. XAS and
XPS can be re-broadened from the stored sticks. The XPS 2p₁/₂ line is
broader than 2p₃/₂ (Coster–Kronig); use breakpoints in `gamma_c`.

### 6.4 Truncation and solver settings

`max_holes=1` is the production setting, and tier C measures its error.
The Krylov sizes `n_kryl = n_kryl_f = 200` reproduce 400-step spectra to
≤ 4 × 10⁻⁵ (Fe³⁺, Mn³⁺); spot-check 1 % of the samples at 400 during the
pilot.

### 6.5 What the model cannot do

These limits should be stated with the dataset:

- **Non-local screening:** the split main line in NiO 2p XPS.
- **4-shell discretisation:** charge-transfer emission and the XPS tail come
  in steps of about W/4.
- **d⁰ ions with one ligand level:** the satellite is overestimated (SrTiO₃).
  Tier B moves it towards experiment; this has not been tested.
- **Ligand identity:** a ligand class only changes priors. Ligand
  spin–orbit coupling (I, Te, Se) and ligand multiplets are absent.
- **Magnetism:** the driver samples paramagnetic models. Ordered magnets need
  an exchange field (`ext_B`), as in the single-ion plan.

## 7. θ ↔ package fields

| campaign symbol | field | note |
|---|---|---|
| Δ | `delta` | averaged (EDRIXS); per-shell `delta` for explicit baths |
| U_dd | `U_dd` | |
| Q = U_pd | `U_dc` (driver: `U_dd + dQ`) | |
| V_eg, V_t2g | `v_eg`, `v_t2g` (driver: `r_t2g · v_eg`) | D₄ₕ: `v_irrep` |
| 10Dq, 10Dq_L (= 2T_pp) | `ten_dq`, `ten_dq_bath` | |
| W (ligand or metal band) | driver `band_width`; model `bath=band_shells(-W/2, W/2, n, ...)` | Σ V_k² = V², centroid fixed |
| Δ₂ − Δ, V₂/V₁, W₂ (second ligand) | `ddelta2`, `v2_scale`, `band_width2` | `two_ligand` |
| Δ_MLCT, V_π, V_σ/V_π (acceptor) | `delta_acc`, `v_acc`, `r_acc_eg` | `donor_acceptor`; empty shell `delta` |
| E_F position in the band | `fermi_frac` | `metal`; `band_shells(..., fermi=0)` |
| topology, ligand class | `bath_type`, `ligand` (strings) | stored next to θ |
| κ_dd, κ_pd | `scale_dd`, `scale_dc` (driver: one `scale`) | |
| U_2p, U_1s (core-hole potential) | `U_dc` | one value for every edge today |
| Ds, Dt (D₄h) | `cf='tetragonal'`, `cf_d1`, `cf_d3` | EDRIXS parametrisation; converter shared with the single-ion plan |
| Dσ, Dτ (D₃d) | `cf_matrix` + per-shell `hyb` | no built-in form |
| H_ex | `ext_B`, `on_which='spin'` | not sampled by the driver |
| ζ3d, ζ2p | `scale_soc_v`, `scale_soc_c` | fixed at 1 by default |
| T | `temperature` | |
| Γ_c, Γ_f, σ | `gamma_c`, `gamma_f`, `gauss_fwhm` per observable | |
| truncation | `max_holes`, `max_electrons`, `max_excitations` | |
| geometry, polarisation | `pols`, `pol_in`, `pol_out`, `thin`, `thout` | EDRIXS conventions |

## 8. Mixed multiplets: incoherent mixtures

The proposal's "mixed multiplet" class is taken as **incoherent mixtures**,
S = Σᵢ wᵢ Sᵢ: mixed valence (Fe²⁺/Fe³⁺, Mn³⁺/Mn⁴⁺), several sites (T_d/O_h
inversion in spinels) and several elements. No coherent two-site cluster is
planned. Mixtures are post-processing on the single-ion and AIM libraries; no
new solver is needed. What the AIM library must provide for that:

- **Absolute energies.** A mixture is meaningless if each component has its
  strongest peak at zero. Components must be generated with
  `reference='raw'` (store `centroid_raw`), then placed with one documented
  convention: the element's tabulated edge energy, plus a sampled chemical
  shift between oxidation states (for example Fe³⁺ about 1–2 eV above Fe²⁺
  at the L₃ edge), stored as a mixture parameter. Runs made with the
  default `reference='peak'` cannot be mixed.
- **Common axes.** Components must share the energy grids. For RIXS the
  incident-energy grid must be absolute too, and wide enough to cover the
  shift between components; the default 11 × 251 L₃ map is not.
- **Same experiment.** Polarisation, geometry, Γ_c (fixed in RIXS) and the
  resolution must be the same in every component.
- **Mixture labels.** Weights wᵢ (Dirichlet over 2–3 components), the
  component sample indices, their θ and labels, and the shifts. The mixture's
  n_d and spin are weight-averaged labels, not ground-state quantities.
- **Same weights at every edge.** Because mixing is linear, the same wᵢ and
  components give the L and K spectra (and XPS) of one mixed sample.
- **AIM or single ion per component.** Mixing AIM components keeps the
  charge-transfer satellites; mixing single-ion components is cheaper but
  inherits their limits. Don't mix the two classes in one mixture.

Cost: a mixture costs only the sums once its components exist, so the
budget is set by the component library (§3).

## 9. Campaign phases and go / no-go checks

The proposal's AIM milestones are M5 (L edge: XAS, RIXS, XPS satellites,
XES; cost benchmark) and M6 (K edge with charge transfer; L and K fitted by
one θ). Where M5 stands today:

| M5 item | status |
|---|---|
| L-XAS, L-RIXS, 2p XPS with charge transfer | ✅ |
| NiO, MnO L edge and 2p XPS satellites | ✅ NiO against measured XAS, RIXS and XPS; CoO 2p satellite against published energies; ⚠️ MnO run with published parameters only, no measured comparison |
| CuO | ❌ not run; La₂CuO₄ only with illustrative parameters |
| L-XES | ❌ |
| cost benchmark | ✅ §3 (one θ per ion; the pilot measures the spread) |

Phases:

1. **Pilot:** 200 samples per ion and tier (3 200 per tier).
   - Go if: < 0.5 % failures; sum rule to 1e-6 on every sample; Krylov
     spot-check (1 %, `n_kryl=400`) ≤ 1e-3 relative on the broadened
     spectra; and the cost distribution per ion fits the budget.
   - Also look at the label distributions (n_d, w_n, S_total) for empty or
     unphysical regions of the prior.
2. **Tier C subset:** 1–5 % of the θ of tiers A and B, rerun with
   `max_holes=2`.
   - Report the change in ⟨n_d⟩ and the spectral distance per ion.
   - Go if the median spectral change is below the noise level the
     downstream model will see. Otherwise, use `max_holes=2` for the ions
     that fail.
3. **Production, tier A:** 10⁵ samples per ion (L-XAS + 2p XPS).
4. **Production, tier B:** 2 × 10⁴ samples per ion (with RIXS and the
   general baths).
   - Tier B is the expensive one. Its size should follow from the pilot's
     learning curves, not from this number.
5. **K edge (M6), only after validation:** compare the AIM K pre-edge and
   1s XPS with measured spectra of at least NiO and one Fe or Mn oxide,
   using the same θ as the L-edge validation. Go if the L-edge θ also
   describes the K-edge features; then add `edge='K'` observables to the
   tier-A spec (one extra solve per sample, cheap: 2 core orbitals instead
   of 6).
6. **Validation on measured spectra:** the digitised curves in
   `data/digitized/` serve as a held-out test.
   - NiO XAS, RIXS and XPS; the Fe cyanides and Ni metal fall outside the
     driver's priors.
   - An inference model trained on the dataset should recover parameters
     close to the published sets, and spectra close to the overlays in
     `aim_validation.md` §7–8.

## 10. Planned additions, in priority order

1. **Verified priors per ligand class and per topology.** Δ, V and W for
   fluorides, chlorides, bromides, iodides, sulfides, selenides and
   tellurides; MLCT energies of cyanide, carbonyl and bipyridine complexes;
   Δ and U of 3d intermetallics. These come from literature fits in the
   style of the single-ion priors report. They replace the provisional
   shifts of §2.1.
2. **Provenance in the shards:** package version, git commit and EDRIXS
   commit, written automatically.
3. **Zarr/HDF5 export** of the shards with the proposal's catalog layout
   (class / element / dⁿ / symmetry), ready to register in Tiled.
4. **Site-symmetry priors:** T_d (negative 10Dq, V_t2 > V_e), D₄h (`v_irrep`
   per irrep plus Ds/Dt with a tested converter), and a built-in D₃d form,
   each checked against an explicit matrix.
5. **Per-edge core-hole potential** (U_2p, U_1s, U_3p as separate fields),
   then the K-edge validation of §9.
6. **Correlated priors:** per-ion Δ falling with oxidation state, Q/U sampled
   as a ratio if preferred, and quasi-random (Sobol) designs per ion and
   symmetry.
7. **A `--start` index for multi-node runs:** one seed, disjoint index
   ranges.
8. **Ligand spin–orbit coupling** for the heavy ligands (I 5p, Te 5p,
   Se 4p). This is an `onsite` term on the ligand shells.
9. **XES drivers** (Lα, Kα, Kβ) from thermalised core-hole states, sharing θ;
   and the **K main edge** with a 4p shell (qualitative, as in the
   proposal).
10. **More than four bath shells:** a 128-bit Fock-state encoding, for a band
    together with π\*, and finer metallic bands.
11. **Non-local screening** (two-site cluster or DMFT bath) for NiO-type XPS:
    research, not campaign.
