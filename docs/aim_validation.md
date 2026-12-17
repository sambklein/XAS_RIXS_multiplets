# Validation of the Anderson impurity model

This document covers what was checked, against what, and where the model
falls short. The figures are made by `python examples/aim_examples.py all`
(numbers in `output/aim/metrics.json`). The exact checks run as
`pytest tests/test_aim.py`. Nothing below is fitted: every parameter set is
taken from the cited source, and values the source did not give are marked
*illustrative*.

## 1. Exact checks (`tests/test_aim.py`, 20 tests)

| check | result |
|---|---|
| Configuration-averaged energies: E(dⁿ⁺¹L̲)−E(dⁿ) = Δ, E(dⁿ⁺²L̲²)−E(dⁿ⁺¹L̲) = Δ+U, XAS intermediate E(c̲dⁿ⁺²L̲)−E(c̲dⁿ⁺¹) = Δ+U−Q, XPS final E(c̲dⁿ⁺¹L̲)−E(c̲dⁿ) = Δ−Q (Ni²⁺, Cu²⁺, Fe³⁺, Ti⁴⁺) | to 1e-9 eV |
| Levels identical to edrixs `CT_imp_bath` / `CT_imp_bath_core_hole` | to 1e-9 eV |
| V = 0 impurity model == single-ion model, XAS and XPS (Ni²⁺, Fe³⁺, Cu²⁺) | 1e-11 (1e-10 when the XPS runs on Krylov poles) |
| Isotropic XAS weight = ⟨n_h⟩/3 in the *truncated* model (NiO, Cu²⁺, Ti⁴⁺, two-shell bath) | ≤ 1.5e-10 |
| XPS weight = 6 core electrons | ≤ 2e-14 |
| Explicit `bath=[...]`, per-shell `delta`, D₄ₕ `v_irrep` == `nbath=1` | 1e-10 |
| MLCT shell placed at its own `delta` | exact |
| Sparse ground state (deflated ARPACK) == dense, including every member of degenerate quartets (CoO) | 1e-9 eV |
| RIXS with sparse ground state + Krylov final states vs exact (NiO, CoO) | ≤ 1e-4 relative |
| Lanczos intermediate state == exact (XAS, RIXS) | 1e-9 |
| Labels: total spin S = 1 for NiO, impurity spin reduced by covalency, n_eg + n_t2g = n_d, Co³⁺ high/low spin | pass |
| Dataset: reproducible θ, shard round trip, stored == recomputed | pass |
| NiO with a 5 eV O 2p band (4 shells): CT peak of Magnuson spectrum D at 5.6 ± 0.3 eV, stronger than d–d; one ligand level has none; ⟨n_d⟩ change < 0.05 | pass |
| Every digitised curve in `data/digitized/` names its source with a DOI and loads | pass |
| Dataset `band_width`: 0 reproduces the single ligand level, > 0 builds 4 shells with Σ V_k² = V² | pass |
| General baths: all four topologies drawn; ligand-class Δ shifts respected; `ligand` with W = 0 == one level; `two_ligand` second band at −`ddelta2` with scaled V; `donor_acceptor` averages E(dⁿ⁻¹π)−E(dⁿ) = `delta_acc` and E(dⁿ⁺¹L̲)−E(dⁿ) = Δ; `metal` shells filled below E_F with Σ V_k² = V² | to 1e-9 eV |
| Mixed-topology shard: one θ layout, `bath_type` strings stored, covalency labels, XAS sum rule on every sample, reproducible draws | pass |
| ARPACK stall (window ending inside a 15-fold level, the metal Co³⁺ case): converged pairs kept, split multiplet completed, == dense | 1e-9 |

![numerics](figures/aim_8_numerics.png)

*(a) the V = 0 limit; (b) Krylov RIXS vs exact; (c) sum rules; (d) a
four-shell "metallic" bath (two filled and two empty shells around the
reference level) next to the single ligand shell.*

Two solver problems were found and fixed during validation:
* ARPACK returned 3 of the 4 states of a degenerate quartet. The sparse
  ground state now runs ARPACK with deflation until no partner is missing.
* The `'peak'` energy reference was only as accurate as its scan grid. It is
  now refined to round-off.

## 2. Literature parameter sets

| system | Δ | Δ_eff | U | Q | V_eg | V_t2g | 10Dq | 10Dq_L | source |
|---|---|---|---|---|---|---|---|---|---|
| NiO | 4.7 | 5.40 | 7.3 | 8.5 | 2.06 | 1.21 | 0.56 | 1.44 | Haverkort et al., PRB 85, 165113 (2012); also the EDRIXS AIM example |
| NiO | 4.4 | 5.90 | 6.5 | 7.8 | 2.1 | 1.2 | 0.45 | – | Ghiasi et al., PRB 100, 075146 (2019) |
| CoO | 4.1 | 5.21 | 6.8 | 8.6 | 2.0 | 1.2 | 0.25 | – | Ghiasi et al. (2019) |
| α-Fe₂O₃ | 3.7 | 5.94 | 6.4 | 8.4 | 2.5 | 1.3 | 0.5 | – | Ghiasi et al. (2019) |
| FeTiO₃ (Fe²⁺) | 3.5 | 4.58 | 6.4 | 8.0 | 2.1 | 1.3 | 0.25 | – | Ghiasi et al. (2019) |
| MnO | 8.0 | 9.19 | 5.5 | 7.2 | 1.92 | 1.15 | 0.67 | 1.06 | Haverkort et al. (2012) |
| SrTiO₃ | 6.0 | 4.10 | 6.0 | 8.0 | 4.03 | 2.35 | 1.79 | 1.98 | Haverkort et al. (2012) |
| SrTiO₃ | 3.0 | 2.21 | 4.5 | 5.4 | 4.01 | 2.33 | 1.97 | – | Hariki et al., PRB 106, 205138 (2022) (fitted to 1s HAXPES) |
| La₂CuO₄ | 2.3 | 2.91 | *8.0* | *9.0* | *2.5* | *1.25* | *1.0* | – | Δ: Tanaka et al., JPSJ 60, 3893 (1991); the rest illustrative |

All sets use 80 % of the Hartree–Fock Slater integrals. Haverkort's are
Wannier-derived and unscaled, so 80 % HF is an approximation for those two
rows. The temperature is 300 K, there is no exchange field, and the
symmetry is O_h.

**Δ convention.** Δ is the configuration-averaged
E(d^{n+1}L̲) − E(d^n) without multiplets, crystal field, spin-orbit coupling
or ligand splitting, i.e. edrixs's `Delta` (`CT_imp_bath`) and the convention
of the Quanty-based papers these sets come from (Haverkort 2012, Ghiasi
2019, Hariki 2022). It is **not** the gap between the lowest d^n and
d^{n+1}L̲ states. That gap, at zero hopping, is listed as Δ_eff
(`xas_rixs.charge_transfer_energies`). With edrixs's example_03 NiO inputs
(including its exchange field) it gives 5.479 eV, the same as edrixs's
`example_05_charge_transfer` (which adds T_pp = 1 eV to get 6.48 eV). For
NiO, the +0.7 eV split is about +1.2 eV from d⁸/d⁹ multiplets and −0.9 eV
from 10Dq_L, which lifts the top ligand level. For d⁰ SrTiO₃, Δ_eff < Δ
because the ligand splitting and the d¹ crystal field both lower the
lowest-state gap. A literature Δ quoted as a lowest-state gap (e.g. from
optical gaps or some cluster papers) must be converted before use with this
code; tests check the edrixs number. Full discussion with worked examples:
[delta_convention.md](delta_convention.md).

## 3. Comparison with experiment

### NiO L₂,₃ XAS

![NiO XAS](figures/aim_1_nio_xas.png)

| feature (relative to the L₃ peak) | single ion | impurity model | measured (Magnuson et al. 2002, ±0.3) |
|---|---|---|---|
| L₃ high-energy shoulder | +2.41 | **+1.62** | +1.8 |
| L₃ charge-transfer satellite | – | **+5.6 / +5.9** | +6.0 |
| L₂ doublet | +17.55 / +18.66 | **+17.44 / +18.29** | +17.2 / +18.4 |

The impurity model moves the shoulder and the L₂ doublet towards experiment
and produces the satellite, which the single ion lacks. ⟨n_d⟩ = 8.18; the
ground state is 82 % d⁸, 17.6 % d⁹L̲ and 0.4 % d¹⁰L̲², as in the
two-configuration analysis (82 / 18 %).

### NiO L₃ RIXS

![NiO RIXS](figures/aim_2_nio_rixs.png)

| | impurity model | measured |
|---|---|---|
| d–d | **1.01**, **1.72**, 2.58, **3.04** eV | 1.05–1.15 (³T₂), 1.6–1.8 (¹E, ³T₁), 2.75–3.0 (¹T₂, ³T₁) — RIXS, optical and IXS |
| charge transfer | 6.76, 7.78 eV; centroid 8.0 eV at the satellite resonance | 5.7, 8.2 eV (Magnuson et al. 2002) |

Hybridisation raises the first d–d excitation from 0.6 eV (single ion with
the bare 10Dq = 0.56) to 1.0 eV, which is the covalent part of the effective
10Dq. The model has no feature at the lower charge-transfer energy (5.7 eV).
One ligand level cannot represent the O 2p band width.

### 2p XPS

![NiO XPS](figures/aim_3_nio_xps.png)
![XPS gallery](figures/aim_5_xps_gallery.png)

| system | satellite − main, model | measured | satellite/main area, model | measured |
|---|---|---|---|---|
| NiO (Ghiasi set) | 5.5 | 6–7 (Ghiasi 2019) | 0.73 | – |
| CoO | 6.2 | 6.5–7.5 (Ghiasi 2019) | – | – |
| FeTiO₃ (Fe²⁺) | 7.9 | – (2p not verified) | – | – |
| α-Fe₂O₃ | 7.8 | – (2p not verified) | – | – |
| SrTiO₃ | **17.6** (weak) | **13.4** (Hariki 2022) | – | – |
| La₂CuO₄ (*illustrative* U, Q, V) | 6.9 | 8.75 (Vasquez 2001) | 0.71 | 0.41 |

The configuration-resolved NiO spectrum shows what the model should: a
well-screened (d⁹L̲-like) main line and a d⁸-like satellite.
* **Late transition-metal monoxides** come out about 0.5–1 eV below the
  measured satellite energy.
* **d⁰ fails.** For SrTiO₃, both published sets put the satellite near
  17.6 eV, not 13.4 eV. With V_eg ≈ 4 eV on all ten orbitals, a single
  ligand level gives a bonding–antibonding splitting of order
  √((Δ−Q)² + 4ΣV²). The published sets come from models with the full O 2p
  band (Haverkort) or non-local screening (Hariki), so they do not carry
  over to a one-level cluster.
* **Cuprate:** with unverified U, Q and V, the satellite is too low and too
  strong. Treat that panel as a demonstration only.

### Δ series and ground state

![Delta series](figures/aim_4_delta_series.png)
![ground-state map](figures/aim_7_ground_state_map.png)

As Δ decreases through zero the ground state changes from dⁿ-dominated to
dⁿ⁺¹L̲-dominated, the Zaanen–Sawatzky–Allen crossover. For NaCuO₂ (Cu³⁺,
Δ = −2.5, U = 8 from Nimkar et al. 1993; V illustrative) the model gives
58 % d⁹L̲, 35 % d⁸ and 7 % d¹⁰L̲². Published values are "dominated by
d⁹L̲" (Mizokawa et al. 1991) and 64 / 36 % (two-configuration CTM4XAS).

### L₂,₃ XAS of six oxides

![XAS gallery](figures/aim_6_xas_gallery.png)

| system | ⟨n_d⟩ | dⁿ / dⁿ⁺¹L̲ / dⁿ⁺²L̲² | S_total |
|---|---|---|---|
| SrTiO₃ | 0.65 | 0.45 / 0.45 / 0.10 | 0 |
| MnO | 5.10 | 0.90 / 0.09 / 0.002 | 5/2 |
| α-Fe₂O₃ | 5.27 | 0.75 / 0.24 / 0.01 | 5/2 |
| CoO | 7.19 | 0.82 / 0.18 / 0.01 | 3/2 |
| NiO | 8.18 | 0.82 / 0.18 / 0.004 | 1 |
| La₂CuO₄ | 9.25 | 0.75 / 0.25 | 1/2 |

Covalency is a small change for MnO and grows towards the late and
high-valent ions, as expected. For SrTiO₃ the "d⁰" ground state is more
than half d¹L̲ + d²L̲², the known strong covalency of Ti⁴⁺.

## 4. Benchmark

![benchmark](figures/aim_9_benchmark.png)

`tools/benchmark_aim.py` times one dataset sample: XAS in three
polarisations, 2p XPS, and an 11-energy L₃ RIXS map. It was run on one core
per sample, with six samples in parallel, on a machine already heavily loaded
by other work. Absolute times are therefore pessimistic, but the ratios hold.

| | `max_holes=1` (default) | `max_holes=2` |
|---|---|---|
| Cu²⁺, Ni²⁺, Ni³⁺, Co²⁺, Co³⁺, Fe²⁺, Cu³⁺, Ti⁴⁺ | 1–13 s | 1–22 s |
| Ti³⁺, V⁴⁺, V³⁺, Cr³⁺, Mn²⁺/³⁺/⁴⁺, Fe³⁺ | 30–90 s | 95–300 s |

The cost is set by the core-hole spaces of d¹–d⁵: up to 16 000 states with
one ligand hole and 81 000 with two. For NiO the second ligand hole changes
⟨n_d⟩ by 0.025 and leaves the spectra almost unchanged. At these defaults
10⁵ samples of the mid-shell ions cost about 1–2 CPU-months with RIXS. Without
RIXS it is roughly half that.

## 5. Multi-shell bath against experiment: σ donation + π back-bonding

![cyanides](figures/aim_10_cyanides.png)

Low-spin ferro- and ferricyanide are the standard test of a model with both
ligand-to-metal (LMCT) and metal-to-ligand (MLCT) charge transfer. CN⁻ is a
σ donor (a filled shell that hops into e_g) and a π acceptor (an empty π*
shell that hops into t₂g). Hocking *et al.*, JACS **128**, 10442 (2006),
https://doi.org/10.1021/ja061802i, fitted both Fe L₂,₃ spectra with a
three-configuration model (d^{N−1}L̄, d^N, d^{N+1}L̲) in TT-multiplets. Here
the same physics is two bath shells, `bath=[σ (filled), π* (empty)]`,
restricted to the same three configurations (`max_excitations=1`). The
model uses the paper's parameters unchanged, 80 % Hartree–Fock Slater
integrals and its broadening (Lorentzian 0.2/0.4 eV, Gaussian 0.2 eV).
`examples/aim_examples.py 10` makes the figure.

**Translating the parameters.** TT-multiplets sets the ground- and
final-state configuration energies independently. The model therefore
takes, per shell, a ground-state `delta` and a core-hole-state `delta_n`
(new, see `xas_rixs.bath`). Without them the core-hole values follow from
U_dd and U_dc. The input decks in the supporting information (pp. S14–S15)
fix the convention. Configuration 1 is d^{N−1}L̄ (the MLCT one), 2 is d^N
and 3 is d^{N+1}L̲, and the projection deck sets `EG1 = 0`. So EG_k is the
average energy of configuration k measured from the MLCT configuration:

* MLCT (π*, empty shell): `delta = −EG2`, `delta_n = −EF2`
* LMCT (σ, filled shell): `delta = EG3 − EG2`, `delta_n = EF3 − EF2`

| | source | 10Dq | Δ_MLCT / Δ⁽ⁿ⁾_MLCT | Δ_LMCT / Δ⁽ⁿ⁾_LMCT | T π* (t₂g; e_g ground/final) | T σ (e_g; t₂g) |
|---|---|---|---|---|---|---|
| K₄Fe(CN)₆ | Table 3, fit b | 3.9 | −2.06 / −1.56 | −4.06 / −1.56 | 1.6; 0 / 1.0 | 1.9; 0 |
| K₃Fe(CN)₆ | SI Table S3 | 3.9 | −1.0 / −0.5 | −2.0 / −2.0 | 2.2; 0 / 0.9 | 2.1; 0.5 |

Both charge-transfer energies are negative as configuration averages: the
d^{N−1}L̄ and d^{N+1}L̲ averages lie below d^N. The ground state is still
mostly d^N because the large hoppings and the multiplet and crystal-field
energies favour the low-spin t₂g^6 (t₂g^5) state.

Two notes on the source:
- For Fe(III), main-text Table 3 prints EG3/EF3 = +1.0/+1.5, but SI Table
  S3 has −1.0/−1.5, with the same EG2/EF2 and the same hoppings within
  0.1–0.2 eV. Table 3's signs give a ferricyanide spectrum unlike
  experiment, so S3 is used.
- The paper's own wording ("positive Δ puts the MLCT state above d^N") uses
  Δ = −EG2. Reading Table 3 with that sign, i.e. EG_k = E(conf 1) −
  E(conf k), was my first attempt. It puts the ferrocyanide π* peak at
  +2.6 eV and 0.2 × e_g, far from experiment (right panel). The convention
  of the input decks reproduces the measurement. Translating a
  configuration-interaction parameter table needs the program's input
  files, not just the text.

**Results** (L₃ features relative to the e_g peak). Measured values come
from Hocking Table 1, Fig. 2 (read from the figure, ±0.3 eV), and Engel *et
al.*, JPCB **118**, 1555 (2014), https://doi.org/10.1021/jp411782y, for
aqueous ferrocyanide.

| | model | measured |
|---|---|---|
| K₄: π* back-bonding peak at L₃ | **+1.49 eV, 0.95 × e_g** | +1.5 (solid, figure) / +1.7 (aqueous); about as strong as e_g |
| K₄: same, without the π* shell | absent | — |
| K₄: L₂ main / L₂ π* | +12.3 / +13.9 eV | +12.4 / ≈ +14.2 |
| K₃: t₂g pre-peak | −5.2 eV | −4.1 eV |
| K₃: π* peak | +1.8 eV, 0.61 × e_g | +2.3 eV |
| K₃: L₂ main / L₂ π* | +12.2 / +15.1 eV | +12.6 / ≈ +16.0 |
| ground state, K₄ | 22 % d⁵L̄, 43 % d⁶, 35 % d⁷L̲ | not given (e_g 45 % metal, π* 19 % metal) |
| ground state, K₃ | 27 % d⁴L̄, 50 % d⁵, 23 % d⁶L̲ | not given (e_g 47 %, t₂g 60 %, π* 14 % metal) |

What this shows:
- **Ferrocyanide is reproduced with the published parameters, unadjusted.**
  The model gets the π* peak position (+1.49 vs +1.5 eV), its strength
  (comparable to e_g), and the matching L₂ π* feature. It appears only with
  the empty π* shell. With the σ shell alone the spectrum is a single e_g
  line, like the crystal-field-only model.
- **Ferricyanide is qualitatively right.** The model has the t₂g pre-peak,
  the e_g manifold and a π* peak that only the MLCT shell produces. But the
  pre-peak sits 1.1 eV too far below e_g and the π* peak is 0.5 eV low.
  These distances are mostly set by 10Dq and the multiplets, not the bath.
  The paper's extra "nephelauxetic 60 %" reduction, whose target the paper
  does not state, scales all Slater integrals to 60 %. That brings them to
  −4.6 and +2.4–2.5 eV, and leaves the ferrocyanide π* peak at +1.52 eV
  (0.75 × e_g).
- The ground states are strongly covalent: 35 % and 23 % d^{N+1}L̲. That
  matches the paper's e_g metal character of 45–47 %.

**Band discretisation.** `xas_rixs.band_shells(e_min, e_max, n, v_eg=…,
v_t2g=…, fermi=None, shape='semielliptic'|'flat')` splits a band into `n`
shells (or `n` filled + `n_empty` empty shells around a Fermi level). Each
shell sits at the centroid of its energy window, with hopping V√w_k, so
Σ V_k² = V² holds to 1e-7. One window is exactly the one-shell ligand model
(test `test_band_shells_discretisation`). For NiO, a three-shell O 2p band
3 eV wide changes ⟨n_d⟩ by less than 0.02 and costs 780 initial states with
two ligand holes.

## 6. A band bath against experiment: ferromagnetic Ni metal

![Ni metal](figures/aim_11_ni_metal.png)

Ni metal is the classic metallic Anderson-impurity case. The 3d holes
fluctuate between d⁸, d⁹ and d¹⁰, giving the satellites at 4–6 eV in the 2p
XAS and photoemission and a strong XMCD. van der Laan *et al.*, PRB **46**,
9336 (1992), https://doi.org/10.1103/PhysRevB.46.9336, and van der Laan &
Thole, JPCM **4**, 4181 (1992), https://doi.org/10.1088/0953-8984/4/16/018,
use one bulk shell. Their parameters:

| quantity | value |
|---|---|
| basis states | d⁸, d⁹v, d¹⁰v² at 0, Δ − U, 2Δ − U |
| Δ | −0.75 eV |
| U | 1.5 eV |
| Q | 2.5 eV (XAS), 4.5 eV (XPS) |
| V(e_g), V(t₂g) | 1.6, 0.8 eV |
| molecular field gμ_BH | −0.5 eV, on the spin of d and band |
| Slater integrals | 80 % Hartree–Fock |
| ground state (their result) | 16 % d⁸, 49 % d⁹, 35 % d¹⁰ |

Their Δ is this package's Δ + U: they put d⁹v at Δ − U, and their XAS and
XPS separations are Δ − Q and Δ − U − Q. So here `delta = −0.75 − 1.5 =
−2.25` eV, and gμ_BH·S = 0.5 S is `ext_B = 0.25` (which couples to 2S).
Nothing is adjusted. `examples/aim_examples.py 11` makes the figure.

| | model (one bulk shell) | measured |
|---|---|---|
| L₃/(L₂+L₃) branching ratio | 0.718 | 0.72 (JPCM 4, 4181) |
| XMCD L₃/L₂ area ratio | −1.58 | −1.61 (JPCM 4, 4181) |
| L₃ XAS satellites | +4.6 and +6.2 eV (6 % of L₃ weight) | A at +6.3 eV; "satellite structure at 4–6 eV" (PRB 46) |
| XMCD satellite | ≈ +4.3 eV | B at +3.7 eV |
| L₃ − L₂ | 17.3 eV | 17.3 eV |
| 2p XPS satellite (Q = 4.5) | +5.3 to +7.8 eV | ≈ +5 eV (PRB 61, 12277), the "6 eV satellite" |
| 2p XPS pd⁸ satellite | none | weak, ≈ +14 eV (PRB 61, 12277) |
| ground state | 13 / 48 / 39 % d⁸/d⁹/d¹⁰ | 16 / 49 / 35 % (their calculation) |

The branching ratio, the XMCD ratio, the spin-orbit splitting and the XAS
and XPS satellite region all come out right. The small difference in the
ground state comes from the cubic (O_h) hopping. Two misses:
- The XMCD satellite is 0.6 eV high.
- There is no pd⁸ photoemission satellite at 14 eV. van der Laan, Dhesi &
  Dudzik, PRB **61**, 12277 (2000), https://doi.org/10.1103/PhysRevB.61.12277,
  show that it needs U ≈ 5 eV in the final state, which this U = 1.5 eV
  model cannot give.

**The multi-shell test: what the single bulk level stands for.** The 1992
papers state that "the spectra were not sensitive to the band width". With
`band_shells` the single shell becomes a filled band of four shells with
the same total hybridisation and width W (lower panels). There are two ways
to place it:
- **Centroid fixed at the old level.** W ≤ 2 eV barely matters: the
  satellite centroid moves 5.05 → 5.33 eV, the XMCD ratio −1.58 → −1.54,
  and d⁸/d⁹/d¹⁰ goes 13/48/39 → 9/44/47 %. That supports the papers'
  statement. At W = 4 eV the top of the band comes within 2 eV of the d
  level and the ground state moves to 3/29/68 %.
- **Top of the band fixed at the old level** (the Fermi-level picture). The
  ground state moves the other way (29/51/20 % at W = 4 eV), and the XMCD
  ratio grows to −2.04.

So the single bulk level is a narrow band. Once the band is wider than
about 2 eV, a parameter set fitted with one shell has to be refitted, and
Δ must be referenced to the right energy (centroid or band edge). This is
the kind of dependence the dataset priors must cover if they use the band
bath.

**Limit found here.** Fock states are 64-bit integers, so impurity + bath +
core must fit in 63 spin-orbitals. For a d impurity with a 2p core that is
four bath shells. Five shells now give a clear error instead of an integer
overflow (test `test_orbital_limit`).

## 7. Models on top of digitised spectra

The comparisons above use feature energies quoted in papers. Here the models
are plotted directly on measured spectra, digitised from the published
figures. The curves, their sources and DOIs, and how they were digitised are
in [`data/digitized/`](../data/digitized/README.md). Parameters are unchanged
from sections 5 and 6. Each spectrum gets one energy alignment and one
intensity scale, and the broadening is matched to the measured line widths.

![cyanide overlay](figures/aim_12_cyanide_overlay.png)

**Fe cyanides** (Hocking *et al.* 2006, Fig. 2), example 12:

* **K₄[Fe(CN)₆]:** with the π\* shell, the model reproduces the e_g peak,
  the π\* peak 1.5 eV above it, and both L₂ features to within about 0.2 eV.
  The measured π\* peak is about 20 % taller than in the model.
* **K₃[Fe(CN)₆]:** the spectrum is compressed. The t₂g pre-peak, the π\*
  peak and L₂ all come out 0.5–1 eV too low (section 5).

![Ni overlay](figures/aim_13_ni_overlay.png)

**Ni metal** (Chen *et al.* 1990, via van der Laan & Thole 1992; van der Laan
*et al.* 2000), example 13:

* **XAS:** the L₃ and L₂ widths and the 4–7 eV satellite region match once
  the edge step is removed.
* **XMCD:** L₃ and L₂ match. The broad measured shoulder B at +1 to +4 eV
  appears in the model only as a weak dip at 4.3 eV.
* **2p XPS** (Shirley background removed): the 5–8 eV satellite and the
  2p₁/₂ line match. The 2p₁/₂ satellite comes out about 2 eV too high, and
  the measured main line is asymmetric.

## 8. NiO: one ligand level against an O 2p band

A shareable write-up of this example, with its parameters and every
comparison, is [`docs/nio_demo.pdf`](nio_demo.pdf).

![NiO overlay](figures/aim_14_nio_overlay.png)

Example 14 compares three NiO models with the XAS and the seven RIXS spectra
(A–G) of Magnuson *et al.* (2002). All use the Haverkort set and the
experimental geometry (20° incidence, 90° scattering, π polarisation):

* the single ion (V = 0);
* the impurity model with one ligand level;
* the same Δ, U, Q and V with the ligand level spread into a semi-elliptic
  O 2p band of width W = 5 eV, split into 4 shells with Σ V_k² = V².

Results:

* **d–d losses:** both impurity models put the main loss at 1.0–1.2 eV. The
  single ion puts it at 0.6 eV.
* **Charge-transfer losses** (peak in the 3.6–11 eV window):

| spectrum | single ion | one ligand level | O 2p band, W = 5 eV | measured |
|---|---|---|---|---|
| D (856.5 eV) | none | 4.0 eV, weak (0.4 × d–d) | **5.61 eV** (1.3 × d–d) | 5.60 eV (2.3 × d–d) |
| E (859.3 eV) | none | 7.84 eV | 8.08 eV | 8.48 eV |

![NiO band](figures/aim_15_nio_band.png)

Example 15:

* **(a) How the CT peak moves with incident energy.** With one ligand
  level the peak stays at a fixed loss (Raman-like). With the band it
  follows a nearly constant emission energy of 850.4–851.2 eV
  (fluorescence-like), as the measured D and E spectra do (850.9 eV). The
  steps of about 1.2 eV are the shell spacing of the 4-shell discretisation.
* **(b) Band width.** At spectrum D, the CT peak appears only for W ≥ 3 eV
  and crosses the measured loss at W ≈ 5 eV. Two shapes (semi-elliptic and
  flat) give the same result. With only 2–3 shells the peak lands at
  5.9–6.5 eV. So W = 5 eV is chosen by this scan, not taken from a
  publication. ⟨n_d⟩ moves from 8.18 to 8.20, and the XAS and d–d spectra
  are almost unchanged.
* **(c) Ni 2p₃/₂ XPS** (Ghiasi set; HAXPES of Taguchi *et al.* 2008 from
  Ghiasi Fig. 1b): the measured satellite is at +7.3 eV. The models give
  +4.7 eV (single ion), +5.7 eV (one level) and +6.2 eV (band). The
  measured shoulder at +2.1 eV comes from non-local screening by
  neighbouring NiO₆ clusters (Ghiasi *et al.*; LDA+DMFT). It is outside any
  single-impurity model with a local bath. The 4-shell band instead
  broadens the main line on its high-binding-energy side.

Regression test: `test_nio_band_bath_fluorescence_like_ct`.

## 9. Open items

* **Multi-shell bath:**
  * Ferricyanide's t₂g pre-peak (10Dq and Slater scaling).
  * The pd⁸ satellite of Ni metal (needs a final-state U).
  * More than four bath shells needs a wider Fock-state encoding; a finer
    band would smooth the 1.2 eV steps of the NiO charge-transfer emission
    and the XPS main-line tail.
  * Non-local screening (several metal sites) for the NiO 2p XPS shoulder.
* Several sources could not be read in full (paywalled): Bocquet 1992/1996,
  Mizokawa 1991/1994, Okada & Kotani 1993, Ghijsen 1988, Ghiringhelli 2005.
  The parameters taken from secondary sources are marked as such above.
* Next physics steps: D₄ₕ cuprate and nickelate sets from a verified source,
  a two-level ligand band for d⁰/d¹ ions, and the K pre-edge with the bath.
