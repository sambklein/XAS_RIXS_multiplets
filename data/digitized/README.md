# Digitised experimental spectra

These curves were digitised from published figures so that the models can be
plotted on top of measured spectra (`examples/aim_examples.py`, figures
12–15, and `docs/nio_demo.pdf`). They are **not** the original data: use them
only to check models, and cite the original papers, listed below, whenever you
use them. Each CSV file's header gives its source, figure, columns and notes.

| file | spectrum | source (figure) | original measurement |
|---|---|---|---|
| `magnuson2002_NiO_NiL23_XAS.csv` | NiO Ni L₂,₃ XAS | Magnuson, Butorin, Agui, Nordgren, *J. Phys.: Condens. Matter* **14**, 3669 (2002), [doi:10.1088/0953-8984/14/13/324](https://doi.org/10.1088/0953-8984/14/13/324), [arXiv:1201.0661](https://arxiv.org/abs/1201.0661) (Fig. 1, top) | same |
| `magnuson2002_NiO_RIXS_{A..H}.csv` | NiO Ni L₃/L₂ RIXS at eight excitation energies | same (Fig. 1, spectra A–H) | same |
| `ghiasi2019_NiO_Ni2p_XPS.csv` | NiO Ni 2p HAXPES | Ghiasi *et al.*, *Phys. Rev. B* **100**, 075146 (2019), [doi:10.1103/PhysRevB.100.075146](https://doi.org/10.1103/PhysRevB.100.075146), [arXiv:1812.06432](https://arxiv.org/abs/1812.06432) (Fig. 1b) | Taguchi *et al.*, *Phys. Rev. Lett.* **100**, 206401 (2008) |
| `hocking2006_K4FeCN6_FeL23_XAS.csv`, `hocking2006_K3FeCN6_FeL23_XAS.csv` | Fe L₂,₃ XAS of K₄[Fe(CN)₆] and K₃[Fe(CN)₆] | Hocking, Wasinger, de Groot, Hodgson, Hedman, Solomon, *J. Am. Chem. Soc.* **128**, 10442 (2006), [doi:10.1021/ja061802i](https://doi.org/10.1021/ja061802i) (Fig. 2) | same |
| `vanderlaan1992_Ni_L23_XAS.csv`, `vanderlaan1992_Ni_L23_XMCD.csv` | Ni metal L₂,₃ XAS and XMCD | van der Laan & Thole, *J. Phys.: Condens. Matter* **4**, 4181 (1992), [doi:10.1088/0953-8984/4/16/018](https://doi.org/10.1088/0953-8984/4/16/018) (Fig. 1 insets) | Chen, Sette, Ma, Modesti, *Phys. Rev. B* **42**, 7262 (1990) |
| `vanderlaan2000_Ni_2p_XPS.csv` | Ni metal 2p XPS | van der Laan, Dhesi, Dudzik, *Phys. Rev. B* **61**, 12277 (2000), [doi:10.1103/PhysRevB.61.12277](https://doi.org/10.1103/PhysRevB.61.12277) (Fig. 2) | same |

## How the curves were digitised

1. Each figure page was rendered at 600 dpi.
2. The energy axis was calibrated from at least two tick marks. Typical
   accuracy is ±0.05–0.1 eV, plus the original figure's own accuracy.
3. The curve was traced column by column, either by colour (Hocking) or as
   the top of the black curve or dots (all others). Labels, arrows and
   dashed guide lines were masked out, and the columns they covered were
   filled by linear interpolation.

Intensities are in arbitrary units (figure pixels). Backgrounds are left as
printed: the edge steps in XAS and the inelastic backgrounds in XPS are still
there. The examples remove them explicitly, with a 2:1 arctan step for XAS
and a Shirley background for XPS.

Known limitations:

- **Ni metal insets:** the tick labels are inconsistent (they would put L₃
  and L₂ 20.5 eV apart). Their energy scale instead comes from a two-point
  calibration: L₃ = 0 and L₂ = 17.3 eV.
- **Magnuson XAS:** these are the experimental dots, which sit just above the
  calculated curve in the original figure. The trace follows the upper
  envelope of the dots.
- **Magnuson RIXS F and G:** these traces are noisy, as in the original.
