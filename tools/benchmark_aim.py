#!/usr/bin/env python
"""
Cost of one dataset sample of the impurity model, per 3d ion and truncation.

    OMP_NUM_THREADS=1 python tools/benchmark_aim.py [n_parallel] [--band | --mh1 | --topology NAME]

For every ion of ``xas_rixs.dataset.IONS_3D`` and ``max_holes`` in (1, 2)
one sample of ``default_spec(rixs=True)`` (L-edge XAS in three
polarisations, 2p XPS, an 11-energy L3 RIXS map) is timed on one core.
With ``--band`` the ligand level is replaced by a 4-shell O 2p band
(``default_spec(band=True)``, max_holes=1 only); ``--mh1`` times only the
one-level ``max_holes=1`` tier (``benchmark_mh1.json``); ``--topology NAME``
times one general-bath topology (``benchmark_<NAME>.json``).  Writes
``output/aim/benchmark.json`` (``benchmark_band.json``).  Timings depend on the machine and its
load; the dimensions do not.
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
OUT = Path(__file__).resolve().parents[1] / 'output' / 'aim' / 'benchmark.json'


def one(args):
    atom, val, mh, band = args[:4]
    topo = args[4] if len(args) > 4 else None
    warnings.filterwarnings('ignore')
    import numpy as np
    import xas_rixs as xr
    from xas_rixs import dataset as ds
    spec = ds.default_spec(ions=[(atom, val)], rixs=True, max_holes=mh, band=band,
                           topologies=None if topo is None else {topo: 1.0})
    theta = ds.draw_theta(spec, 0)
    t = {}
    t0 = time.time()
    m = ds.model_from_theta(theta, spec, 'L23')
    ion = xr.solve_ion(m, verbose=False)
    t['solve'] = time.time() - t0
    t0 = time.time()
    ob = spec['observables']
    for p in ob['xas_L']['pols']:
        xr.xas(ion, np.asarray(ob['xas_L']['omega']), pol=p)
    t['xas'] = time.time() - t0
    t0 = time.time()
    r = ob['rixs_L3']
    xr.rixs(ion, r['ominc'], np.asarray(r['eloss']), pol_in=r['pol_in'], gamma_f=0.08)
    t['rixs'] = time.time() - t0
    t0 = time.time()
    x = xr.xps(m, np.asarray(ob['xps_2p']['omega']))
    t['xps'] = time.time() - t0
    return dict(ion=f'{atom}{val}+', nd=ion.info['nd'], max_holes=mh, band=band, topology=topo,
                dim_i=ion.info['dim_i'], dim_n=ion.info['dim_n'], dim_xps=x.info['dim_n'],
                n_gs=int(len(ion.gs)), initial=ion.info['initial_solver'],
                method=ion.info['method'], total=sum(t.values()), **t)


if __name__ == '__main__':
    from xas_rixs.dataset import IONS_3D
    band = '--band' in sys.argv
    mh1 = '--mh1' in sys.argv
    topo = sys.argv[sys.argv.index('--topology') + 1] if '--topology' in sys.argv else None
    args = [a for a in sys.argv[1:] if a not in ('--band', '--mh1', '--topology', topo)]
    npar = int(args[0]) if args else 4
    jobs = ([(a, v, 1, True) for a, v in IONS_3D] if band else
            [(a, v, mh, False) for mh in ((1,) if mh1 else (1, 2)) for a, v in IONS_3D])
    if topo:
        jobs = [(a, v, 1, False, topo) for a, v in IONS_3D]
        OUT = OUT.with_name(f'benchmark_{topo}.json')
    elif band:
        OUT = OUT.with_name('benchmark_band.json')
    elif mh1:
        OUT = OUT.with_name('benchmark_mh1.json')
    rows = []
    with ProcessPoolExecutor(npar) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            print(f"{row['ion']:6s} max_holes={row['max_holes']}  dims {row['dim_i']:6d} "
                  f"{row['dim_n']:6d} {row['dim_xps']:6d}  {row['total']:7.1f} s "
                  f"(solve {row['solve']:.1f}, rixs {row['rixs']:.1f}, xps {row['xps']:.1f})",
                  flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
