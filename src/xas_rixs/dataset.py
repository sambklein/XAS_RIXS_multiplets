"""
Large-scale generation of labelled spectra: priors, one sample, sharded runs.

A **dataset spec** says which ions to cover, how to draw the Hamiltonian
parameters :math:`\\theta` (``priors``), which model fields are fixed, and
which observables to compute on which fixed grids.  :func:`simulate` turns
one :math:`\\theta` into a dict of arrays (spectra, sticks, labels);
:func:`generate` draws :math:`\\theta` reproducibly, runs :func:`simulate` in
worker processes and writes ``shard_#####.npz`` files that can be resumed and
read back with :func:`load_dataset`.

>>> spec = default_spec(ions=[('Ni', 2), ('Co', 2)])               # doctest: +SKIP
>>> generate(spec, n=1000, out_dir='data/aim_run1', n_workers=12)   # doctest: +SKIP
>>> data = load_dataset('data/aim_run1')                            # doctest: +SKIP

Parameters in ``priors``
------------------------
Each entry is ``('uniform', lo, hi)``, ``('loguniform', lo, hi)``,
``('choice', [..])`` or a constant.  Names are :class:`~xas_rixs.IonModel`
fields (``delta``, ``U_dd``, ``v_eg``, ``ten_dq``, ``scale_dd``, ...) plus
three derived ones:

``dQ``
    sets ``U_dc = U_dd + dQ`` (the core-hole potential is 1-2 eV above U in
    every published set);
``r_t2g``
    sets ``v_t2g = r_t2g * v_eg`` (0.5 in the Kotani school, ~0.58 for
    :math:`V_{t2g} = 2pd\\pi`, :math:`V_{eg} = -\\sqrt3 pd\\sigma` with
    :math:`pd\\pi/pd\\sigma \\approx -0.46`);
``scale``
    sets ``scale_dd = scale_dc``.

``ion_priors`` overrides entries per ``'Ni2'``-style key (e.g. the larger
hopping and 10Dq of Ti4+).

Observables
-----------
``'xas'``: ``edge``, ``omega`` (grid on the ``reference`` axis), ``pols``,
``gamma_c``, ``gauss_fwhm``.  ``'rixs'``: ``edge``, ``ominc``, ``eloss``,
``pol_in``, ``pol_out``, ``thin``, ``thout``, ``gamma_c``, ``gamma_f``,
``gauss_fwhm``.  ``'xps'``: ``edge``, ``omega``, ``gamma_c``, ``gauss_fwhm``.
Every observable is stored broadened on its grid; with ``sticks=True`` also
its pole list (padded to ``max_sticks``) so other broadenings can be applied
later.  The RIXS core-hole width cannot be changed afterwards (it sits in the
Kramers-Heisenberg denominator), so sample it if it matters.
"""

from __future__ import annotations

__all__ = ['default_spec', 'draw_theta', 'model_from_theta', 'simulate',
           'generate', 'load_dataset', 'DEFAULT_PRIORS', 'DEFAULT_ION_PRIORS',
           'LABEL_KEYS']

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np

#: default priors for one ligand shell (3d oxides / halides), eV.  Ranges
#: span the published impurity-model fits of 3d oxides (Delta from about -3
#: for Cu3+/Ni3+ to 9 for MnO; U 4-9; Q - U 0.5-2.5; V_eg 1.5-3.5; see
#: docs/aim_validation.md for the sources).
DEFAULT_PRIORS = {
    'delta': ('uniform', -2.0, 9.0),
    'U_dd': ('uniform', 4.0, 9.0),
    'dQ': ('uniform', 0.5, 2.5),
    'v_eg': ('uniform', 1.2, 3.5),
    'r_t2g': ('uniform', 0.45, 0.65),
    'ten_dq': ('uniform', 0.3, 1.8),
    'ten_dq_bath': ('uniform', 0.0, 2.0),
    'scale': ('uniform', 0.6, 1.0),
    'temperature': 300.0,
}

#: per-ion overrides (ions with large covalency or splitting)
DEFAULT_ION_PRIORS = {
    'Ti4': {'v_eg': ('uniform', 2.5, 4.5), 'ten_dq': ('uniform', 1.0, 2.5)},
    'V5': {'v_eg': ('uniform', 2.5, 4.5), 'ten_dq': ('uniform', 1.0, 2.5)},
    'Cu3': {'delta': ('uniform', -4.0, 3.0)},
    'Ni3': {'delta': ('uniform', -3.0, 4.0)},
    'Fe4': {'delta': ('uniform', -4.0, 3.0)},
    'Co4': {'delta': ('uniform', -4.0, 3.0)},
}

#: scalar ground-state labels stored for every sample
LABEL_KEYS = ('n_d', 'S_total', 'S', 'L2', 'LS', 'n_eg', 'n_t2g', 'gap',
              'gs_degeneracy', 'w_n', 'w_n1', 'w_n2', 'delta_eff', 'U_eff')

#: the 3d ions of a first campaign
IONS_3D = [('Ti', 4), ('Ti', 3), ('V', 3), ('V', 4), ('Cr', 3), ('Mn', 2), ('Mn', 3),
           ('Mn', 4), ('Fe', 2), ('Fe', 3), ('Co', 2), ('Co', 3), ('Ni', 2), ('Ni', 3),
           ('Cu', 2), ('Cu', 3)]


def default_spec(ions=None, rixs: bool = False, xps: bool = True,
                 max_holes: int = 1) -> dict:
    """A ready-to-run spec: L-edge XAS (iso, LH, LV), 2p XPS, optional L3 RIXS.

    ``max_holes=1`` (d^n + d^{n+1}L) keeps mid-shell ions at a few seconds per
    sample; 2 is closer to converged (see the benchmark in
    docs/aim_validation.md).
    """
    obs = {'xas_L': dict(kind='xas', edge='L23', omega=np.linspace(-8, 25, 331).tolist(),
                         pols=['isotropic', 'LH', 'LV'], gamma_c=0.3, gauss_fwhm=0.3,
                         thin=np.radians(30))}
    if xps:
        obs['xps_2p'] = dict(kind='xps', edge='L23', omega=np.linspace(-6, 28, 341).tolist(),
                             gamma_c=0.4, gauss_fwhm=0.5)
    if rixs:
        obs['rixs_L3'] = dict(kind='rixs', edge='L23', ominc=np.linspace(-2, 8, 11).tolist(),
                              eloss=np.linspace(-0.5, 12, 251).tolist(), pol_in='LV',
                              pol_out='unpolarized', thin=np.radians(20),
                              thout=np.radians(110), gamma_c=0.3, gamma_f=0.08,
                              gauss_fwhm=0.08)
    return dict(ions=[list(i) for i in (ions or IONS_3D)], priors=dict(DEFAULT_PRIORS),
                ion_priors={k: dict(v) for k, v in DEFAULT_ION_PRIORS.items()},
                fixed=dict(nbath=1, max_holes=max_holes, reference='peak',
                           n_kryl=200, n_kryl_f=200),
                observables=obs, sticks=True, max_sticks=4000, seed=0)


# ----------------------------------------------------------------------------
# sampling
# ----------------------------------------------------------------------------

def _draw(rng, spec_entry):
    if not isinstance(spec_entry, (tuple, list)):
        return spec_entry
    kind = spec_entry[0]
    if kind == 'uniform':
        return float(rng.uniform(spec_entry[1], spec_entry[2]))
    if kind == 'loguniform':
        return float(np.exp(rng.uniform(np.log(spec_entry[1]), np.log(spec_entry[2]))))
    if kind == 'choice':
        opts = spec_entry[1]
        return opts[int(rng.integers(len(opts)))]
    raise ValueError(f"unknown prior {spec_entry!r}")


def draw_theta(spec: dict, index: int) -> dict:
    """Parameters of sample ``index`` (reproducible: seeded by spec seed + index)."""
    rng = np.random.default_rng([int(spec.get('seed', 0)), int(index)])
    atom, val = spec['ions'][int(rng.integers(len(spec['ions'])))]
    pri = dict(spec['priors'])
    pri.update(spec.get('ion_priors', {}).get(f'{atom}{val}', {}))
    theta = {name: _draw(rng, entry) for name, entry in sorted(pri.items())}
    theta.update(atom=atom, valence=int(val))
    return theta


def model_from_theta(theta: dict, spec: dict, edge: str):
    """The :class:`~xas_rixs.IonModel` of one sample at one edge."""
    from .model import IonModel
    kw = dict(spec.get('fixed', {}))
    th = dict(theta)
    if 'dQ' in th:
        th['U_dc'] = th['U_dd'] + th.pop('dQ')
    if 'r_t2g' in th:
        th['v_t2g'] = th['v_eg'] * th.pop('r_t2g')
    if 'scale' in th:
        th['scale_dd'] = th['scale_dc'] = th.pop('scale')
    kw.update(th)
    kw['edge'] = edge
    return IonModel(**kw)


# ----------------------------------------------------------------------------
# one sample
# ----------------------------------------------------------------------------

def _pad(poles: np.ndarray, n: int) -> np.ndarray:
    out = np.full((n, poles.shape[1]), np.nan)
    if len(poles) > n:      # keep the strongest, in energy order
        keep = np.sort(np.argsort(poles[:, 1])[::-1][:n])
        poles = poles[keep]
    out[:len(poles)] = poles
    return out


def _labels(ion) -> dict:
    from .labels import charge_transfer_energies, ground_state_labels
    lab = ground_state_labels(ion)
    ct = charge_transfer_energies(ion.model)
    lab['delta_eff'], lab['U_eff'] = ct['delta_eff'], ct['U_eff']
    n = lab['n_nominal']
    out = {k: lab.get(k) for k in LABEL_KEYS if k in lab}
    out['w_n'] = lab['config'].get(n, 0.0)
    out['w_n1'] = lab['config'].get(n + 1, 0.0)
    out['w_n2'] = lab['config'].get(n + 2, 0.0)
    return {k: (np.nan if v is None else float(v)) for k, v in out.items()}


def simulate(theta: dict, spec: dict) -> dict:
    """Every observable and label of one parameter set, as numpy arrays."""
    from .solver import solve_ion
    from .spectra import rixs, xas
    from .xps import xps
    out = {}
    solved = {}
    t0 = time.time()
    for name, ob in spec['observables'].items():
        edge = ob.get('edge', 'L23')
        kind = ob['kind']
        if kind in ('xas', 'rixs'):
            if edge not in solved:
                solved[edge] = solve_ion(model_from_theta(theta, spec, edge), verbose=False)
            ion = solved[edge]
        if kind == 'xas':
            om = np.asarray(ob['omega'])
            specs = []
            for pol in ob.get('pols', ['isotropic']):
                r = xas(ion, om, pol=pol, thin=ob.get('thin', np.pi / 2),
                        gamma_c=ob.get('gamma_c'), gauss_fwhm=ob.get('gauss_fwhm', 0.0))
                specs.append(r.intensity)
                if spec.get('sticks') and pol == 'isotropic':
                    out[f'{name}_sticks'] = _pad(r.poles, spec.get('max_sticks', 4000))
            out[name] = np.array(specs)
        elif kind == 'rixs':
            r = rixs(ion, ob['ominc'], np.asarray(ob['eloss']), pol_in=ob.get('pol_in', 'LH'),
                     pol_out=ob.get('pol_out', 'unpolarized'),
                     thin=ob.get('thin', np.radians(75)), thout=ob.get('thout', np.radians(75)),
                     gamma_c=ob.get('gamma_c'), gamma_f=ob.get('gamma_f', 0.05),
                     gauss_fwhm=ob.get('gauss_fwhm', 0.0))
            out[name] = r.intensity
        elif kind == 'xps':
            r = xps(model_from_theta(theta, spec, edge), np.asarray(ob['omega']),
                    gamma_c=ob.get('gamma_c'), gauss_fwhm=ob.get('gauss_fwhm', 0.0))
            out[name] = r.intensity
            if spec.get('sticks'):
                out[f'{name}_sticks'] = _pad(r.poles, spec.get('max_sticks', 4000))
        else:
            raise ValueError(f"unknown observable kind {kind!r}")
    if solved:
        ion = next(iter(solved.values()))
        out['labels'] = _labels(ion)
        out['xas_sum_iso'] = ion.info['xas_sum_iso']
        out['dim_n'] = ion.info['dim_n']
    out['seconds'] = time.time() - t0
    return out


# ----------------------------------------------------------------------------
# sharded generation
# ----------------------------------------------------------------------------

def _worker_init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')


def _run_one(args):
    index, spec = args
    theta = draw_theta(spec, index)
    try:
        return index, theta, simulate(theta, spec), None
    except Exception:                                   # recorded, not fatal
        return index, theta, None, traceback.format_exc(limit=3)


def _theta_vector(theta: dict, names: list) -> np.ndarray:
    return np.array([float(theta[n]) if isinstance(theta.get(n), (int, float)) else np.nan
                     for n in names])


def _write_shard(path: str, spec: dict, results: list):
    results = sorted(results, key=lambda r: r[0])
    names = sorted(k for k in results[0][1] if k not in ('atom',))
    names = [n for n in names if n != 'valence'] + ['valence']
    ok = [r for r in results if r[2] is not None]
    arrays = dict(index=np.array([r[0] for r in results]),
                  atom=np.array([r[1]['atom'] for r in results]),
                  theta=np.array([_theta_vector(r[1], names) for r in results]),
                  theta_names=np.array(names),
                  ok=np.array([r[2] is not None for r in results]),
                  errors=np.array([r[3] or '' for r in results]))
    if ok:
        template = ok[0][2]
        for key, val in template.items():
            if key == 'labels':
                lk = list(val)
                arrays['label_names'] = np.array(lk)
                arrays['labels'] = np.array([[r[2]['labels'].get(k, np.nan) if r[2] else np.nan
                                              for k in lk] for r in results])
                continue
            shape = np.shape(val)
            stack = np.full((len(results),) + shape, np.nan)
            for n, r in enumerate(results):
                if r[2] is not None and np.shape(r[2][key]) == shape:
                    stack[n] = r[2][key]
            arrays[key] = stack.astype(np.float32) if stack.ndim > 1 else stack
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, spec=json.dumps(spec, default=float), **arrays)
    os.replace(tmp, path)


def generate(spec: dict, n: int, out_dir: str, n_workers: Optional[int] = None,
             shard_size: int = 200, verbose: bool = True) -> list:
    """Draw ``n`` samples and write them as resumable shards in ``out_dir``.

    A shard that already exists is skipped, so an interrupted run continues
    where it stopped.  Failures are recorded per sample (``ok``, ``errors``)
    instead of aborting the run.  Set ``n_workers`` to the number of physical
    cores; each worker runs single-threaded BLAS.
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'spec.json'), 'w') as fh:
        json.dump(spec, fh, indent=1, default=float)
    os.environ.setdefault('OMP_NUM_THREADS', '1')      # inherited by the workers
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    written = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
        for s0 in range(0, n, shard_size):
            path = os.path.join(out_dir, f'shard_{s0 // shard_size:05d}.npz')
            if os.path.exists(path):
                written.append(path)
                continue
            t = time.time()
            idx = range(s0, min(n, s0 + shard_size))
            results = list(pool.map(_run_one, [(i, spec) for i in idx], chunksize=1))
            _write_shard(path, spec, results)
            written.append(path)
            if verbose:
                nok = sum(r[2] is not None for r in results)
                print(f"  {os.path.basename(path)}: {nok}/{len(results)} ok, "
                      f"{time.time() - t:.0f} s")
    return written


def load_dataset(out_dir: str) -> dict:
    """Concatenate every shard of ``out_dir`` into one dict of arrays."""
    files = sorted(f for f in os.listdir(out_dir) if f.startswith('shard_') and
                   f.endswith('.npz') and '.tmp' not in f)
    if not files:
        raise FileNotFoundError(f"no shards in {out_dir}")
    parts = [dict(np.load(os.path.join(out_dir, f), allow_pickle=False)) for f in files]
    out = {}
    for key in parts[0]:
        if key in ('theta_names', 'label_names', 'spec'):
            out[key] = parts[0][key]
        else:
            out[key] = np.concatenate([p[key] for p in parts if key in p])
    out['spec'] = json.loads(str(out['spec']))
    return out


def main(argv=None) -> int:
    """``python -m xas_rixs.dataset --out DIR --n N [--spec spec.json] ...``"""
    import argparse
    ap = argparse.ArgumentParser(prog='python -m xas_rixs.dataset',
                                 description='Generate a sharded impurity-model dataset.')
    ap.add_argument('--out', required=True, help='output directory (resumable)')
    ap.add_argument('--n', type=int, required=True, help='number of samples')
    ap.add_argument('--spec', help='JSON spec (default: default_spec())')
    ap.add_argument('--write-spec', action='store_true',
                    help='write the default spec to --out/spec.json and stop')
    ap.add_argument('--ions', help='e.g. "Ni2,Co2,Fe3" (overrides the spec)')
    ap.add_argument('--rixs', action='store_true', help='include the L3 RIXS map')
    ap.add_argument('--max-holes', type=int, default=1)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--shard-size', type=int, default=200)
    a = ap.parse_args(argv)
    if a.spec:
        with open(a.spec) as fh:
            spec = json.load(fh)
    else:
        spec = default_spec(rixs=a.rixs, max_holes=a.max_holes)
    if a.ions:
        import re
        spec['ions'] = [[m.group(1), int(m.group(2))] for m in
                        (re.fullmatch(r'([A-Z][a-z]?)(\d+)\+?', s.strip())
                         for s in a.ions.split(','))]
    if a.write_spec:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'spec.json'), 'w') as fh:
            json.dump(spec, fh, indent=1, default=float)
        return 0
    generate(spec, a.n, a.out, n_workers=a.workers, shard_size=a.shard_size)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
