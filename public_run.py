"""Public reproduction entry point for the A5 analysis.

This script is the public counterpart of the internal reproduction script
used by the authors. It calls exactly the same computational functions from
the frozen math core and produces exactly the same numerical outputs for
the same inputs. It differs from the internal script in what it verifies:

  * The internal script validates an internal approval chain that references
    the originating study (git commit of the private production repository,
    an internal protocol version string, and the SHA-256 of an internal
    series-design document that is not distributed).
  * This public script validates against PUBLIC_RELEASE_RECORD.json, which
    lists only the SHA-256 hashes of files actually distributed in this
    public package: the public inputs (raw_results.csv, Q_curves.csv.gz,
    run_metadata.json), the frozen configuration (config.yaml), and the
    six Python math-core modules.

The mathematical algorithms are unchanged. Nothing in this script bypasses
the frozen production checks: it enforces its own, narrower, public check.

Usage
-----
    python public_run.py audit   --raw data/FAIR/raw_results.csv \\
                                 --metadata data/FAIR/run_metadata.json \\
                                 --curves  data/FAIR/Q_curves.csv.gz \\
                                 --out OUTPUT_DIR

    python public_run.py analyze --raw data/FAIR/raw_results.csv \\
                                 --metadata data/FAIR/run_metadata.json \\
                                 --curves  data/FAIR/Q_curves.csv.gz \\
                                 --record  PUBLIC_RELEASE_RECORD.json \\
                                 --out OUTPUT_DIR
"""
import argparse, json, platform
from pathlib import Path
import numpy as np, pandas as pd, yaml
from importlib.metadata import version, PackageNotFoundError

from data_loader import audit_fair, fair_cells, sha, require
from multihorizon_risk import risk, contrast, post_losses
from bootstrap_analysis import indices, seed, replicates, differences, ci
from ranking_analysis import exact_intervals, grid

BASE = Path(__file__).resolve().parent


def package_versions():
    result = {}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "PyYAML", "pyarrow", "pytest"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def write(p, obj):
    p.write_text(
        json.dumps(
            obj, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
            allow_nan=False,
        ),
        encoding='utf-8',
    )


def run_fair(d, cfg, out):
    """Identical to the internal run_fair; produces the archived result tables."""
    risks = []; contrasts = []; horizon = []; ranks = []; grids = []
    index_arrays = {}; index_ids = {}
    keys = ['ES_joint', 'ES_sep', 'D', 'Drel', 'meanZ']
    T = cfg['horizons']; profiles = cfg['profiles']
    for variant in ('base', 'post', 'pessimistic'):
        for top, N, ids, Ls in fair_cells(d, variant == 'pessimistic'):
            if variant == 'post':
                Ls = {a: post_losses(L, T) for a, L in Ls.items()}
            idx = indices(len(ids), cfg['bootstrap_B'], seed('FAIR', top, N))
            index_arrays[f'{variant}_{top}_{N}'] = idx
            index_ids[f'{variant}_{top}_{N}'] = ids
            for alpha in cfg['alpha'] if variant == 'base' else [.1]:
                for profile, w in profiles.items() if variant == 'base' else [('W0', profiles['W0'])]:
                    primary = variant == 'base' and alpha == .1 and profile == 'W0'
                    tag = dict(series='FAIR', topology=top, N=N, variant=variant,
                               alpha=alpha, profile=profile, n=len(ids),
                               tail_mass=alpha * len(ids), primary=primary)
                    rr = {a: risk(L, w, alpha) for a, L in Ls.items()}
                    bb = {a: replicates(L, w, alpha, idx) for a, L in Ls.items()} if primary else {}
                    for a, r in rr.items():
                        row = dict(**tag, arch=a,
                                   **{k: r[k] for k in keys},
                                   common_tail=r['common_tail'],
                                   equality_status=r['equality_status'],
                                   near_threshold=r['near_threshold'])
                        for k in ('ES_joint', 'ES_sep'):
                            row[k + '_rank'] = 1 + sum(other[k] < r[k] - 1e-12 for other in rr.values())
                        for k in keys:
                            row[k + '_lo'], row[k + '_hi'] = ci(bb[a][k]) if primary else (None, None)
                        risks.append(row)
                        for j, t in enumerate(T):
                            horizon.append(dict(**tag, arch=a, T=t,
                                                marginal_ES=r['marginal_ES'][j],
                                                c=r['c'][j], d=r['d'][j]))
                    for a, b in cfg['fair_pairs']:
                        row = dict(**tag, A=a, B=b, **contrast(rr[a], rr[b]))
                        z = differences(bb[a], bb[b]) if primary else None
                        for k in ('delta_joint', 'delta_sep', 'delta_D'):
                            row[k + '_lo'], row[k + '_hi'] = ci(z[k]) if primary else (None, None)
                        row['inversion_fraction'] = z['inversion_fraction'] if primary else None
                        contrasts.append(row)
            if variant == 'base':
                for a, b in cfg['fair_pairs']:
                    tag = dict(series='FAIR', topology=top, N=N, A=a, B=b, alpha=.1)
                    u, v = profiles['WE'], profiles['WL']
                    grids.extend(dict(**tag, **r) for r in grid(Ls[a], Ls[b], u, v))
                    if [top, N] in cfg['exact_cells']:
                        ranks.extend(dict(**tag, **r) for r in exact_intervals(Ls[a], Ls[b], u, v))
    for name, rows in [
        ('risk', risks), ('contrasts', contrasts),
        ('horizon_decomposition', horizon),
        ('rank_intervals', ranks), ('rank_grid', grids),
    ]:
        pd.DataFrame(rows).to_csv(out / f'A5_{name}.csv', index=False, na_rep='NA')
    write(
        out / 'A5_result_diagnostics.json',
        dict(
            equality_status_counts=pd.DataFrame(risks).equality_status.value_counts().to_dict(),
            primary_status_counts=pd.DataFrame(risks).loc[lambda d: d.primary, 'equality_status'].value_counts().to_dict(),
        ),
    )
    np.savez_compressed(out / 'bootstrap_indices.npz', **index_arrays)
    write(out / 'bootstrap_scenario_ids.json', index_ids)


def verify_public_release_record(record, report):
    """Validate the loaded record against the actual public package state."""
    require(record.get('release_candidate') in ('1.1.0-RC3', '1.1.0'),
            'public record release_candidate must be "1.1.0-RC3" (candidate) or "1.1.0" (final)')
    require(record.get('public_sanitization_applied') is True,
            'public record must declare public_sanitization_applied=true')
    require(record.get('math_core_version') == 'v1.1',
            'public record math_core_version must be "v1.1"')
    # Public source-data hashes must match the audit report's actual SHAs.
    inputs = record.get('public_inputs_sha256', {})
    for key in ('raw', 'metadata', 'curves'):
        require(
            inputs.get(key) == report['sha256'].get(key),
            f'public input SHA mismatch for {key}: record={inputs.get(key)!r}, actual={report["sha256"].get(key)!r}',
        )
    # Frozen config hash.
    require(
        record.get('config_sha256') == sha(BASE / 'config.yaml'),
        'frozen config.yaml hash does not match the record',
    )
    # Math-core module hashes.
    expected = record.get('math_core_sha256', {})
    for name in ('multihorizon_risk.py', 'bootstrap_analysis.py', 'ranking_analysis.py',
                 'tail_analysis.py', 'data_loader.py', 'generate_figures.py'):
        actual = sha(BASE / name)
        require(
            expected.get(name) == actual,
            f'math-core SHA mismatch for {name}: record={expected.get(name)!r}, actual={actual!r}',
        )
    # This public entry point itself.
    require(
        record.get('public_runner_sha256', {}).get('public_run.py') == sha(BASE / 'public_run.py'),
        'public_run.py SHA does not match the record',
    )


def main():
    p = argparse.ArgumentParser(description='Public A5 reproduction entry point')
    p.add_argument('mode', choices=['audit', 'analyze'])
    p.add_argument('--raw', required=True)
    p.add_argument('--metadata', required=True)
    p.add_argument('--curves')
    p.add_argument('--record', help='PUBLIC_RELEASE_RECORD.json (required in analyze mode)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d, report = audit_fair(a.raw, a.metadata, a.curves)
    write(out / 'A5_QA.json', report)
    if a.mode == 'audit':
        print(report['status']); return
    require(a.record and a.curves, 'analysis requires the public release record and curves')
    record = json.loads(Path(a.record).read_text())
    verify_public_release_record(record, report)
    require(report['status'] == 'csv_and_curves_pass_code_review_pending',
            'curve audit failed')
    cfg = yaml.safe_load((BASE / 'config.yaml').read_text())
    require(cfg.get('status') == 'frozen_approved', 'config not frozen')
    run_fair(d, cfg, out)
    write(
        out / 'analysis_runtime_manifest.json',
        dict(
            public_release_record=record,
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            packages=package_versions(),
            config=cfg,
            math_core_sha256={
                name: sha(BASE / name)
                for name in ('multihorizon_risk.py', 'bootstrap_analysis.py',
                             'ranking_analysis.py', 'tail_analysis.py',
                             'data_loader.py', 'generate_figures.py')
            },
            public_runner_sha256={'public_run.py': sha(BASE / 'public_run.py')},
        ),
    )


if __name__ == '__main__':
    main()
