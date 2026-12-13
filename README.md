# Supply network multi-horizon risk assessment

**Version 1.1.0 (public release)** | Scientific analysis core A5 v1.1

Oleksii Yanovskyi and Stanislav Pohorielov, National Technical University "Kharkiv Polytechnic Institute". Companion software and synthetic data for *A Multi-Horizon Risk Assessment Method for Supply Network Recovery under Stochastic Disruptions*.

The software computes joint and separate upper-tail Expected Shortfall (ES), their gap and horizon-wise decomposition, a tie-aware common-tail criterion, and ranking-change intervals along a prescribed weight profile. Lower risk is preferable. The analysis uses paired FAIR trajectories; it does **not** generate new networks or implement their recovery simulators. The FAIR trajectories are **shared as a common experimental base** between this study and a separate companion study of recovery architectures; this is stated explicitly rather than implied. This release contains only the material necessary to reproduce the A5 analysis. No simulation code, no historical experimental-series data and no internal review material is distributed.

## Reproduce the results

From the repository root, with Python 3.13 (tested with 3.13.5 and 3.13.18):

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-reproduction.txt
python scripts/verify_manifest.py
python -m pytest -q
python public_run.py audit   --raw data/FAIR/raw_results.csv \
                             --metadata data/FAIR/run_metadata.json \
                             --curves  data/FAIR/Q_curves.csv.gz \
                             --out reproduced
python public_run.py analyze --raw data/FAIR/raw_results.csv \
                             --metadata data/FAIR/run_metadata.json \
                             --curves  data/FAIR/Q_curves.csv.gz \
                             --record  PUBLIC_RELEASE_RECORD.json \
                             --out reproduced
python scripts/verify_results.py reproduced
python generate_figures.py reproduced reproduced/figures --lang uk
python generate_figures.py reproduced reproduced/figures --lang en
python scripts/generate_manuscript_figures.py . reproduced
```

The last command uses the archived `results/` tables to reproduce the manuscript figures. The preceding commands regenerate the full production plots from the newly reproduced tables. To generate manuscript figures from the rerun, copy its tables to a temporary directory named `results` under a new root and pass that root instead of `.`. Do not overwrite archived results. `python scripts/verify_manifest.py` verifies the distributed files against `manifest.json` before analysis. The archived source data and configuration must not be edited: `public_run.py` verifies their SHA-256 against `PUBLIC_RELEASE_RECORD.json`, together with the six Python math-core modules. `approval.json` is a redacted public snapshot of the authors' internal scientific-authorization record, preserved here as provenance; it is **not** a digital signature and **not** an authorization to change the protocol. The authoritative input to public reproduction is `PUBLIC_RELEASE_RECORD.json`. `A5_QA.json` retains the original audit status string (`csv_and_curves_pass_code_review_pending`); this is the loader's success status, not an assertion that the later review was incomplete.

## Scope and numerical reproduction

12,000 runs (2,000 paired groups), of which 11,712 (1,952 groups) are valid. Each valid trajectory has 101 observations, t=0,...,100. Q(0)=1, Q(1) is the post-disruption state. Primary settings: T=(5,10,20,100), W0=(.25,.25,.25,.25), upper-tail mass alpha=.10, 2,000 paired bootstrap replicates. Sensitivity settings are frozen in `config.yaml`. See `docs/DATA_DICTIONARY.md`.

Reference tables are byte-preserved. Exact ranking fractions and bootstrap indices should match; numeric outputs are compared with an absolute tolerance of 1e-12, not byte-for-byte floating-point equality. The diagnostic `near_threshold` can change for values equal or separated by machine precision. In the release-candidate check this occurred for one non-primary row (hierarchical N=30, L3, post, W0, alpha=.10); no substantive status, rank or contrast changed. See `docs/REPRODUCTION_CHECK.json`. Plot bytes may differ across platforms and font/rendering versions. CSV values must be read with `float_precision="round_trip"`.

## Contents

- Root Python modules: six frozen math-core modules (`multihorizon_risk.py`, `bootstrap_analysis.py`, `ranking_analysis.py`, `tail_analysis.py`, `data_loader.py`, `generate_figures.py`) plus the public entry point `public_run.py` and requirements/configuration.
- `tests/`: 44 unit/integration test cases.
- `data/FAIR/`: paired synthetic trajectories (raw records, sanitized metadata, CSV.gz curves and corresponding Parquet archive); CSV.gz is the authorized analysis input.
- `results/`: all five reference result tables, bootstrap indices and scenario IDs, diagnostics and run provenance.
- `manuscript_figures/`: two paper figures, Ukrainian and English, PNG and PDF.
- `scripts/`: figure generation and reproduction checks (not part of the frozen math core).
- `docs/`: data dictionary, reproduction report and provenance.

## Dual-record policy

This package contains two distinct provenance records:

- `approval.json` — a redacted public snapshot of the authors' **original scientific-authorization record**. Private fields (identifiers of the originating study, its internal protocol version and the source commit of the internal production repository) have been removed. The internal, non-redacted record is preserved in the authors' internal scientific archive and is not part of this release.
- `PUBLIC_RELEASE_RECORD.json` — the **public preparation record** used by `public_run.py` for reproduction. It verifies only the SHA-256 hashes of files actually distributed in this package: public inputs (raw records, curves, sanitized metadata), the frozen configuration, and the six math-core modules.

The two records cover different things and should not be conflated. Public reproduction uses `PUBLIC_RELEASE_RECORD.json`.

## Citation and license

See `CITATION.cff`. Archive DOI: https://doi.org/10.5281/zenodo.25149935. Repository: https://github.com/svpog/article5-supply-network-multihorizon-risk. Software: MIT; data and derived results: CC BY 4.0 (see `DATA_LICENSE.md`). The archived runtime manifest records the RC3 analysis run; its candidate label is historical provenance, not the release version. The public validator uses the final `PUBLIC_RELEASE_RECORD.json`.
