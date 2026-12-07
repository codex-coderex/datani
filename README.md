# DatAni

DatAni is a decision-support method that uses a genetic algorithm (GA) to find
rainfall-based planting rules for farmer groups, so that harvests are spread
across the season. Cabbage farming in Atok, Benguet is the case study.

This repository holds the code, data and results for the paper.

## Folders

| Folder | Contents |
|---|---|
| `data/` | NASA POWER daily rainfall for Atok, 2001-2024 |
| `src/` | Simulator, fitness function, GA, baselines and statistics |
| `experiments/` | Scripts that run the experiments |
| `results/` | Output tables (CSV) and figures |
| `tests/` | Sanity tests for the simulator and fitness |

## Environment

The code was developed and run on Python 3.15.2 with these packages:

| Package | Version |
|---|---|
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scipy | 1.18.1 |
| numba | 0.68.1 |
| matplotlib | 3.11.2 |

Two files describe the same environment:

- `requirements.txt` lists the packages for `pip`. Use this if you do not have conda.
- `environment.yml` is the full conda environment export.

## Setup

### Option 1: pip (no conda needed)

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option 2: conda

```
conda env create -f environment.yml
conda activate datani
```

`environment.yml` was exported on Windows. On macOS or Linux, use Option 1 if
conda reports a missing package.

## Reproducibility

Package versions are pinned in
`requirements.txt`, so a rerun on the same Python version should match the
reported numbers.