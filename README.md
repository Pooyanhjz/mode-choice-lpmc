# mode-choice-lpmc

Mode choice modelling project (London Passenger Mode Choice, LPMC).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:Pooyanhjz/mode-choice-lpmc.git
cd mode-choice-lpmc
uv sync
```

## Project layout

- `src/mode_choice_lpmc/`: package source code
- `pyproject.toml`: project metadata and dependencies
- `uv.lock`: exact locked dependency versions

## Data

The LPMC data is not stored in this repository: no licence is stated for it, and it
contains third-party data. Download it once with:

    uv run python -c "from pathlib import Path; from mode_choice_lpmc.data import download_lpmc; download_lpmc(Path('data/raw/lpmc.dat'))"

The file is saved to `data/raw/lpmc.dat` (ignored by Git) and checked against a
pinned SHA-256. See [DATA.md](DATA.md) for the source, citation and checksum.