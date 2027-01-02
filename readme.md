# FPL Optimizer — README

This guide explains how to set up a Python virtual environment, install dependencies, and run the **FPL Optimizer** script that builds the best legal Fantasy Premier League (FPL) squad using live data and official rules.

---

## Quick start

### macOS / Linux (bash/zsh)
```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python fpl_optimizer.py --horizon 6 --budget 100.0 --threads 8
```

### Windows (PowerShell)
```powershell
py -V
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
python fpl_optimizer.py --horizon 6 --budget 100.0 --threads 8
```

> **Tip (PowerShell execution policy):** If activation is blocked, run:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```

### Windows (cmd.exe)
```bat
py -m venv .venv
.\.venv\Scripts\activate.bat
pip install -U pip
pip install -r requirements.txt
python fpl_optimizer.py --horizon 6 --budget 100.0 --threads 8
```

To exit the environment later:
```bash
deactivate
```

---

## Prerequisites
- **Python:** 3.12 to 3.15. Check with `python3 --version` or `py -V`. The pinned builds are not published for older releases.
- **Internet access:** the script reads public FPL endpoints for players/prices/fixtures.
- **Disk space:** a few MB for caches and outputs.

---

## Next-gameweek model

Version 3 and the notebook can rank players with a LightGBM model trained on points in the next gameweek. It uses only what was known before that deadline, including recent points. It does not use bookmaker odds, FPL's own expected points, or the old hand-set star multipliers.

History is kept in `cache/nextgw` (not part of the repository) from the FPL API, [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) from 2022/23, and [olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights). Finished seasons stay on disk. This season's player histories are downloaded again when a gameweek has finished since the last build. The coming fixture list is refreshed on every run, and is kept apart from the fixture file saved with those histories.

```bash
python scripts/replay_nextgw.py --refresh
python fpl_optimizer_v3.py --horizon 6 --budget 100.0
```

The replay walks forward in time. It reports points from a legal £100m squad with automatic substitutions, plus rank correlation and RMSE, against the repaired formula and FPL's expected points. It reports that score with no penalty and again at the 0.3 risk share. The model is the default only when it scores above the repaired formula both times.

## What the optimizer does
- Downloads current **player list, prices, positions, statuses**, and **fixture difficulty**.
- Optionally fetches each player’s **last-season** summary for points-per-90.
- Projects points over the next *N* gameweeks (default 6) blending expected points, per‑90 form, availability, and fixture strength.
- Builds an optimal **15‑man squad** (2 GKP, 5 DEF, 5 MID, 3 FWD), max **3 per club**, valid **starting XI** formation, and **captain** to maximize projected points.

---

## Running the script
From the folder containing `fpl_optimizer.py`:

```bash
python fpl_optimizer.py --horizon 6 --budget 100.0 --threads 8
```

### Useful flags
- `--horizon INT` — number of future gameweeks to project (e.g., `6`, `8`).
- `--budget FLOAT` — initial squad budget in millions (e.g., `100.0`).
- `--threads INT` — parallel fetch threads for player summaries (default `8`).
- `--no-summaries` — skip last‑season per‑player summaries (faster, less accurate early season).

### Outputs
- A CSV roster and a text summary are saved to `./output/`:
  - `optimal_squad_YYYYMMDD_HHMMSS.csv`
  - `optimal_squad_YYYYMMDD_HHMMSS.txt`
- The console shows the **formation**, **XI**, **captain**, **projected points**, **spend** and **bank**.

---

## Troubleshooting
- **PowerShell won’t activate venv:**
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\.venv\Scripts\Activate.ps1
  ```
- **PuLP not found / solver errors:** install from `requirements.txt` (`pulp==2.9.0`). PuLP 4.4 removed `LpVariable.dicts`, which the squad solver calls. The bundled CBC solver should run out of the box.
- **XGBoost will not import:** use `xgboost==3.5.0` from `requirements.txt`. Release 2.1.3 looks for a separate OpenMP library and does not start on a Mac without one.
- **LightGBM will not import on macOS:** the next-gameweek ranking, in version 3 and in the notebook, expects Homebrew's OpenMP runtime (`brew install libomp`). Without it the ranking falls back and says so.
- **SSL/cert errors on macOS:**
  ```bash
  /Applications/Python\ 3*/Install\ Certificates.command
  ```
  or `pip install -U certifi` and retry.
- **Rate limiting / network hiccups:** re-run the script; per-player summaries are cached under `./cache/`.

---

## Deactivating / removing the environment
```bash
deactivate
rm -rf .venv  # macOS/Linux
# or delete the .venv folder on Windows via Explorer
```

---

## Next steps
- Swap in your own projection logic (e.g., xG/xA models, bookie odds) inside `project_points()`.
- Add constraints (e.g., avoid certain clubs, price tiers) or change the optimization objective.

Happy optimizing!

