#!/usr/bin/env python3
"""Walk-forward replay of the next-gameweek model.

Fits only on earlier gameweeks, then scores a legal £100m squad with automatic
substitutions. The same scorer runs the repaired notebook formula and ep_next.
Nothing is shuffled.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fpl_nextgw as ng  # noqa: E402


def _notebook_namespace():
    notebook = json.loads((ROOT / "fpl-lightgbm.ipynb").read_text())
    cells = notebook["cells"]
    namespace = {"__name__": "notebook"}
    # Cells 3, 5 and 8 are imports, the fetch, and the repaired formula.
    for index in (3, 5, 8):
        source = "".join(cells[index]["source"])
        source = source.replace("import lightgbm as lgb", "")
        source = source.replace("import optuna", "optuna = None")
        source = source.replace("optuna.logging.set_verbosity(optuna.logging.WARNING)", "")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(source, namespace)
    return namespace


def _formula_predictions(panel: pd.DataFrame, weeks: list[int], cache: Path) -> pd.DataFrame:
    """One-week projection from the notebook's repaired formula, at each past deadline."""
    namespace = _notebook_namespace()
    bootstrap = json.loads((cache / "api" / "bootstrap.json").read_text())
    element_types = bootstrap["element_types"]
    rows = []
    for moment in weeks:
        year, gameweek = divmod(int(moment), 100)
        season = "2025-26" if year == 2025 else "2026-27"
        folder = "2025-2026" if year == 2025 else "2026-2027"
        # The GW file is the previous deadline: file g-1 is joined to gameweek g.
        snap_path = cache / "core" / folder / f"GW{gameweek - 1}.csv"
        if not snap_path.exists():
            continue
        snap = pd.read_csv(snap_path, low_memory=False).drop_duplicates("id")
        if year == 2025:
            raw = pd.read_csv(cache / "vaastav" / "2025-26-players_raw.csv").set_index("id")
            teams = pd.read_csv(cache / "vaastav" / "2025-26-teams.csv").to_dict("records")
            fixtures = pd.read_csv(cache / "vaastav" / "2025-26-fixtures.csv")
        else:
            raw = pd.DataFrame(bootstrap["elements"]).set_index("id")
            teams = bootstrap["teams"]
            fixtures = pd.DataFrame(json.loads((cache / "api" / "fixtures.json").read_text()))
        name_to_id = {ng._short_name(team["name"]): team["id"] for team in teams}
        name_to_id.update({team["name"]: team["id"] for team in teams})
        played = panel[(panel["t"] == moment)].drop_duplicates("element").set_index("element")
        snap = snap[snap["id"].isin(raw.index)].copy()
        snap["element_type"] = snap["id"].map(raw["element_type"])
        snap["team"] = snap["id"].map(played["team"]).map(name_to_id)
        snap["team"] = snap["team"].fillna(snap["id"].map(raw["team"])).astype(int)
        cost = pd.to_numeric(snap["now_cost"], errors="coerce")
        if cost.max() < 30:
            snap["now_cost"] = (cost * 10).round()
        # Early Core Insights files wrote a blank chance as 0. A blank is not an injury.
        chance = pd.to_numeric(snap["chance_of_playing_next_round"], errors="coerce")
        snap["chance_of_playing_next_round"] = chance.mask((snap["status"] == "a") & (chance == 0))
        if "points_per_game" in snap.columns and (pd.to_numeric(snap["points_per_game"], errors="coerce").fillna(0) == 0).all():
            earlier = panel[(panel["sidx"] == year) & (panel["round"] <= gameweek - 1) & (panel["ymin"] > 0)]
            per_game = earlier.groupby("element").y.sum() / earlier.groupby("element").size()
            snap["points_per_game"] = snap["id"].map(per_game).fillna(0)
        future = fixtures[fixtures["event"].notna() & (fixtures["event"] > gameweek - 1)].copy()
        future["finished"] = False
        payload = {
            "elements": json.loads(snap.to_json(orient="records")),
            "teams": teams,
        }
        work = cache / "replay-work"
        work.mkdir(parents=True, exist_ok=True)
        (work / "fpl_data_cache.json").write_text(json.dumps(payload))
        (work / "fixtures_cache.json").write_text(future.to_json(orient="records"))
        previous = Path.cwd()
        os.chdir(work)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                frame = namespace["fetch_fpl_data"](
                    use_cache=True,
                    use_advanced_features=True,
                    horizon=5,
                )
        finally:
            os.chdir(previous)
        rows.append(pd.DataFrame({
            "t": moment,
            "element": frame["player_id"].to_numpy(),
            "pred": frame["proj_per_gw"].to_numpy(dtype=float),
        }))
    if not rows:
        return pd.DataFrame(columns=["t", "element", "pred"])
    return pd.concat(rows, ignore_index=True)


def _score(panel: pd.DataFrame, predictions: pd.DataFrame, label: str) -> pd.DataFrame:
    weeks = []
    for moment, group in predictions.groupby("t"):
        week = panel[panel["t"] == moment].drop_duplicates("element").set_index("element")
        cost = week["now_cost"] if "now_cost" in week.columns else week.get("s_cost")
        if cost is None:
            continue
        price = ng.price_tenths(cost)
        keep = price.notna() & week["pos"].notna()
        week = week[keep]
        price = price[keep]
        pred = group.drop_duplicates("element").set_index("element")["pred"].reindex(week.index).fillna(0)
        if week.empty:
            continue
        work = week[["pos", "team"]].copy()
        try:
            squad, eleven, captain = ng.best_squad(work, pred, price)
        except RuntimeError as exc:
            print(f"{label} {int(moment)}: {exc}")
            continue
        actual = week["y"].to_dict()
        minutes = week["ymin"].to_dict()
        position = week["pos"].astype(int).to_dict()
        points = ng.squad_points(squad, eleven, captain, pred.to_dict(), actual, minutes, position)
        played = week["ymin"] > 0
        weeks.append({
            "t": int(moment),
            "model": label,
            "points": points,
            "rank_correlation": ng.rank_correlation(pred, week["y"]),
            "rmse": ng.rmse(pred[played], week.loc[played, "y"]),
        })
    return pd.DataFrame(weeks)


def replay_weeks(panel: pd.DataFrame) -> list[int]:
    wanted = []
    for year, start, end in ng.REPLAY_WEEKS:
        wanted.extend(year * 100 + gameweek for gameweek in range(start, end + 1))
    present = set(panel["t"].dropna().astype(int))
    return [moment for moment in wanted if moment in present]


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the next-gameweek model on past gameweeks")
    parser.add_argument("--refresh", action="store_true", help="Rebuild the cached panel")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    cache = ng.cache_dir()
    if not args.skip_download:
        print("Downloading public history into cache/nextgw")
        ng.ensure_cache(cache)
    panel = ng.load_panel(cache, refresh=args.refresh)
    weeks = replay_weeks(panel)
    print(f"Gameweeks with a label: {len(weeks)}", flush=True)
    saved = cache / "replay"
    saved.mkdir(parents=True, exist_ok=True)
    model_path = saved / "model.parquet"
    formula_path = saved / "formula.parquet"
    if model_path.exists() and not args.refresh:
        model_pred = pd.read_parquet(model_path)
        print(f"Loaded cached model predictions: {len(model_pred)}", flush=True)
    else:
        model_pred = ng.walk_forward(panel, weeks)
        model_pred.to_parquet(model_path, index=False)
        print(f"Saved model predictions: {len(model_pred)}", flush=True)
    if formula_path.exists() and not args.refresh:
        formula_pred = pd.read_parquet(formula_path)
        print(f"Loaded cached formula predictions: {len(formula_pred)}", flush=True)
    else:
        formula_pred = _formula_predictions(panel, weeks, cache)
        formula_pred.to_parquet(formula_path, index=False)
        print(f"Saved formula predictions: {len(formula_pred)}", flush=True)
    ep = panel[panel["t"].isin(weeks)][["t", "element", "ep_next"]].rename(columns={"ep_next": "pred"})
    ep["pred"] = pd.to_numeric(ep["pred"], errors="coerce").fillna(0)
    scored = pd.concat([
        _score(panel, model_pred, "next-gameweek model"),
        _score(panel, formula_pred, "repaired formula"),
        _score(panel, ep, "ep_next"),
    ], ignore_index=True)
    summary = scored.groupby("model")[["points", "rank_correlation", "rmse"]].mean()
    print(summary.round(3).to_string())
    model_points = float(summary.loc["next-gameweek model", "points"]) if "next-gameweek model" in summary.index else float("nan")
    formula_points = float(summary.loc["repaired formula", "points"]) if "repaired formula" in summary.index else float("nan")
    beats = bool(model_points > formula_points)
    payload = {
        "gameweeks": int(scored[scored["model"] == "next-gameweek model"]["t"].nunique()) if not scored.empty else 0,
        "model_points": model_points,
        "formula_points": formula_points,
        "ep_next_points": float(summary.loc["ep_next", "points"]) if "ep_next" in summary.index else None,
        "model_rank_correlation": float(summary.loc["next-gameweek model", "rank_correlation"]) if "next-gameweek model" in summary.index else None,
        "formula_rank_correlation": float(summary.loc["repaired formula", "rank_correlation"]) if "repaired formula" in summary.index else None,
        "ep_next_rank_correlation": float(summary.loc["ep_next", "rank_correlation"]) if "ep_next" in summary.index else None,
        "model_rmse": float(summary.loc["next-gameweek model", "rmse"]) if "next-gameweek model" in summary.index else None,
        "formula_rmse": float(summary.loc["repaired formula", "rmse"]) if "repaired formula" in summary.index else None,
        "ep_next_rmse": float(summary.loc["ep_next", "rmse"]) if "ep_next" in summary.index else None,
        "model_beats_formula": beats,
    }
    out = ROOT / ng.RESULT_NAME
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not beats:
        print("The model did not beat the repaired formula. The formula stays the default.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
