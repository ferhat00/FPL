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
    rows = []
    for moment in weeks:
        year, gameweek = divmod(int(moment), 100)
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


def _with_spread(panel: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach the spread known before each gameweek. Later errors are not used."""
    labels = panel[["t", "element", "y", "pos"]].drop_duplicates(["t", "element"])
    merged = predictions.drop(columns=[column for column in ("y", "pos") if column in predictions.columns])
    merged = merged.merge(labels, on=["t", "element"], how="left")
    merged["spread"] = ng.error_spread(merged)
    return merged


def _score(panel: pd.DataFrame, predictions: pd.DataFrame, label: str) -> pd.DataFrame:
    weeks = []
    labeled = _with_spread(panel, predictions)
    for moment, group in labeled.groupby("t"):
        week = panel[panel["t"] == moment].drop_duplicates("element").set_index("element")
        if "now_cost" not in week.columns:
            continue
        price = price_tenths(week["now_cost"])
        keep = price.notna() & week["pos"].notna()
        week = week[keep].sort_index(kind="mergesort")
        price = price.reindex(week.index)
        chosen = group.drop_duplicates("element").set_index("element")
        pred = chosen["pred"].reindex(week.index).fillna(0)
        spread = chosen["spread"].reindex(week.index) if "spread" in chosen.columns else None
        if week.empty:
            continue
        work = week[["pos", "team"]].copy()
        try:
            squad, eleven, captain = best_squad(work, pred, price, spread=spread)
        except RuntimeError as exc:
            print(f"{label} {int(moment)}: {exc}")
            continue
        actual = week["y"].to_dict()
        minutes = week["ymin"].to_dict()
        position = week["pos"].astype(int).to_dict()
        points = squad_points(squad, eleven, captain, pred.to_dict(), actual, minutes, position)
        played = week["ymin"] > 0
        weeks.append({
            "t": int(moment),
            "model": label,
            "points": points,
            "rank_correlation": rank_correlation(pred, week["y"]),
            "rmse": rmse(pred[played], week.loc[played, "y"]),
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
    # Predictions are refit every run. A saved file would certify an older model.
    model_pred = walk_forward(panel, weeks)
    print(f"Model predictions: {len(model_pred)}", flush=True)
    saved_spreads = ng.latest_spreads(model_pred)
    if saved_spreads["players"]:
        ng.spreads_path().write_text(json.dumps(saved_spreads, indent=2) + "\n")
    formula_pred = _formula_predictions(panel, weeks, cache)
    print(f"Formula predictions: {len(formula_pred)}", flush=True)
    ep = panel[panel["t"].isin(weeks)][["t", "element", "ep_next"]].rename(columns={"ep_next": "pred"})
    ep["pred"] = pd.to_numeric(ep["pred"], errors="coerce").fillna(0)
    scored = pd.concat([
        _score(panel, model_pred, "next-gameweek model"),
        _score(panel, formula_pred, "repaired formula"),
        _score(panel, ep, "ep_next"),
    ], ignore_index=True)
    # A week one ranking could not solve is left out of every average.
    if not scored.empty:
        common = None
        for name in scored["model"].unique():
            weeks_solved = set(scored.loc[scored["model"] == name, "t"])
            common = weeks_solved if common is None else common & weeks_solved
        scored = scored[scored["t"].isin(common)]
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
        "risk_factor": ng.DEFAULT_RISK,
    }
    out = ROOT / ng.RESULT_NAME
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not beats:
        print("The model did not beat the repaired formula. The formula stays the default.")
        raise SystemExit(2)


def walk_forward(panel: pd.DataFrame, weeks: list[int]) -> pd.DataFrame:
    """Refit every three gameweeks on rows strictly before the block. No shuffle."""
    frame = panel[panel["n_hist"].notna() | panel["avail"].notna()].copy()
    moments = list(weeks)
    columns = ng.model_columns(frame)
    pieces = []
    for start in range(0, len(moments), 3):
        block = moments[start:start + 3]
        for season in sorted({int(moment) // 100 for moment in block}):
            inside = [moment for moment in block if int(moment) // 100 == season]
            train = frame[frame["t"] < inside[0]]
            test = frame[frame["t"].isin(inside)]
            if train.empty or test.empty:
                continue
            print(f"Fitting weeks {inside[0]}-{inside[-1]} on {len(train)} earlier rows", flush=True)
            model = ng.fit_regressor(train, columns)
            pieces.append(test[["t", "element", "y"]].assign(pred=ng.predict_frame(model, test)))
    if not pieces:
        return pd.DataFrame(columns=["t", "element", "y", "pred"])
    return pd.concat(pieces, ignore_index=True)


def price_tenths(cost: pd.Series) -> pd.Series:
    """Core Insights stores millions; the solver and vaastav use tenths."""
    values = pd.to_numeric(cost, errors="coerce")
    return values.where(values > 30, values * 10)


def best_squad(frame: pd.DataFrame, prediction: pd.Series, price: pd.Series, budget: float = 1000, spread: pd.Series | None = None, risk_factor: float = ng.DEFAULT_RISK):
    """Legal £100m squad. A passed spread subtracts the same risk share version 3 uses."""
    import pulp

    work = frame.copy()
    work["p"] = np.asarray(prediction, dtype=float)
    if spread is not None:
        penalty = pd.to_numeric(pd.Series(spread).reindex(work.index), errors="coerce")
        known = penalty.to_numpy()
        fill = float(np.nanmedian(known)) if np.isfinite(known).any() else 0.0
        work["p"] = ng.risk_adjusted(work["p"], penalty.fillna(fill), risk_factor)
    work["c"] = np.asarray(price, dtype=float)
    kept = []
    for position, count in ((1, 8), (2, 28), (3, 32), (4, 18)):
        group = work[work["pos"] == position]
        kept.append(group.nlargest(count, "p"))
        kept.append(group[group["p"] > 0].nsmallest(5, "c"))
        kept.append(group.nsmallest(5, "c"))
    work = pd.concat(kept)
    work = work[~work.index.duplicated()]
    indexes = list(work.index)
    points = work["p"].to_dict()
    costs = work["c"].to_dict()
    positions = work["pos"].to_dict()
    clubs = work["team"].to_dict()
    problem = pulp.LpProblem("squad", pulp.LpMaximize)
    pick = pulp.LpVariable.dicts("x", indexes, cat="Binary")
    start = pulp.LpVariable.dicts("y", indexes, cat="Binary")
    captain = pulp.LpVariable.dicts("z", indexes, cat="Binary")
    total = pulp.lpSum
    problem += total(points[i] * (start[i] + captain[i] + 0.12 * (pick[i] - start[i])) for i in indexes)
    problem += total(pick.values()) == 15
    problem += total(start.values()) == 11
    problem += total(captain.values()) == 1
    problem += total(costs[i] * pick[i] for i in indexes) <= budget
    for position, squad_n, low, high in ((1, 2, 1, 1), (2, 5, 3, 5), (3, 5, 2, 5), (4, 3, 1, 3)):
        group = [i for i in indexes if positions[i] == position]
        problem += total(pick[i] for i in group) == squad_n
        problem += total(start[i] for i in group) >= low
        problem += total(start[i] for i in group) <= high
    # A set of names is ordered differently in each process, and the solver breaks ties by constraint order.
    for club in sorted(set(clubs.values())):
        problem += total(pick[i] for i in indexes if clubs[i] == club) <= 3
    for i in indexes:
        problem += start[i] <= pick[i]
        problem += captain[i] <= start[i]
    problem.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=20, threads=1))
    chosen = lambda variables: [i for i in indexes if variables[i].value() and variables[i].value() > 0.5]
    squad, eleven, captains = chosen(pick), chosen(start), chosen(captain)
    if len(squad) != 15 or len(eleven) != 11 or len(captains) != 1:
        raise RuntimeError("solver did not return a legal squad")
    return squad, eleven, captains[0]


def squad_points(squad, eleven, captain, prediction, actual, minutes, position) -> float:
    """Real points with automatic substitutions and the vice-captain rule."""
    eleven = list(eleven)
    bench = sorted(
        [player for player in squad if player not in eleven],
        key=lambda player: (position[player] == 1, -prediction.get(player, 0)),
    )
    limits = {1: (1, 1), 2: (3, 5), 3: (2, 5), 4: (1, 3)}
    others = [player for player in eleven if player != captain]
    vice = max(others, key=lambda player: prediction.get(player, 0)) if others else captain
    for missing in [player for player in eleven if minutes.get(player, 0) == 0]:
        for substitute in list(bench):
            if minutes.get(substitute, 0) == 0:
                continue
            trial = [player for player in eleven if player != missing] + [substitute]
            counts = {pos: sum(position[player] == pos for player in trial) for pos in limits}
            if all(limits[pos][0] <= counts[pos] <= limits[pos][1] for pos in limits):
                eleven = trial
                bench.remove(substitute)
                break
    scorer = captain if minutes.get(captain, 0) > 0 else vice
    return float(sum(actual.get(player, 0) for player in eleven) + actual.get(scorer, 0))


def rank_correlation(predicted: pd.Series, actual: pd.Series) -> float:
    paired = pd.DataFrame({"pred": predicted, "actual": actual}).dropna()
    if len(paired) < 3 or paired["pred"].nunique() < 2 or paired["actual"].nunique() < 2:
        return float("nan")
    return float(paired["pred"].corr(paired["actual"], method="spearman"))


def rmse(predicted: pd.Series, actual: pd.Series) -> float:
    paired = pd.DataFrame({"pred": predicted, "actual": actual}).dropna()
    if paired.empty:
        return float("nan")
    return float(np.sqrt(((paired["pred"] - paired["actual"]) ** 2).mean()))


if __name__ == "__main__":
    main()
