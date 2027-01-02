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

# The saved comparison uses this share. Version 3 starts at 0 unless asked otherwise.
REPLAY_RISK = 0.3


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


def _std_before(moment: pd.Series, residual: pd.Series, group: pd.Series | None = None) -> pd.Series:
    """Std of residual on strictly earlier gameweeks, for every row."""
    table = pd.DataFrame({"t": pd.to_numeric(moment), "r": pd.to_numeric(residual)})
    table["g"] = 0 if group is None else group.to_numpy()
    stats = table.groupby(["g", "t"], sort=True)["r"].agg(
        count="count",
        total="sum",
        sq=lambda series: float(np.square(series.dropna()).sum()),
    )
    stats = stats.groupby(level=0).cumsum().groupby(level=0).shift(1)
    count = stats["count"]
    variance = (stats["sq"] - stats["total"] ** 2 / count) / (count - 1)
    std = np.sqrt(variance.where(count >= 2))
    keys = list(zip(table["g"], table["t"]))
    return pd.Series([std.get(key, np.nan) for key in keys], index=table.index)


def error_spread(frame: pd.DataFrame) -> pd.Series:
    """Spread of earlier prediction errors for the same player code.

    The season id is not used. FPL gives that id out again each season, so two
    players can share it. The current gameweek is left out. Fewer than two
    earlier errors use the position's spread, then everyone's.
    """
    if "code" not in frame.columns:
        raise ValueError("prediction errors need the player code")
    work = frame.copy()
    work["code"] = pd.to_numeric(work["code"], errors="coerce")
    work["_r"] = pd.to_numeric(work["y"], errors="coerce") - pd.to_numeric(work["pred"], errors="coerce")
    ordered = work.sort_values(["code", "t"], kind="mergesort")
    player = ordered.groupby("code", sort=False)["_r"].transform(
        lambda series: series.expanding(min_periods=2).std().shift(1)
    )
    overall = _std_before(work["t"], work["_r"])
    if "pos" in work.columns:
        position = _std_before(work["t"], work["_r"], work["pos"])
        filled = player.reindex(work.index).fillna(position).fillna(overall)
    else:
        filled = player.reindex(work.index).fillna(overall)
    return filled


def latest_spreads(frame: pd.DataFrame) -> dict:
    """One spread per player code, plus one per position and one overall."""
    if "code" not in frame.columns:
        raise ValueError("saved spreads need the player code")
    residual = pd.to_numeric(frame["y"], errors="coerce") - pd.to_numeric(frame["pred"], errors="coerce")
    work = frame.assign(_r=residual, code=pd.to_numeric(frame["code"], errors="coerce"))
    counted = work.groupby("code")["_r"].agg(count="count", spread="std")
    known = counted[counted["count"] >= 2]["spread"].dropna()
    fallback = float(residual.std(skipna=True)) if residual.notna().sum() >= 2 else 0.0
    if not np.isfinite(fallback):
        fallback = 0.0
    positions = {}
    if "pos" in work.columns:
        by_pos = work.groupby("pos")["_r"].agg(count="count", spread="std")
        kept = by_pos[by_pos["count"] >= 2]["spread"].dropna()
        positions = {str(int(pos)): float(value) for pos, value in kept.items()}
    return {
        "fallback": fallback,
        "positions": positions,
        "players": {str(int(code)): float(value) for code, value in known.items()},
    }


def _with_spread(panel: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach the player code and the spread known before each gameweek."""
    labels = panel[["t", "element", "code", "y", "pos"]].drop_duplicates(["t", "element"])
    kept = [column for column in predictions.columns if column not in {"y", "pos", "code"}]
    merged = predictions[kept].merge(labels, on=["t", "element"], how="left")
    merged["spread"] = error_spread(merged)
    return merged


def _score(panel: pd.DataFrame, predictions: pd.DataFrame, label: str, use_spread: bool = False) -> pd.DataFrame:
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
        spread = chosen["spread"].reindex(week.index) if use_spread and "spread" in chosen.columns else None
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


def _mean_scores(panel: pd.DataFrame, rankings, use_spread: bool) -> pd.DataFrame:
    """Average only the gameweeks every ranking solved."""
    scored = pd.concat([
        _score(panel, predictions, label, use_spread=use_spread)
        for predictions, label in rankings
    ], ignore_index=True)
    if scored.empty:
        return pd.DataFrame(columns=["points", "rank_correlation", "rmse", "gameweeks"])
    common = None
    for name in scored["model"].unique():
        solved = set(scored.loc[scored["model"] == name, "t"])
        common = solved if common is None else common & solved
    scored = scored[scored["t"].isin(common)]
    summary = scored.groupby("model")[["points", "rank_correlation", "rmse"]].mean()
    summary["gameweeks"] = scored.groupby("model")["t"].nunique()
    return summary


def _mean_value(summary: pd.DataFrame, model: str, column: str):
    if summary.empty or model not in summary.index:
        return None
    value = summary.loc[model, column]
    if pd.isna(value):
        return None
    return float(value)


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
    saved_spreads = latest_spreads(model_pred)
    if saved_spreads["players"]:
        ng.spreads_path().write_text(json.dumps(saved_spreads, indent=2) + "\n")
    formula_pred = _formula_predictions(panel, weeks, cache)
    print(f"Formula predictions: {len(formula_pred)}", flush=True)
    ep = panel[panel["t"].isin(weeks)][["t", "element", "code", "ep_next"]].rename(columns={"ep_next": "pred"})
    ep["pred"] = pd.to_numeric(ep["pred"], errors="coerce").fillna(0)
    rankings = (
        (model_pred, "next-gameweek model"),
        (formula_pred, "repaired formula"),
        (ep, "ep_next"),
    )
    plain = _mean_scores(panel, rankings, use_spread=False)
    print("No penalty")
    print(plain.round(3).to_string())
    penalised = _mean_scores(panel, rankings, use_spread=True)
    print(f"Risk {REPLAY_RISK}")
    print(penalised.round(3).to_string())
    model_points = _mean_value(plain, "next-gameweek model", "points")
    formula_points = _mean_value(plain, "repaired formula", "points")
    risk_points = _mean_value(penalised, "next-gameweek model", "points")
    risk_formula = _mean_value(penalised, "repaired formula", "points")
    beats = bool(
        model_points is not None and formula_points is not None
        and risk_points is not None and risk_formula is not None
        and model_points > formula_points and risk_points > risk_formula
    )
    payload = {
        "gameweeks": int(plain.loc["next-gameweek model", "gameweeks"]) if "next-gameweek model" in plain.index else 0,
        "model_points": model_points,
        "formula_points": formula_points,
        "ep_next_points": _mean_value(plain, "ep_next", "points"),
        "model_rank_correlation": _mean_value(plain, "next-gameweek model", "rank_correlation"),
        "formula_rank_correlation": _mean_value(plain, "repaired formula", "rank_correlation"),
        "ep_next_rank_correlation": _mean_value(plain, "ep_next", "rank_correlation"),
        "model_rmse": _mean_value(plain, "next-gameweek model", "rmse"),
        "formula_rmse": _mean_value(plain, "repaired formula", "rmse"),
        "ep_next_rmse": _mean_value(plain, "ep_next", "rmse"),
        "model_risk_points": risk_points,
        "formula_risk_points": risk_formula,
        "ep_next_risk_points": _mean_value(penalised, "ep_next", "points"),
        "risk_factor": REPLAY_RISK,
        "model_beats_formula": beats,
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
            pieces.append(test[["t", "element", "code", "pos", "y"]].assign(pred=ng.predict_frame(model, test)))
    if not pieces:
        return pd.DataFrame(columns=["t", "element", "code", "pos", "y", "pred"])
    return pd.concat(pieces, ignore_index=True)


def price_tenths(cost: pd.Series) -> pd.Series:
    """Core Insights stores millions; the solver and vaastav use tenths."""
    values = pd.to_numeric(cost, errors="coerce")
    return values.where(values > 30, values * 10)


def best_squad(frame: pd.DataFrame, prediction: pd.Series, price: pd.Series, budget: float = 1000, spread: pd.Series | None = None, risk_factor: float = REPLAY_RISK):
    """Legal £100m squad. A passed spread subtracts the given share with version 3's formula."""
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
