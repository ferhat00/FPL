"""Next-gameweek points model.

One LightGBM regressor learns the points a player scores in a gameweek from
inputs known before that gameweek's deadline. The horizon projection predicts
each coming gameweek with that gameweek's fixtures and adds those predictions.

Bookmaker odds, FPL's ep_next and a separate playing-time model are not inputs.
They added nothing in the walk-forward test. Hand-set star multipliers are not
applied to these predictions.

History is cached under cache/nextgw and is not part of the repository.
Past seasons come from vaastav/Fantasy-Premier-League (2022/23 on). The
current season's match rows come from the FPL API element-summary history.
Weekly status comes from olbauday/FPL-Core-Insights.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

CACHE_DIR = Path("cache/nextgw")
VAASTAV_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
CURRENT_SEASON = "2026-27"
# Snapshot file GW k is the status known at that gameweek. It is joined to
# gameweek k+1 so a snapshot saved after a deadline cannot leak into that week.
CORE_SEASONS = (("2025-2026", 2025, 38), ("2026-2027", 2026, 38))
SHORT_NAMES = {
    "Ipswich Town": "Ipswich",
    "Hull City": "Hull",
    "Coventry City": "Coventry",
}
STAT_COLUMNS = [
    "minutes", "starts", "total_points", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "saves", "bonus", "bps", "influence", "creativity", "threat",
    "ict_index", "expected_goals", "expected_assists", "expected_goals_conceded",
    "defensive_contribution", "yellow_cards",
]
PER90_COLUMNS = [
    "total_points", "expected_goals", "expected_assists", "ict_index", "bps", "bonus",
    "saves", "defensive_contribution", "expected_goals_conceded", "goals_scored",
    "assists", "threat", "creativity",
]
LAG_COLUMNS = [
    "last_min", "n_hist", "min_rest5", "min_when", "pts3", "d_last", "pos",
    "l_value", "l_sel", "l_tb",
]
TEAM_COLUMNS = ["nfix", "home", "r_att", "r_def", "o_att", "o_def", "xf", "xa", "cs"]
AVAIL_COLUMNS = ["avail", "penalties_order", "corners_and_indirect_freekicks_order"]
EXCLUDED_INPUTS = ("ep_next", "lf", "lag", "cso")
# Seasons starting before 2024/25 are half weight. 2024/25 on is full weight.
FULL_WEIGHT_FROM = 2024
MODEL_PARAMS = {
    "n_estimators": 350,
    "learning_rate": 0.03,
    "num_leaves": 24,
    "min_child_samples": 80,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 5,
    "verbosity": -1,
    "random_state": 0,
    "n_jobs": 1,
}
# Reference window: gameweeks 3-38 of 2025/26 and 3-18 of 2026/27.
REPLAY_WEEKS = [(2025, 3, 38), (2026, 3, 18)]
RESULT_NAME = "fpl_nextgw_replay.json"


def cache_dir(root: Optional[Path] = None) -> Path:
    return Path(root) if root is not None else CACHE_DIR


def model_columns(frame: pd.DataFrame) -> list[str]:
    """Inputs used by the tested model. Odds and ep_next are never included."""
    history = [
        column for column in frame.columns
        if column.endswith(("_s", "_l", "_90s", "_90l")) and not column.startswith("s_")
    ]
    columns = history + [column for column in LAG_COLUMNS + TEAM_COLUMNS + AVAIL_COLUMNS if column in frame.columns or True]
    present = [column for column in columns if column in frame.columns]
    # Keep a stable order even when a synthetic frame is missing a rolling column.
    ordered = history + [column for column in LAG_COLUMNS + TEAM_COLUMNS + AVAIL_COLUMNS if column in present or column not in history]
    ordered = [column for column in dict.fromkeys(ordered) if column in frame.columns]
    banned = set(EXCLUDED_INPUTS) | {"y", "ymin"}
    leaked = banned & set(ordered)
    if leaked:
        raise ValueError(f"banned inputs in the model: {sorted(leaked)}")
    return ordered


def sample_weight(season_start: Iterable[int]) -> np.ndarray:
    years = np.asarray(list(season_start), dtype=float)
    return np.where(years >= FULL_WEIGHT_FROM, 1.0, 0.5)


def fit_regressor(train: pd.DataFrame, columns: Optional[list[str]] = None):
    """Fit one regressor on next-gameweek points. Older seasons count half."""
    import lightgbm as lgb

    columns = columns or model_columns(train)
    model = lgb.LGBMRegressor(**MODEL_PARAMS)
    weights = sample_weight(train["sidx"])
    model.fit(train[columns], train["y"], sample_weight=weights)
    model._fpl_columns = columns  # the columns this fit saw; predict must reuse them
    return model


def predict_frame(model, frame: pd.DataFrame) -> np.ndarray:
    columns = getattr(model, "_fpl_columns", None) or model_columns(frame)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"prediction frame is missing {missing}")
    return np.asarray(model.predict(frame[columns]), dtype=float)


def _short_name(name: str) -> str:
    return SHORT_NAMES.get(str(name), str(name))


def _as_home(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values.astype(int)
    text = values.astype(str).str.lower()
    return text.isin(["true", "1", "1.0"]).astype(int)


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    import requests

    # requests uses the certifi bundle. The system Python store has no issuer
    # for these public hosts, so urllib fails before any byte is saved.
    response = requests.get(url, timeout=60, headers={"User-Agent": "fpl-nextgw"})
    response.raise_for_status()
    path.write_bytes(response.content)


def _download_many(pairs: list[tuple[str, Path]], threads: int = 8) -> None:
    from concurrent.futures import ThreadPoolExecutor

    pending = [(url, path) for url, path in pairs if not (path.exists() and path.stat().st_size > 0)]
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(lambda item: _download(*item), pending))


def ensure_cache(root: Optional[Path] = None, current_season: str = CURRENT_SEASON) -> Path:
    """Download public history once and keep it on disk. Existing files are kept."""
    root = cache_dir(root)
    pairs = []
    for season in VAASTAV_SEASONS:
        base = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}"
        pairs.append((f"{base}/gws/merged_gw.csv", root / "vaastav" / f"{season}-merged_gw.csv"))
        pairs.append((f"{base}/players_raw.csv", root / "vaastav" / f"{season}-players_raw.csv"))
        pairs.append((f"{base}/teams.csv", root / "vaastav" / f"{season}-teams.csv"))
        pairs.append((f"{base}/fixtures.csv", root / "vaastav" / f"{season}-fixtures.csv"))
    for folder, _year, last in CORE_SEASONS:
        for gameweek in range(1, last + 1):
            url = (
                "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/"
                f"{folder}/By%20Gameweek/GW{gameweek}/playerstats.csv"
            )
            pairs.append((url, root / "core" / folder / f"GW{gameweek}.csv"))
    pairs.append(("https://fantasy.premierleague.com/api/bootstrap-static/", root / "api" / "bootstrap.json"))
    pairs.append(("https://fantasy.premierleague.com/api/fixtures/", root / "api" / "fixtures.json"))
    _download_many(pairs)
    bootstrap = json.loads((root / "api" / "bootstrap.json").read_text())
    summaries = [
        (
            f"https://fantasy.premierleague.com/api/element-summary/{element['id']}/",
            root / "api" / "es" / f"{element['id']}.json",
        )
        for element in bootstrap["elements"]
    ]
    _download_many(summaries)
    return root


def _read_vaastav(root: Path) -> pd.DataFrame:
    frames = []
    for season in VAASTAV_SEASONS:
        matches = pd.read_csv(root / "vaastav" / f"{season}-merged_gw.csv", low_memory=False)
        raw = pd.read_csv(
            root / "vaastav" / f"{season}-players_raw.csv",
            usecols=lambda column: column in {"id", "code", "element_type", "web_name"},
        )
        teams = pd.read_csv(root / "vaastav" / f"{season}-teams.csv")
        id_to_name = {int(row.id): _short_name(row.name) for row in teams.itertuples(index=False)}
        code_by_id = dict(zip(raw.id, raw.code))
        pos_by_id = dict(zip(raw.id, raw.element_type))
        name_by_id = dict(zip(raw.id, raw.web_name)) if "web_name" in raw.columns else {}
        matches = matches[matches.get("position", "MID") != "AM"].copy()
        matches["season"] = season
        matches["code"] = matches["element"].map(code_by_id)
        matches["pos"] = matches["element"].map(pos_by_id)
        if "position" in matches.columns:
            mapped = matches["position"].replace({"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4})
            matches["pos"] = pd.to_numeric(mapped, errors="coerce").fillna(matches["pos"])
        matches["team"] = matches["team"].map(_short_name)
        if "opponent_team" in matches.columns:
            matches["opp"] = matches["opponent_team"].map(id_to_name)
        matches["name"] = matches["element"].map(name_by_id)
        matches["round"] = matches["GW"] if "GW" in matches.columns else matches["round"]
        frames.append(matches)
    return pd.concat(frames, ignore_index=True)


def _read_api_history(root: Path, season: str = CURRENT_SEASON) -> pd.DataFrame:
    bootstrap = json.loads((root / "api" / "bootstrap.json").read_text())
    fixtures = {int(row["id"]): row for row in json.loads((root / "api" / "fixtures.json").read_text())}
    names = {int(team["id"]): _short_name(team["name"]) for team in bootstrap["teams"]}
    elements = {int(row["id"]): row for row in bootstrap["elements"]}
    rows = []
    folder = root / "api" / "es"
    if not folder.exists():
        return pd.DataFrame()
    for path in folder.glob("*.json"):
        payload = json.loads(path.read_text())
        player_id = int(path.stem)
        element = elements.get(player_id, {})
        for match in payload.get("history", []):
            fixture = fixtures.get(int(match["fixture"]))
            if fixture is None:
                continue
            home = bool(match.get("was_home"))
            team_id = fixture["team_h"] if home else fixture["team_a"]
            opp_id = fixture["team_a"] if home else fixture["team_h"]
            row = dict(match)
            row.update({
                "element": player_id,
                "code": element.get("code", player_id),
                "name": element.get("web_name", ""),
                "pos": element.get("element_type"),
                "team": names.get(int(team_id), str(team_id)),
                "opp": names.get(int(opp_id), str(opp_id)),
                "season": season,
                "round": match.get("round"),
            })
            rows.append(row)
    return pd.DataFrame(rows)


def load_matches(root: Optional[Path] = None) -> pd.DataFrame:
    root = cache_dir(root)
    frames = [_read_vaastav(root)]
    current = _read_api_history(root)
    if not current.empty:
        frames.append(current)
    matches = pd.concat(frames, ignore_index=True)
    return _standardise_matches(matches)


def _standardise_matches(matches: pd.DataFrame) -> pd.DataFrame:
    frame = matches.copy()
    for column in STAT_COLUMNS + ["value", "selected", "transfers_balance", "team_h_score", "team_a_score"]:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["was_home"] = _as_home(frame["was_home"]) if "was_home" in frame.columns else 0
    frame["kickoff_time"] = pd.to_datetime(frame.get("kickoff_time"), utc=True, errors="coerce")
    frame["season"] = frame["season"].astype(str)
    frame["sidx"] = frame["season"].str.slice(0, 4).astype(int)
    frame["round"] = pd.to_numeric(frame["round"], errors="coerce")
    frame["t"] = (frame["sidx"] * 100 + frame["round"]).astype("Int64")
    frame["team"] = frame["team"].map(_short_name)
    frame["opp"] = frame["opp"].map(_short_name)
    frame["pos"] = pd.to_numeric(frame["pos"], errors="coerce")
    frame = frame.dropna(subset=["code", "round", "element"])
    frame["code"] = pd.to_numeric(frame["code"], errors="coerce")
    frame["element"] = pd.to_numeric(frame["element"], errors="coerce")
    frame = frame.dropna(subset=["code", "element"])
    frame["code"] = frame["code"].astype(np.int64)
    frame["element"] = frame["element"].astype(np.int64)
    keys = ["season", "element", "fixture"] if "fixture" in frame.columns else ["season", "element", "t", "opp"]
    frame = frame.drop_duplicates(keys)
    return frame.sort_values(["code", "kickoff_time", "t"]).reset_index(drop=True)


def _rolling_state(matches: pd.DataFrame) -> pd.DataFrame:
    """State after each match. The panel then keeps only a strictly earlier state."""
    frame = matches
    grouped = frame.groupby("code", sort=False)
    rolled = {}
    for half_life, suffix in ((3, "s"), (12, "l")):
        for column in STAT_COLUMNS:
            values = frame[column].fillna(0)
            rolled[f"{column}_{suffix}"] = values.groupby(frame["code"]).transform(
                lambda series: series.ewm(halflife=half_life, adjust=True).mean()
            )
    state = pd.DataFrame(rolled)
    played = frame["minutes"].where(frame["minutes"] > 0)
    state["last_min"] = frame["minutes"]
    state["n_hist"] = grouped.cumcount() + 1
    state["min_rest5"] = grouped["minutes"].transform(lambda series: series.rolling(5, min_periods=1).mean())
    state["min_when"] = played.groupby(frame["code"]).transform(
        lambda series: series.ewm(halflife=6, ignore_na=True).mean()
    )
    state["pts3"] = grouped["total_points"].transform(lambda series: series.rolling(3, min_periods=1).mean())
    # The +8 and +15 keep a one-minute cameo from looking like a per-90 star.
    for column in PER90_COLUMNS:
        state[f"{column}_90l"] = state[f"{column}_l"] * 90 / (state["minutes_l"] + 8)
        state[f"{column}_90s"] = state[f"{column}_s"] * 90 / (state["minutes_s"] + 15)
    state["code"] = frame["code"].values
    state["t"] = frame["t"].values
    state["l_value"] = frame["value"].values
    state["l_sel"] = frame["selected"].values
    state["l_tb"] = frame["transfers_balance"].values
    return state.groupby(["code", "t"], as_index=False).last()


def _team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    frame = matches.copy()
    frame["gf"] = np.where(frame["was_home"] == 1, frame["team_h_score"], frame["team_a_score"])
    frame["ga"] = np.where(frame["was_home"] == 1, frame["team_a_score"], frame["team_h_score"])
    grouped = frame.groupby(
        ["season", "sidx", "round", "t", "team", "opp", "fixture", "was_home", "kickoff_time"],
        as_index=False,
        dropna=False,
    )
    table = grouped.agg(xg=("expected_goals", "sum"), gf=("gf", "first"), ga=("ga", "first"))
    conceded = table[["season", "fixture", "team", "xg"]].rename(columns={"team": "opp", "xg": "xga"})
    table = table.merge(conceded, on=["season", "fixture", "opp"], how="left")
    return table.sort_values("kickoff_time")


def ratings_before(team_matches: pd.DataFrame) -> pd.DataFrame:
    """Attack and defence ratings known before each team-gameweek, from earlier matches only."""
    table = team_matches.copy()
    table["att"] = 0.7 * table["xg"].fillna(0) + 0.3 * table["gf"].fillna(0)
    table["dfn"] = 0.7 * table["xga"].fillna(0) + 0.3 * table["ga"].fillna(0)
    rows = []
    prior_attack, prior_defence, prior_matches = 1.25, 1.55, 5
    for team, group in table.groupby("team"):
        group = group.sort_values("kickoff_time")
        for moment in group["t"].unique():
            earlier = group[group["t"] < moment]
            if earlier.empty:
                rows.append((team, moment, prior_attack, prior_defence))
                continue
            weights = 0.94 ** np.arange(len(earlier))[::-1]
            rows.append((
                team,
                moment,
                (np.dot(weights, earlier["att"]) + prior_matches * prior_attack) / (weights.sum() + prior_matches),
                (np.dot(weights, earlier["dfn"]) + prior_matches * prior_defence) / (weights.sum() + prior_matches),
            ))
    return pd.DataFrame(rows, columns=["team", "t", "r_att", "r_def"])


def team_gameweek_features(team_matches: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    table = team_matches.merge(ratings, on=["team", "t"], how="left")
    opponent = ratings.rename(columns={"team": "opp", "r_att": "o_att", "r_def": "o_def"})
    table = table.merge(opponent, on=["opp", "t"], how="left")
    table["r_att"] = table["r_att"].fillna(1.25)
    table["o_att"] = table["o_att"].fillna(1.25)
    table["r_def"] = table["r_def"].fillna(1.55)
    table["o_def"] = table["o_def"].fillna(1.55)
    home = np.where(table["was_home"] == 1, 1.1, 0.9)
    away = np.where(table["was_home"] == 1, 0.9, 1.1)
    table["xf"] = table["r_att"] * table["o_def"] / 1.45 * home
    table["xa"] = table["o_att"] * table["r_def"] / 1.45 * away
    table["cs"] = np.exp(-table["xa"])
    return table.groupby(["t", "team"], as_index=False).agg(
        nfix=("fixture", "size"),
        home=("was_home", "mean"),
        r_att=("r_att", "mean"),
        r_def=("r_def", "mean"),
        o_att=("o_att", "mean"),
        o_def=("o_def", "mean"),
        xf=("xf", "sum"),
        xa=("xa", "mean"),
        cs=("cs", "sum"),
    )


def _snapshots(root: Path) -> pd.DataFrame:
    frames = []
    keep = [
        "id", "status", "chance_of_playing_next_round", "ep_next", "form",
        "selected_by_percent", "now_cost", "penalties_order",
        "corners_and_indirect_freekicks_order",
    ]
    for folder, year, last in CORE_SEASONS:
        for gameweek in range(1, last + 1):
            path = root / "core" / folder / f"GW{gameweek}.csv"
            if not path.exists():
                continue
            snap = pd.read_csv(path, low_memory=False)
            snap = snap.reindex(columns=keep)
            snap["t"] = year * 100 + gameweek + 1
            frames.append(snap)
    if not frames:
        return pd.DataFrame(columns=keep + ["t", "element", "avail"])
    snaps = pd.concat(frames, ignore_index=True).rename(columns={"id": "element"})
    snaps = snaps.drop_duplicates(["t", "element"])
    chance = pd.to_numeric(snaps["chance_of_playing_next_round"], errors="coerce")
    status = snaps["status"].astype(str)
    snaps["avail"] = np.where(status.eq("a"), 1.0, np.where(status.eq("d"), chance.fillna(50) / 100, 0.0))
    for column in ("penalties_order", "corners_and_indirect_freekicks_order", "ep_next", "now_cost"):
        snaps[column] = pd.to_numeric(snaps[column], errors="coerce")
    return snaps


def build_panel(matches: pd.DataFrame, snapshots: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per player per gameweek. Features are the state before that gameweek."""
    matches = _standardise_matches(matches) if "sidx" not in matches.columns else matches
    state = _rolling_state(matches)
    labels = matches.groupby(["season", "sidx", "round", "t", "element", "code", "pos", "team"], as_index=False).agg(
        name=("name", "first"),
        y=("total_points", "sum"),
        ymin=("minutes", "sum"),
    )
    state = state.sort_values("t")
    labels = labels.sort_values("t")
    state = state.rename(columns={"t": "t_state"})
    panel = pd.merge_asof(
        labels,
        state,
        left_on="t",
        right_on="t_state",
        by="code",
        allow_exact_matches=False,
    )
    team_matches = _team_matches(matches)
    ratings = ratings_before(team_matches)
    features = team_gameweek_features(team_matches, ratings)
    panel = panel.merge(features, on=["t", "team"], how="left")
    if snapshots is not None and not snapshots.empty:
        panel = panel.merge(
            snapshots.drop(columns=[column for column in ("status", "chance_of_playing_next_round") if column in snapshots.columns]),
            on=["t", "element"],
            how="left",
        )
    else:
        for column in AVAIL_COLUMNS + ["ep_next"]:
            panel[column] = np.nan
    panel["d_last"] = panel["t"] - panel["t_state"]
    return panel


def load_panel(root: Optional[Path] = None, refresh: bool = False) -> pd.DataFrame:
    root = cache_dir(root)
    path = root / "panel.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    matches = load_matches(root)
    panel = build_panel(matches, _snapshots(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(path, index=False)
    return panel


def _upcoming_schedule(root: Path, horizon: int) -> list[pd.DataFrame]:
    """One frame per coming gameweek: team, opp, was_home. Known from the fixture list."""
    bootstrap = json.loads((root / "api" / "bootstrap.json").read_text())
    fixtures = json.loads((root / "api" / "fixtures.json").read_text())
    names = {int(team["id"]): _short_name(team["name"]) for team in bootstrap["teams"]}
    coming = sorted({int(row["event"]) for row in fixtures if row.get("event") is not None and not row.get("finished")})
    frames = []
    for event in coming[:horizon]:
        rows = []
        for fixture in fixtures:
            if fixture.get("event") != event or fixture.get("finished"):
                continue
            rows.append({"team": names[int(fixture["team_h"])], "opp": names[int(fixture["team_a"])], "was_home": 1})
            rows.append({"team": names[int(fixture["team_a"])], "opp": names[int(fixture["team_h"])], "was_home": 0})
        frames.append(pd.DataFrame(rows))
    return frames


def project_current(players: pd.DataFrame, horizon: int, root: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Rank the live squad with the next-gameweek model. None if history is not cached.

    Predictions are the model's own output. Hand-set multipliers are not applied.
    """
    root = cache_dir(root)
    if not (root / "api" / "bootstrap.json").exists() or not (root / "vaastav").exists():
        return None
    panel = load_panel(root)
    labeled = panel[panel["y"].notna() & (panel["n_hist"].notna() | panel["avail"].notna())]
    if labeled.empty:
        return None
    columns = model_columns(labeled)
    model = fit_regressor(labeled, columns)
    latest = panel.sort_values("t").groupby("code").last().reset_index()
    work = players.copy()
    if "pos" not in work.columns and "position" in work.columns:
        work["pos"] = work["position"]
    id_column = "player_id" if "player_id" in work.columns else "id"
    if "code" not in work.columns:
        bootstrap = json.loads((root / "api" / "bootstrap.json").read_text())
        code_by_id = {int(row["id"]): int(row["code"]) for row in bootstrap["elements"]}
        work["code"] = work[id_column].map(code_by_id)
    work["code"] = pd.to_numeric(work["code"], errors="coerce")
    base = work[["code"]].merge(latest, on="code", how="left", suffixes=("", "_hist"))
    if "team_name" in work.columns:
        base["team"] = work["team_name"].map(_short_name).to_numpy()
    if "pos" in work.columns:
        mapped = work["pos"].replace({"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4})
        base["pos"] = pd.to_numeric(mapped, errors="coerce").to_numpy()
    if "status" in work.columns:
        chance = pd.to_numeric(work["chance_of_playing_next_round"], errors="coerce") if "chance_of_playing_next_round" in work.columns else pd.Series(np.nan, index=work.index)
        status = work["status"].astype(str)
        base["avail"] = np.where(status.eq("a"), 1.0, np.where(status.eq("d"), chance.fillna(50).to_numpy() / 100, 0.0))
    for order_name in ("penalties_order", "corners_and_indirect_freekicks_order"):
        if order_name in work.columns:
            base[order_name] = pd.to_numeric(work[order_name], errors="coerce").to_numpy()
    for column in columns:
        if column not in base.columns:
            base[column] = np.nan
    schedule = _upcoming_schedule(root, horizon)
    ratings = ratings_before(_team_matches(load_matches(root)))
    fixture_rows = [fixture_features_for(frame, ratings) for frame in schedule if not frame.empty]
    if not fixture_rows:
        per_gameweek = predict_frame(model, base)
        horizon_points = per_gameweek
    else:
        per_gameweek = horizon_sum(model, base, fixture_rows[:1])
        horizon_points = horizon_sum(model, base, fixture_rows)
    ranked = players.copy()
    ranked["proj_per_match"] = per_gameweek
    ranked["proj_horizon"] = horizon_points
    ranked["proj_std"] = 0.0
    return ranked


def walk_forward(panel: pd.DataFrame, weeks: Optional[list[int]] = None) -> pd.DataFrame:
    """Refit every three gameweeks on rows strictly before the block. No shuffle."""
    frame = panel[panel["n_hist"].notna() | panel["avail"].notna()].copy()
    if weeks is None:
        moments = sorted(moment for moment in frame["t"].unique() if int(moment) >= 202503 and int(moment) % 100 >= 3)
    else:
        moments = list(weeks)
    columns = model_columns(frame)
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
            model = fit_regressor(train, columns)
            pieces.append(test[["t", "element", "y"]].assign(pred=predict_frame(model, test)))
    if not pieces:
        return pd.DataFrame(columns=["t", "element", "y", "pred"])
    return pd.concat(pieces, ignore_index=True)


def horizon_sum(model, base: pd.DataFrame, fixture_rows: list[pd.DataFrame]) -> np.ndarray:
    """Predict each coming gameweek with its own fixtures and add them up.

    Player inputs stay as they were at the deadline. Only the fixture inputs change.
    A club with no fixture that gameweek scores 0, which is a blank.
    """
    columns = list(getattr(model, "_fpl_columns", model_columns(base)))
    total = np.zeros(len(base), dtype=float)
    for fixtures in fixture_rows:
        rows = base.drop(columns=[column for column in TEAM_COLUMNS if column in base.columns], errors="ignore")
        rows = rows.merge(fixtures, on="team", how="left")
        for column in columns:
            if column not in rows.columns:
                rows[column] = np.nan
        predicted = np.asarray(model.predict(rows[columns]), dtype=float)
        predicted = np.where(rows["nfix"].isna(), 0.0, predicted)
        total += predicted
    return total


def fixture_features_for(schedule: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Team-gameweek fixture inputs from a schedule known before the deadline."""
    table = schedule.copy()
    latest = ratings.sort_values("t").groupby("team").last()[["r_att", "r_def"]] if not ratings.empty else pd.DataFrame(columns=["r_att", "r_def"])
    table = table.join(latest, on="team")
    opponent = latest.rename(columns={"r_att": "o_att", "r_def": "o_def"})
    table = table.join(opponent, on="opp")
    for column, fill in (("r_att", 1.25), ("o_att", 1.25), ("r_def", 1.55), ("o_def", 1.55)):
        table[column] = table[column].fillna(fill)
    home = np.where(table["was_home"] == 1, 1.1, 0.9)
    away = np.where(table["was_home"] == 1, 0.9, 1.1)
    table["xf"] = table["r_att"] * table["o_def"] / 1.45 * home
    table["xa"] = table["o_att"] * table["r_def"] / 1.45 * away
    table["cs"] = np.exp(-table["xa"])
    return table.groupby("team", as_index=False).agg(
        nfix=("opp", "size"),
        home=("was_home", "mean"),
        r_att=("r_att", "mean"),
        r_def=("r_def", "mean"),
        o_att=("o_att", "mean"),
        o_def=("o_def", "mean"),
        xf=("xf", "sum"),
        xa=("xa", "mean"),
        cs=("cs", "sum"),
    )


def replay_result_path() -> Path:
    return Path(__file__).resolve().parent / RESULT_NAME


def model_is_default(path: Optional[Path] = None) -> bool:
    """True only after the project's replay scored the model above the repaired formula."""
    file = path or replay_result_path()
    if not file.exists():
        return False
    payload = json.loads(file.read_text())
    return bool(payload.get("model_beats_formula"))


def price_tenths(cost: pd.Series) -> pd.Series:
    """Core Insights stores millions; the solver and vaastav use tenths."""
    values = pd.to_numeric(cost, errors="coerce")
    return values.where(values > 30, values * 10)


def best_squad(frame: pd.DataFrame, prediction: pd.Series, price: pd.Series, budget: float = 1000):
    """Legal £100m squad. The objective is predicted points, with a small bench weight."""
    import pulp

    work = frame.copy()
    work["p"] = np.asarray(prediction, dtype=float)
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
    for club in set(clubs.values()):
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
