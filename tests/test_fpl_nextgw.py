"""Next-gameweek model. No network: every row is synthetic.

Intent: the approved model. The label is points in the gameweek being predicted,
inputs stop before that deadline, and the new predictions are not hand-set
multipliers. Source: the approved build for the next-gameweek model, and the
review of the live ranking.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fpl_nextgw as ng

sys.path.insert(0, "scripts")
import replay_nextgw  # noqa: E402


def _match(code, element, gameweek, points, minutes, goals=0, xg=0.2, team="Burnley", opp="Arsenal", home=1, season="2024-25", pos=3, fixture=None):
    return {
        "season": season,
        "round": gameweek,
        "element": element,
        "code": code,
        "name": f"P{code}",
        "pos": pos,
        "team": team,
        "opp": opp,
        "was_home": home,
        "fixture": fixture if fixture is not None else gameweek * 10 + home,
        "kickoff_time": f"2024-08-{gameweek:02d}T14:00:00Z",
        "value": 55,
        "selected": 1000,
        "transfers_balance": 10,
        "team_h_score": 1,
        "team_a_score": 0,
        "minutes": minutes,
        "starts": 1 if minutes >= 60 else 0,
        "total_points": points,
        "goals_scored": goals,
        "assists": 0,
        "clean_sheets": 0,
        "goals_conceded": 1,
        "saves": 0,
        "bonus": 0,
        "bps": points,
        "influence": 10,
        "creativity": 5,
        "threat": 8,
        "ict_index": 4,
        "expected_goals": xg,
        "expected_assists": 0.1,
        "expected_goals_conceded": 1.0,
        "defensive_contribution": 2,
        "yellow_cards": 0,
    }


def _panel():
    rows = [
        _match(1, 10, 1, points=2, minutes=90, xg=0.1),
        _match(1, 10, 2, points=9, minutes=90, xg=1.5, fixture=21),
        _match(2, 11, 2, points=50, minutes=90, xg=2.0, team="Arsenal", opp="Burnley", home=0, fixture=21),
        _match(1, 10, 3, points=1, minutes=90, xg=0.2, fixture=31),
    ]
    return ng.build_panel(pd.DataFrame(rows), snapshots=None)


def _install_cache(root: Path, points=((1, 2, 0.1), (2, 9, 1.5))) -> None:
    """A complete cache small enough for project_current, with no network."""
    vaastav = root / "vaastav"
    vaastav.mkdir(parents=True)
    columns = [
        "position", "element", "team", "opponent_team", "GW", "was_home", "fixture",
        "kickoff_time", "value", "selected", "transfers_balance", "team_h_score", "team_a_score",
    ] + ng.STAT_COLUMNS
    rows = []
    for gameweek, points_scored, expected_goals in points:
        row = {column: 0 for column in columns}
        row.update(
            position="MID", element=10, team="Burnley", opponent_team=2, GW=gameweek,
            was_home=True, fixture=gameweek * 10, kickoff_time=f"2024-08-{gameweek:02d}T14:00:00Z",
            value=55, selected=1000, transfers_balance=10, team_h_score=1, team_a_score=0,
            minutes=90, total_points=points_scored, expected_goals=expected_goals, starts=1,
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(vaastav / "2024-25-merged_gw.csv", index=False)
    empty = pd.DataFrame(columns=columns)
    for season in ng.VAASTAV_SEASONS:
        if season != "2024-25":
            empty.to_csv(vaastav / f"{season}-merged_gw.csv", index=False)
        pd.DataFrame({"id": [10], "code": [1], "element_type": [3], "web_name": ["P1"]}).to_csv(
            vaastav / f"{season}-players_raw.csv", index=False
        )
        pd.DataFrame({"id": [1, 2], "name": ["Burnley", "Arsenal"]}).to_csv(
            vaastav / f"{season}-teams.csv", index=False
        )
        pd.DataFrame({"event": [4], "team_h": [1], "team_a": [2], "finished": [False]}).to_csv(
            vaastav / f"{season}-fixtures.csv", index=False
        )
    api = root / "api"
    api.mkdir()
    (api / "bootstrap.json").write_text(json.dumps({
        "teams": [{"id": 1, "name": "Burnley"}, {"id": 2, "name": "Arsenal"}],
        "elements": [{"id": 10, "code": 1, "web_name": "P1", "element_type": 3}],
        "events": [
            {"id": 3, "finished": False, "deadline_time": "2020-01-01T00:00:00Z"},
            {"id": 4, "finished": False, "deadline_time": "2099-01-01T00:00:00Z"},
        ],
    }))
    fixtures = json.dumps([
        {"id": 30, "event": 3, "finished": False, "team_h": 1, "team_a": 2},
        {"id": 40, "event": 4, "finished": False, "team_h": 1, "team_a": 2},
    ])
    (api / "fixtures.json").write_text(fixtures)
    (api / "schedule.json").write_text(fixtures)


def test_fit_uses_the_same_rows_whatever_their_order():
    rows = 400
    draw = np.random.default_rng(0)
    frame = pd.DataFrame({
        "t": np.repeat(np.arange(202401, 202411), rows // 10),
        "element": np.tile(np.arange(rows // 10), 10),
        "sidx": np.full(rows, 2024),
        "y": draw.normal(4, 2, rows),
        "n_hist": draw.normal(10, 3, rows),
        "pts3": draw.normal(4, 1, rows),
    })
    hold = frame.iloc[[3]]
    columns = ["n_hist", "pts3"]
    first = ng.fit_regressor(frame.sample(frac=1, random_state=1), columns)
    second = ng.fit_regressor(frame.sample(frac=1, random_state=2), columns)
    assert float(ng.predict_frame(first, hold)[0]) == float(ng.predict_frame(second, hold)[0])


def test_label_is_next_gameweek_points(monkeypatch):
    captured = {}

    class _Regressor:
        def __init__(self, **kwargs):
            captured["params"] = kwargs

        def fit(self, matrix, label, sample_weight=None):
            captured["label"] = np.asarray(label)
            captured["columns"] = list(matrix.columns)
            return self

        def predict(self, matrix):
            return np.zeros(len(matrix))

    monkeypatch.setattr("lightgbm.LGBMRegressor", _Regressor)
    train = _panel().dropna(subset=["n_hist"])
    ng.fit_regressor(train)
    assert list(captured["label"]) == list(train["y"])
    assert 9 in captured["label"]
    target = train[(train["code"] == 1) & (train["round"] == 2)].iloc[0]
    assert target["y"] == 9
    assert "y" not in captured["columns"]
    assert captured["params"]["n_estimators"] == 350


def test_inputs_exclude_the_target_gameweek():
    panel = _panel()
    target = panel[(panel["code"] == 1) & (panel["round"] == 2)].iloc[0]
    assert target["y"] == 9
    assert target["total_points_s"] == pytest.approx(2.0)
    assert target["expected_goals_s"] == pytest.approx(0.1)
    assert target["minutes_s"] == pytest.approx(90.0)
    assert target["n_hist"] == 1
    columns = ng.model_columns(panel)
    for name in ("y", "ymin", "ep_next", "lf", "lag", "cso"):
        assert name not in columns
    for name in (
        "minutes_s", "minutes_l", "total_points_90s", "expected_goals_90l",
        "ict_index_s", "bonus_s", "defensive_contribution_l", "pos", "l_value",
        "l_sel", "nfix", "home", "r_att", "o_def", "avail", "penalties_order",
    ):
        assert name in columns
    assert pd.isna(target["avail"])
    assert pd.isna(target["penalties_order"])


def test_named_inputs_and_no_excluded_sources():
    panel = _panel()
    columns = ng.model_columns(panel)
    assert "total_points_s" in columns
    assert "nfix" in columns
    assert "r_att" in columns
    assert "o_att" in columns
    assert "penalties_order" in columns
    assert pd.isna(panel["penalties_order"]).all()
    assert "ep_next" not in columns
    assert "lf" not in columns
    assert "lag" not in columns
    assert "cso" not in columns
    assert ng.MODEL_PARAMS["n_estimators"] == 350
    assert ng.MODEL_PARAMS["learning_rate"] == 0.03
    assert ng.MODEL_PARAMS["num_leaves"] == 24
    weights = ng.sample_weight([2022, 2023, 2024, 2025])
    assert list(weights) == [0.5, 0.5, 1.0, 1.0]


def _element(player_id, position, team, web_name, status="a", chance=None, cost=50):
    return {
        "id": player_id,
        "web_name": web_name,
        "first_name": "A",
        "second_name": web_name,
        "element_type": position,
        "team": team,
        "now_cost": cost,
        "status": status,
        "chance_of_playing_next_round": chance,
        "minutes": 900,
        "total_points": 40,
        "points_per_game": 4.0,
        "form": "5.0",
        "selected_by_percent": 10.0,
        "influence": 10,
        "creativity": 10,
        "threat": 10,
        "ict_index": 20,
        "ep_next": 4.0,
        "ep_this": 4.0,
        "code": player_id,
    }


def test_model_spec_and_no_hand_set_multipliers(tmp_path, monkeypatch):
    import lightgbm as lgb
    import fpl_optimizer_v3 as v3

    train = _panel().dropna(subset=["n_hist"])
    train = pd.concat([train] * 40, ignore_index=True)
    model = ng.fit_regressor(train)
    assert isinstance(model, lgb.LGBMRegressor)
    assert model.get_params()["n_estimators"] == 350
    assert model.get_params()["learning_rate"] == 0.03
    assert model.get_params()["num_leaves"] == 24

    _install_cache(tmp_path)

    class _Five:
        _fpl_columns = ["pos"]

        def predict(self, frame):
            return np.full(len(frame), 5.0)

    monkeypatch.setattr(ng, "fit_regressor", lambda *args, **kwargs: _Five())
    monkeypatch.setattr(ng, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(ng, "ensure_cache", lambda root=None: tmp_path)
    monkeypatch.setattr(ng, "model_is_default", lambda path=None: True)
    positions = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
    teams = [1, 2, 1, 2, 3, 3, 4, 3, 2, 1, 4, 5, 4, 5, 5, 1]
    names = ["A", "B", "C", "D", "E", "F", "G", "Haaland", "I", "J", "K", "L", "M", "N", "O", "Hurt"]
    elements = [
        _element(index + 1, position, team, name, status="i" if name == "Hurt" else "a", chance=0 if name == "Hurt" else None)
        for index, (position, team, name) in enumerate(zip(positions, teams, names))
    ]
    club_names = ["Burnley", "Arsenal", "Man City", "Chelsea", "Liverpool"]
    bootstrap = {
        "elements": elements,
        "teams": [{"id": index + 1, "name": name, "short_name": name[:3].upper()} for index, name in enumerate(club_names)],
        "element_types": [
            {"id": 1, "singular_name_short": "GKP"},
            {"id": 2, "singular_name_short": "DEF"},
            {"id": 3, "singular_name_short": "MID"},
            {"id": 4, "singular_name_short": "FWD"},
        ],
    }
    (tmp_path / "api" / "bootstrap.json").write_text(json.dumps({
        "teams": [{"id": index + 1, "name": name} for index, name in enumerate(club_names)],
        "elements": [{"id": 10, "code": 1}],
        "events": [{"id": 4, "finished": False, "deadline_time": "2099-01-01T00:00:00Z"}],
    }))
    fixtures = json.dumps([
        {"id": 40, "event": 4, "finished": False, "team_h": 1, "team_a": 2},
        {"id": 41, "event": 4, "finished": False, "team_h": 3, "team_a": 4},
        {"id": 42, "event": 4, "finished": False, "team_h": 5, "team_a": 1},
    ])
    (tmp_path / "api" / "fixtures.json").write_text(fixtures)
    (tmp_path / "api" / "schedule.json").write_text(fixtures)
    prepared = v3.prepare_players_enhanced(bootstrap, {})
    direct = ng.project_current(prepared, horizon=2, root=tmp_path)
    engineer = v3.AdvancedFeatureEngineer(bootstrap, pd.DataFrame(), {})
    projected = v3.run_ml_prediction(prepared, engineer, horizon=2, gameweeks=18)
    assert float(projected["proj_per_match"].iloc[0]) == pytest.approx(float(direct["proj_per_match"].iloc[0]))
    featured = engineer.engineer_features(prepared)
    haaland = featured[featured["web_name"] == "Haaland"].iloc[0]
    multiplier = (
        float(haaland["premium_bias"]) * 0.4
        + float(haaland["popularity_bias"]) * 0.3
        + float(haaland["elite_team_bias"]) * 0.3
    )
    assert multiplier > 1.2
    ranked_haaland = projected[projected["web_name"] == "Haaland"].iloc[0]
    raw = float(direct[direct["web_name"] == "Haaland"]["proj_per_match"].iloc[0])
    assert float(ranked_haaland["proj_per_match"]) == pytest.approx(raw)
    assert float(ranked_haaland["proj_per_match"]) != pytest.approx(raw * multiplier)
    assert "availability_score" in projected.columns
    assert "form_numeric" in projected.columns
    hurt = projected[projected["web_name"] == "Hurt"].iloc[0]
    assert float(hurt["availability_score"]) <= 0.1
    solution = v3.RiskAwareOptimizer(0.3).solve_optimal_squad(projected, budget_m=100.0)
    assert len(solution["picked"]) == 15
    assert "Hurt" not in set(projected.loc[projected["player_id"].isin(solution["picked"]), "web_name"])
    roster, _summary = v3.format_output_enhanced(projected, solution, horizon=2)
    saved = tmp_path / "squad.csv"
    roster[["player_id", "display_name", "availability_score", "form_numeric", "starting", "captain"]].to_csv(saved, index=False)
    loaded = pd.read_csv(saved)
    assert len(loaded) == 15
    assert loaded["availability_score"].min() > 0.1


def test_project_current_uses_the_newest_finished_match(tmp_path, monkeypatch):
    _install_cache(tmp_path)

    class _Echo:
        _fpl_columns = ["total_points_s"]

        def predict(self, frame):
            return frame["total_points_s"].to_numpy(dtype=float)

    monkeypatch.setattr(ng, "fit_regressor", lambda *args, **kwargs: _Echo())
    players = pd.DataFrame({
        "player_id": [10],
        "code": [1],
        "pos": ["MID"],
        "team_name": ["Burnley"],
        "status": ["a"],
        "penalties_order": [0],
        "corners_and_indirect_freekicks_order": [0],
    })
    ranked = ng.project_current(players, horizon=1, root=tmp_path)
    # Worked out from the two finished matches, not from the panel row before the second.
    expected = float(pd.Series([2.0, 9.0]).ewm(halflife=3, adjust=True).mean().iloc[-1])
    assert ranked is not None
    assert float(ranked["proj_per_match"].iloc[0]) == pytest.approx(expected)
    assert expected != pytest.approx(2.0)


def test_penalty_order_zero_is_blank(tmp_path, monkeypatch):
    _install_cache(tmp_path)
    seen = {}

    class _Echo:
        _fpl_columns = ["penalties_order", "corners_and_indirect_freekicks_order"]

        def predict(self, frame):
            seen["penalties"] = frame["penalties_order"].tolist()
            seen["corners"] = frame["corners_and_indirect_freekicks_order"].tolist()
            return frame["penalties_order"].fillna(-1).to_numpy(dtype=float)

    monkeypatch.setattr(ng, "fit_regressor", lambda *args, **kwargs: _Echo())
    # The notebook's fetch fills a blank number with 0 before this call.
    players = pd.DataFrame({
        "player_id": [10, 11],
        "code": [1, 2],
        "pos": ["MID", "MID"],
        "team_name": ["Burnley", "Burnley"],
        "status": ["a", "a"],
        "penalties_order": [0, 1],
        "corners_and_indirect_freekicks_order": [0.0, 2],
        "now_cost": [0, 55],
        "form": [0, 5],
    })
    ranked = ng.project_current(players, horizon=1, root=tmp_path)
    assert seen["penalties"][0] != 0
    assert pd.isna(seen["penalties"][0])
    assert seen["penalties"][1] == 1
    assert pd.isna(seen["corners"][0])
    assert seen["corners"][1] == 2
    assert float(ranked["proj_per_match"].iloc[0]) == pytest.approx(-1.0)
    assert float(ranked["proj_per_match"].iloc[1]) == pytest.approx(1.0)


def test_unfinished_history_is_not_a_score(tmp_path):
    api = tmp_path / "api"
    (api / "es").mkdir(parents=True)
    (api / "bootstrap.json").write_text(json.dumps({
        "teams": [{"id": 1, "name": "Burnley"}, {"id": 2, "name": "Arsenal"}],
        "elements": [{"id": 10, "code": 1, "web_name": "P1", "element_type": 3}],
    }))
    (api / "fixtures.json").write_text(json.dumps([
        {"id": 1, "finished": True, "team_h": 1, "team_a": 2},
        {"id": 2, "finished": False, "team_h": 1, "team_a": 2},
    ]))
    (api / "es" / "10.json").write_text(json.dumps({"history": [
        {"fixture": 1, "was_home": True, "round": 1, "minutes": 90, "total_points": 6},
        {"fixture": 2, "was_home": True, "round": 2, "minutes": 0, "total_points": 0},
    ]}))
    history = ng._read_api_history(tmp_path)
    assert list(history["round"]) == [1]
    assert int(history["total_points"].iloc[0]) == 6


def test_horizon_starts_at_the_next_deadline(tmp_path):
    _install_cache(tmp_path)
    schedule = ng._upcoming_schedule(tmp_path, horizon=1)
    assert len(schedule) == 1
    # Gameweek 3's deadline is in the past and its fixture is unfinished. It is not next.
    assert schedule[0]["team"].tolist() == ["Burnley", "Arsenal"]
    passed = ng._coming_events(json.loads((tmp_path / "api" / "bootstrap.json").read_text()))
    assert passed[0] == 4
    assert 3 not in passed


def test_current_season_cache_refreshes_when_a_gameweek_finishes(tmp_path, monkeypatch):
    state = {"finished": False}
    calls = []

    def fetch(url):
        calls.append(url)
        if "bootstrap-static" in url:
            events = [{"id": 1, "finished": True, "deadline_time": "2020-01-01T00:00:00Z"}] if state["finished"] else []
            return json.dumps({"elements": [{"id": 7}], "events": events, "teams": []}).encode()
        if url.endswith("fixtures/"):
            return b"[]"
        if "element-summary" in url:
            return b"{}"
        return b"id\n"

    def load_panel(root=None, refresh=False):
        path = ng.cache_dir(root) / "panel.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t": [1]}).to_parquet(path)
        return pd.read_parquet(path)

    monkeypatch.setattr(ng, "VAASTAV_SEASONS", ("2025-26",))
    monkeypatch.setattr(ng, "CORE_SEASONS", (("2025-2026", 2025, 1), ("2026-2027", 2026, 1)))
    monkeypatch.setattr(ng, "_fetch", fetch)
    monkeypatch.setattr(ng, "load_panel", load_panel)
    ng.ensure_cache(tmp_path)
    after_first = len(calls)
    saved_history = (tmp_path / "api" / "fixtures.json").read_bytes()
    ng.ensure_cache(tmp_path)
    # Bootstrap, to see whether a gameweek finished, and the coming schedule.
    assert len(calls) == after_first + 2
    assert calls[-1].endswith("fixtures/")
    assert (tmp_path / "api" / "fixtures.json").read_bytes() == saved_history
    assert not list(tmp_path.rglob("*.part"))
    state["finished"] = True
    ng.ensure_cache(tmp_path)
    assert sum(url.endswith("fixtures/") for url in calls) >= 2
    assert (tmp_path / "api" / "es" / "7.json").exists()
    assert not list(tmp_path.rglob("*.part"))


def test_coming_schedule_refreshes_without_rewriting_saved_history(tmp_path, monkeypatch):
    state = {"moved": False}

    def fetch(url):
        if "bootstrap-static" in url:
            return json.dumps({
                "elements": [{"id": 10, "code": 1, "web_name": "P", "element_type": 3}],
                "teams": [{"id": 1, "name": "Burnley"}, {"id": 2, "name": "Arsenal"}],
                "events": [
                    {"id": 1, "finished": True, "deadline_time": "2020-01-01T00:00:00Z"},
                    {"id": 4, "finished": False, "deadline_time": "2099-01-01T00:00:00Z"},
                    {"id": 5, "finished": False, "deadline_time": "2099-01-08T00:00:00Z"},
                ],
            }).encode()
        if url.endswith("fixtures/"):
            if not state["moved"]:
                rows = [{"id": 1, "event": 4, "finished": False, "team_h": 1, "team_a": 2}]
            else:
                rows = [
                    {"id": 1, "event": 4, "finished": True, "team_h": 1, "team_a": 2},
                    {"id": 2, "event": 5, "finished": False, "team_h": 1, "team_a": 2},
                ]
            return json.dumps(rows).encode()
        if "element-summary" in url:
            return json.dumps({"history": [{
                "fixture": 1, "round": 1, "minutes": 0, "total_points": 0, "was_home": True,
            }]}).encode()
        return b"id\n"

    def load_panel(root=None, refresh=False):
        path = ng.cache_dir(root) / "panel.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"t": [1]}).to_parquet(path)
        return pd.read_parquet(path)

    monkeypatch.setattr(ng, "VAASTAV_SEASONS", ("2025-26",))
    monkeypatch.setattr(ng, "CORE_SEASONS", (("2025-2026", 2025, 1),))
    monkeypatch.setattr(ng, "_fetch", fetch)
    monkeypatch.setattr(ng, "load_panel", load_panel)
    ng.ensure_cache(tmp_path)
    saved = (tmp_path / "api" / "fixtures.json").read_bytes()
    state["moved"] = True
    ng.ensure_cache(tmp_path)
    schedule = json.loads((tmp_path / "api" / "schedule.json").read_text())
    assert schedule[1]["event"] == 5
    assert (tmp_path / "api" / "fixtures.json").read_bytes() == saved
    assert ng._read_api_history(tmp_path).empty
    later = ng._upcoming_schedule(tmp_path, horizon=2)
    assert "Burnley" in later[1]["team"].tolist()


def test_horizon_adds_each_gameweek():
    class _Echo:
        _fpl_columns = ["xf", "nfix", "pos"]

        def predict(self, frame):
            return frame["xf"].to_numpy(dtype=float)

    base = pd.DataFrame({"team": ["Burnley", "Arsenal"], "pos": [3, 3], "xf": [9.0, 9.0], "nfix": [1, 1]})
    home = pd.DataFrame({"team": ["Burnley", "Arsenal"], "nfix": [1, 1], "xf": [2.0, 4.0]})
    away = pd.DataFrame({"team": ["Burnley"], "nfix": [1], "xf": [3.5]})
    total = ng.horizon_sum(_Echo(), base, [home, away])
    assert total[0] == pytest.approx(2.0 + 3.5)
    assert total[1] == pytest.approx(4.0)
    assert total[0] != total[1]


def test_notebook_ranks_from_its_own_cells(tmp_path, monkeypatch):
    notebook = json.loads(Path("fpl-lightgbm.ipynb").read_text())
    source_cell = None
    apply_cell = None
    main_cell = None
    for item in notebook["cells"]:
        source = item["source"] if isinstance(item["source"], str) else "".join(item["source"])
        if source.startswith('"""Next-gameweek points model.'):
            source_cell = source
        if "def apply_next_gameweek_rank" in source:
            apply_cell = source
        if "apply_next_gameweek_rank(df_players, horizon=DEFAULT_HORIZON)" in source:
            main_cell = source
    assert source_cell == Path("fpl_nextgw.py").read_text()
    assert apply_cell is not None and "base64" not in apply_cell
    assert main_cell is not None
    decision = json.loads(Path("fpl_nextgw_replay.json").read_text())
    namespace = {"__name__": "notebook"}
    exec(source_cell, namespace)
    exec(apply_cell, namespace)
    assert namespace["REPLAY_DECISION"] == decision
    monkeypatch.chdir(tmp_path)
    _install_cache(tmp_path / "cache" / "nextgw")
    namespace["ensure_cache"] = lambda root=None: Path("cache/nextgw")
    namespace["DEFAULT_HORIZON"] = 5

    class _Echo:
        _fpl_columns = ["penalties_order"]

        def predict(self, frame):
            return frame["penalties_order"].fillna(-1).to_numpy(dtype=float)

    namespace["fit_regressor"] = lambda *args, **kwargs: _Echo()
    received = []
    real = namespace["project_current"]

    def _watch(players, horizon, root=None):
        received.append(horizon)
        return real(players, horizon, root)

    namespace["project_current"] = _watch
    frame = pd.DataFrame({
        "player_id": [10],
        "code": [1],
        "position": ["MID"],
        "team_name": ["Burnley"],
        "status": ["a"],
        "penalties_order": [0],
        "corners_and_indirect_freekicks_order": [0],
        "proj_per_gw": [1.0],
        "proj_horizon": [5.0],
    })
    namespace["df_players"] = frame
    exec("df_players = apply_next_gameweek_rank(df_players, horizon=DEFAULT_HORIZON)", namespace)
    ranked = namespace["df_players"]
    assert received == [5]
    assert float(ranked["proj_per_gw"].iloc[0]) == pytest.approx(-1.0)


def test_replay_fits_through_the_model_module(monkeypatch):
    seen = {}

    class _Echo:
        def predict(self, frame):
            return np.full(len(frame), 3.0)

    def fit(train, columns):
        seen["label"] = list(train["y"])
        return _Echo()

    monkeypatch.setattr(ng, "fit_regressor", fit)
    monkeypatch.setattr(ng, "predict_frame", lambda model, frame: model.predict(frame))
    panel = _panel()
    week = int(panel.loc[panel["round"] == 3, "t"].iloc[0])
    predicted = replay_nextgw.walk_forward(panel, [week])
    assert seen["label"]
    assert 9 in seen["label"]
    assert float(predicted["pred"].iloc[0]) == pytest.approx(3.0)


def test_automatic_substitution_scores_the_player_who_played():
    # A legal eleven: 1 goalkeeper, 3 defenders, 5 midfielders, 2 forwards.
    # Midfielder 5 is captain and does not play. Midfielder 12 is the substitute.
    eleven = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    position = {1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 3, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4, 12: 3}
    minutes = {player: 90 for player in eleven}
    minutes[5] = 0
    minutes[12] = 90
    actual = {player: 1.0 for player in eleven}
    actual[5] = 0.0
    actual[12] = 3.0
    prediction = {player: 1.0 for player in list(eleven) + [12]}
    prediction[6] = 4.0
    scored = replay_nextgw.squad_points(eleven + [12], eleven, 5, prediction, actual, minutes, position)
    # Eleven after the sub is 13, plus the vice-captain's 1 because the captain did not play.
    assert scored == pytest.approx(14.0)


def test_error_spread_uses_only_earlier_weeks():
    # Residuals are 1, 3, then 100. The third week's spread is the std of the first two.
    frame = pd.DataFrame({
        "t": [1, 2, 3],
        "element": [7, 7, 7],
        "code": [70, 70, 70],
        "y": [1.0, 3.0, 100.0],
        "pred": [0.0, 0.0, 0.0],
        "pos": [4, 4, 4],
    })
    spread = replay_nextgw.error_spread(frame)
    assert pd.isna(spread.iloc[0])
    assert pd.isna(spread.iloc[1])
    assert float(spread.iloc[2]) == pytest.approx(float(np.std([1.0, 3.0], ddof=1)))


def test_spread_follows_the_player_code_not_the_season_id():
    # One season id, two players. Each keeps the spread of their own errors.
    shared_id = pd.DataFrame({
        "t": [1, 2, 3, 1, 2, 3],
        "element": [411, 411, 411, 411, 411, 411],
        "code": [100, 100, 100, 200, 200, 200],
        "y": [0.0, 2.0, 0.0, 10.0, 14.0, 0.0],
        "pred": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "pos": [4, 4, 4, 2, 2, 2],
    })
    spread = replay_nextgw.error_spread(shared_id)
    own_forward = float(np.std([0.0, 2.0], ddof=1))
    own_defender = float(np.std([10.0, 14.0], ddof=1))
    assert own_forward != pytest.approx(own_defender)
    assert float(spread.iloc[2]) == pytest.approx(own_forward)
    assert float(spread.iloc[5]) == pytest.approx(own_defender)
    # One player, two season ids. The later id still uses the earlier errors.
    changed_id = pd.DataFrame({
        "t": [1, 2, 3],
        "element": [10, 10, 20],
        "code": [7, 7, 7],
        "y": [1.0, 3.0, 0.0],
        "pred": [0.0, 0.0, 0.0],
        "pos": [3, 3, 3],
    })
    kept = replay_nextgw.error_spread(changed_id)
    assert float(kept.iloc[2]) == pytest.approx(float(np.std([1.0, 3.0], ddof=1)))


def test_saved_spread_uses_player_then_position_then_overall():
    frame = pd.DataFrame({
        "t": [1, 2, 1, 2, 3],
        "element": [1, 1, 2, 2, 3],
        "code": [10, 10, 20, 20, 30],
        "y": [0.0, 2.0, 8.0, 8.0, 5.0],
        "pred": [0.0, 0.0, 0.0, 0.0, 0.0],
        "pos": [4, 4, 4, 4, 1],
    })
    saved = replay_nextgw.latest_spreads(frame)
    # Player 10's errors are 0 and 2. Position 4's are 0, 2, 8 and 8. All five are the overall set.
    assert float(saved["players"]["10"]) == pytest.approx(2 ** 0.5)
    assert float(saved["positions"]["4"]) == pytest.approx(17 ** 0.5)
    assert float(saved["fallback"]) == pytest.approx(12.8 ** 0.5)
    assert "1" not in saved["players"]
    assert "30" not in saved["players"]
    assert "1" not in saved["positions"]
    # No earlier error of their own: the position spread, not the overall spread.
    one_error = pd.DataFrame({
        "t": [1, 1, 1, 1, 2],
        "code": [1, 2, 8, 9, 3],
        "element": [1, 2, 8, 9, 3],
        "y": [0.0, 0.0, 10.0, 0.0, 9.0],
        "pred": [0.0, 0.0, 0.0, 0.0, 0.0],
        "pos": [4, 4, 1, 1, 4],
    })
    filled = replay_nextgw.error_spread(one_error)
    overall = float(np.std([0.0, 0.0, 10.0, 0.0], ddof=1))
    assert float(filled.iloc[4]) == pytest.approx(0.0)
    assert float(filled.iloc[4]) != pytest.approx(overall)
    # Position 1 has only one earlier error, so the later row uses everyone's earlier spread.
    no_position = pd.DataFrame({
        "t": [1, 1, 1, 2],
        "code": [1, 2, 8, 3],
        "element": [1, 2, 8, 3],
        "y": [0.0, 2.0, 10.0, 9.0],
        "pred": [0.0, 0.0, 0.0, 0.0],
        "pos": [4, 4, 1, 1],
    })
    later = replay_nextgw.error_spread(no_position)
    assert float(later.iloc[3]) == pytest.approx(28 ** 0.5)


def test_version_3_defaults_to_no_risk_penalty():
    # The 0.3 share scored fewer replayed points, so the default is no penalty.
    import fpl_optimizer_v3 as v3

    assert v3.RiskAwareOptimizer().risk_factor == 0.0
    assert v3.build_parser().parse_args([]).risk_factor == 0.0


def test_risk_factor_prefers_the_lower_past_error():
    rows = []
    element = 1
    for position, count in ((1, 2), (2, 5), (3, 5), (4, 3)):
        for _ in range(count):
            rows.append({"element": element, "pos": position, "team": f"T{element}"})
            element += 1
    frame = pd.DataFrame(rows).set_index("element")
    prediction = pd.Series(1.0, index=frame.index)
    prediction.loc[14] = 10.0
    prediction.loc[15] = 10.0
    price = pd.Series(40.0, index=frame.index)
    low = pd.Series(1.0, index=frame.index)
    low.loc[15] = 20.0
    high = low.copy()
    high.loc[14] = 20.0
    high.loc[15] = 1.0
    _, _, captain_low = replay_nextgw.best_squad(frame, prediction, price, spread=low, risk_factor=0.5)
    _, _, captain_high = replay_nextgw.best_squad(frame, prediction, price, spread=high, risk_factor=0.5)
    assert captain_low == 14
    assert captain_high == 15


def test_live_spread_scales_past_error_by_horizon(tmp_path, monkeypatch):
    _install_cache(tmp_path)

    class _One:
        _fpl_columns = ["pos"]

        def predict(self, frame):
            return np.ones(len(frame))

    monkeypatch.setattr(ng, "fit_regressor", lambda *args, **kwargs: _One())
    monkeypatch.setattr(ng, "load_weekly_spreads", lambda: {
        "fallback": 9.0,
        "positions": {"3": 2.0},
        "players": {"1": 4.0},
    })
    players = pd.DataFrame({
        "player_id": [10, 11, 12],
        "code": [1, 2, 3],
        "pos": ["MID", "MID", "GKP"],
        "team_name": ["Burnley", "Burnley", "Burnley"],
        "status": ["a", "a", "a"],
    })
    ranked = ng.project_current(players, horizon=4, root=tmp_path)
    assert float(ranked.loc[ranked["code"] == 1, "proj_std"].iloc[0]) == pytest.approx(8.0)
    assert float(ranked.loc[ranked["code"] == 2, "proj_std"].iloc[0]) == pytest.approx(4.0)
    assert float(ranked.loc[ranked["code"] == 3, "proj_std"].iloc[0]) == pytest.approx(18.0)
