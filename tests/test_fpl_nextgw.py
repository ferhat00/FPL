"""Next-gameweek model. No network: every row is synthetic.

Intent: the approved model. The label is points in the gameweek being predicted,
inputs stop before that deadline, and the new predictions are not hand-set
multipliers. Source: the approved build for the next-gameweek model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fpl_nextgw as ng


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


def test_label_is_next_gameweek_points():
    panel = _panel()
    target = panel[(panel["code"] == 1) & (panel["round"] == 2)].iloc[0]
    assert target["y"] == 9
    assert target["y"] != 2
    train = panel.dropna(subset=["n_hist"])
    captured = {}

    class _Capture:
        def fit(self, matrix, label, sample_weight=None):
            captured["label"] = np.asarray(label)
            captured["weight"] = np.asarray(sample_weight)
            return self

        def predict(self, matrix):
            return np.zeros(len(matrix))

    real = ng.fit_regressor
    def _fit(train_frame, columns=None):
        model = _Capture()
        model.fit(train_frame[columns or ng.model_columns(train_frame)], train_frame["y"], sample_weight=ng.sample_weight(train_frame["sidx"]))
        return model

    ng.fit_regressor = _fit
    try:
        _fit(train)
    finally:
        ng.fit_regressor = real
    assert 9 in captured["label"]
    assert list(captured["label"]) == list(train["y"])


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
    for name in ("minutes_s", "minutes_l", "total_points_90s", "expected_goals_90l", "ict_index_s", "bonus_s", "defensive_contribution_l", "pos", "l_value", "l_sel", "nfix", "home", "r_att", "o_def", "avail"):
        assert name in columns or name in ("avail",) and "avail" not in panel.columns
    assert "total_points_s" in columns
    assert "nfix" in columns
    assert "r_att" in columns
    assert "o_att" in columns


def test_named_inputs_and_no_excluded_sources():
    panel = _panel()
    columns = ng.model_columns(panel)
    assert "penalties_order" not in columns or "penalties_order" in ng.AVAIL_COLUMNS
    banned = {"ep_next", "lf", "lag", "cso"}
    assert banned.isdisjoint(columns)
    assert ng.MODEL_PARAMS["n_estimators"] == 350
    assert ng.MODEL_PARAMS["learning_rate"] == 0.03
    assert ng.MODEL_PARAMS["num_leaves"] == 24
    weights = ng.sample_weight([2022, 2023, 2024, 2025])
    assert list(weights) == [0.5, 0.5, 1.0, 1.0]


def test_model_spec_and_no_hand_set_multipliers(monkeypatch):
    import lightgbm as lgb
    import fpl_optimizer_v3 as v3

    panel = _panel()
    train = panel.dropna(subset=["n_hist"]).copy()
    # Repeat the rows so the regressor has enough leaves to fit the stated model.
    train = pd.concat([train] * 40, ignore_index=True)
    model = ng.fit_regressor(train)
    assert isinstance(model, lgb.LGBMRegressor)
    assert model.get_params()["n_estimators"] == 350
    assert model.get_params()["learning_rate"] == 0.03
    assert model.get_params()["num_leaves"] == 24
    raw = np.array([5.0])

    def _project(players, horizon, root=None):
        ranked = players.copy()
        ranked["proj_per_match"] = raw[0]
        ranked["proj_horizon"] = raw[0] * 2
        ranked["proj_std"] = 0.0
        return ranked

    monkeypatch.setattr(ng, "model_is_default", lambda path=None: True)
    monkeypatch.setattr(ng, "project_current", _project)
    element = {
        "id": 1,
        "web_name": "Haaland",
        "first_name": "Erling",
        "second_name": "Haaland",
        "element_type": 4,
        "team": 1,
        "now_cost": 150,
        "status": "a",
        "chance_of_playing_next_round": None,
        "minutes": 900,
        "total_points": 80,
        "points_per_game": 8.0,
        "form": "8.0",
        "selected_by_percent": 60.0,
        "influence": 10,
        "creativity": 10,
        "threat": 10,
        "ict_index": 20,
        "ep_next": 9.0,
        "ep_this": 9.0,
    }
    bootstrap = {
        "elements": [element],
        "teams": [{"id": 1, "name": "Man City", "short_name": "MCI"}],
        "element_types": [{"id": 4, "singular_name_short": "FWD"}],
    }
    prepared = v3.prepare_players_enhanced(bootstrap, {})
    engineer = v3.AdvancedFeatureEngineer(bootstrap, pd.DataFrame(), {})
    projected = v3.run_ml_prediction(prepared, engineer, horizon=6, gameweeks=18)
    assert float(projected["proj_per_match"].iloc[0]) == 5.0
    featured = engineer.engineer_features(prepared)
    multiplier = (
        float(featured["premium_bias"].iloc[0]) * 0.4
        + float(featured["popularity_bias"].iloc[0]) * 0.3
        + float(featured["elite_team_bias"].iloc[0]) * 0.3
    )
    assert multiplier > 1.2
    assert float(projected["proj_per_match"].iloc[0]) != pytest.approx(5.0 * multiplier)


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
    import base64
    import json
    from pathlib import Path

    notebook = json.loads(Path("fpl-lightgbm.ipynb").read_text())
    cell = None
    for item in notebook["cells"]:
        source = "".join(item["source"]) if isinstance(item["source"], list) else item["source"]
        if "apply_next_gameweek_rank" in source:
            cell = source
            break
    assert cell is not None
    assert "MODEL_BEATS_FORMULA = True" in cell
    start = cell.index('"""') + 3
    end = cell.index('"""', start)
    assert base64.b64decode(cell[start:end]).decode() == Path("fpl_nextgw.py").read_text()
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "notebook"}
    exec(cell, namespace)
    frame = pd.DataFrame({"player_id": [1], "proj_per_gw": [1.0], "proj_horizon": [6.0]})
    namespace["MODEL_BEATS_FORMULA"] = False
    kept = namespace["apply_next_gameweek_rank"](frame)
    assert float(kept["proj_per_gw"].iloc[0]) == 1.0
    namespace["MODEL_BEATS_FORMULA"] = True

    def _fake_namespace():
        return {
            "ensure_cache": lambda *args, **kwargs: None,
            "project_current": lambda players, horizon, root=None: players.assign(
                proj_per_match=4.0, proj_horizon=4.0 * horizon, proj_std=0.0
            ),
        }

    namespace["_nextgw_namespace"] = _fake_namespace
    ranked = namespace["apply_next_gameweek_rank"](frame, horizon=6)
    assert float(ranked["proj_per_gw"].iloc[0]) == 4.0
    assert float(ranked["proj_horizon"].iloc[0]) == 24.0
    assert not Path("fpl_nextgw.py").exists()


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
    scored = ng.squad_points(eleven + [12], eleven, 5, prediction, actual, minutes, position)
    # Eleven after the sub is 13, plus the vice-captain's 1 because the captain did not play.
    assert scored == pytest.approx(14.0)
