"""Repairs to the FPL optimizers. No network: every row is synthetic.

Intent: the approved repairs. A blank chance of playing with status 'a' means
fit. Versions 2 and 3 keep separate models and project weekly points. Version 1
keeps formation minima and weighs the points-per-90 fallback by expected minutes.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import pytest


def _element(player_id, chance, status="a", points=40, ppg=4.0, minutes=900, cost=50):
    return {
        "id": player_id,
        "web_name": f"P{player_id}",
        "first_name": "Alex",
        "second_name": f"P{player_id}",
        "element_type": 3,
        "team": 1,
        "now_cost": cost,
        "status": status,
        "chance_of_playing_next_round": chance,
        "minutes": minutes,
        "total_points": points,
        "points_per_game": ppg,
        "form": "1.0",
        "selected_by_percent": 5.0,
        "influence": 10,
        "creativity": 10,
        "threat": 10,
        "ict_index": 20,
        "ep_next": 4.0,
        "ep_this": 4.0,
    }


def _bootstrap(elements):
    return {
        "elements": elements,
        "teams": [{"id": 1, "name": "Burnley", "short_name": "BUR"}],
        "element_types": [{"id": 3, "singular_name_short": "MID", "plural_name": "Midfielders"}],
    }


def _availability(module, elements):
    prepared = module.prepare_players_enhanced(elements and _bootstrap(elements), {})
    engineer = module.AdvancedFeatureEngineer(_bootstrap(elements), pd.DataFrame(), {})
    featured = engineer.engineer_features(prepared)
    return prepared, featured


def test_blank_chance_means_fit():
    import fpl_optimizer_v2 as v2
    import fpl_optimizer_v3 as v3

    elements = [
        _element(1, None),
        _element(2, 0),
    ]
    for module in (v2, v3):
        prepared, featured = _availability(module, elements)
        blank = prepared.loc[prepared.player_id == 1, "chance_of_playing_next_round"].iloc[0]
        explicit = prepared.loc[prepared.player_id == 2, "chance_of_playing_next_round"].iloc[0]
        assert pd.isna(blank)
        assert explicit == 0
        fit_score = float(featured.loc[featured.player_id == 1, "availability_score"].iloc[0])
        out_score = float(featured.loc[featured.player_id == 2, "availability_score"].iloc[0])
        assert fit_score == 1.0
        assert out_score == 0.0


def _notebook_namespace():
    import json as json_mod
    from pathlib import Path as PathCls

    import numpy as np
    import pandas as pd

    nb = json_mod.loads((Path(__file__).resolve().parents[1] / "fpl-lightgbm.ipynb").read_text())
    ns = {
        "json": json_mod,
        "Path": PathCls,
        "np": np,
        "pd": pd,
        "List": list,
        "Dict": dict,
        "Any": object,
        "Optional": object,
        "Tuple": tuple,
        "requests": None,
    }
    exec("".join(nb["cells"][5]["source"]), ns)
    ns["project_player_points"] = lambda df, horizon=5: df
    ns["engineer_advanced_features"] = lambda df: df
    return ns


def test_notebook_blank_chance_agrees_with_buy_in(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ns = _notebook_namespace()
    players = [_element(1, None), _element(2, 0, points=10, ppg=1.0, minutes=90)]
    for row in players:
        row.update({
            "goals_scored": 1,
            "expected_goals": 1.0,
            "expected_assists": 0.0,
            "expected_goal_involvements": 1.0,
            "expected_goals_conceded": 1.0,
            "news": "",
            "clean_sheets": 0,
        })
    cache = {
        "elements": players,
        "teams": [{
            "id": 1,
            "name": "Burnley",
            "strength_attack_home": 1100,
            "strength_attack_away": 1100,
            "strength_defence_home": 1100,
            "strength_defence_away": 1100,
            "strength_overall_home": 1100,
            "strength_overall_away": 1100,
        }],
    }
    Path("fpl_data_cache.json").write_text(json.dumps(cache))
    Path("fixtures_cache.json").write_text("[]")
    fetched = ns["fetch_fpl_data"](use_cache=True, use_advanced_features=False, horizon=1)
    blank = fetched.loc[fetched.player_id == 1].iloc[0]
    blocked = fetched.loc[fetched.player_id == 2].iloc[0]
    assert pd.isna(blank.chance_of_playing_next_round)
    assert blank.avail_factor == 1.0
    assert ns["is_buy_in_blocked"](blank.status, blank.chance_of_playing_next_round) is False
    assert blocked.chance_of_playing_next_round == 0
    assert blocked.avail_factor == 0.0
    assert ns["is_buy_in_blocked"](blocked.status, blocked.chance_of_playing_next_round) is True
    assert ns["is_buy_in_blocked"]("i", 0, owned=True) is False


def test_separate_model_files_and_retrain_triggers(tmp_path):
    import fpl_optimizer_v2 as v2
    import fpl_optimizer_v3 as v3

    assert v2.EnsemblePredictor.MODEL_FILENAME != v3.EnsemblePredictor.MODEL_FILENAME
    assert "ensemble_models.pkl" not in {
        v2.EnsemblePredictor.MODEL_FILENAME,
        v3.EnsemblePredictor.MODEL_FILENAME,
    }
    saved = v2.EnsemblePredictor(gameweeks=18)
    saved.feature_columns = list(saved.FEATURE_COLUMNS)
    saved.models = {"xgboost": "stub"}
    saved.save_models(tmp_path)
    assert (tmp_path / v2.EnsemblePredictor.MODEL_FILENAME).exists()
    assert not (tmp_path / "ensemble_models.pkl").exists()
    assert not (tmp_path / v3.EnsemblePredictor.MODEL_FILENAME).exists()
    assert v2.EnsemblePredictor(gameweeks=18).load_models(tmp_path) is True
    assert v2.EnsemblePredictor(gameweeks=17).load_models(tmp_path) is False

    v3_path = tmp_path / v3.EnsemblePredictor.MODEL_FILENAME
    v3_path.write_bytes((tmp_path / v2.EnsemblePredictor.MODEL_FILENAME).read_bytes())
    assert v3.EnsemblePredictor(gameweeks=18).load_models(tmp_path) is False

    (tmp_path / v2.EnsemblePredictor.MODEL_FILENAME).write_bytes(b"not a pickle")
    assert v2.EnsemblePredictor().load_models(tmp_path) is False

    with v3_path.open("wb") as handle:
        pickle.dump({
            "models": {},
            "scaler": v3.StandardScaler(),
            "feature_columns": list(v3.EnsemblePredictor.FEATURE_COLUMNS),
            "feature_importance": {},
            "library_versions": {"scikit-learn": "0.0.0", "xgboost": "0.0.0"},
        }, handle)
    assert v3.EnsemblePredictor().load_models(tmp_path) is False


def _projection_frame(module):
    return _projection_frame_player(module, 7, points=157, ppg=6.2, minutes=1800, cost=55)


def _projection_frame_player(module, player_id, **element):
    prepared, _ = _availability(module, [_element(player_id, 100, **element)])
    return prepared


def test_projects_weekly_points(monkeypatch):
    import fpl_optimizer_v2 as v2
    import fpl_optimizer_v3 as v3

    weekly_prediction = 4.5
    horizon = 6

    def fake_load(self, path):
        self.models = {"xgboost": object(), "random_forest": object()}
        self.feature_columns = list(self.FEATURE_COLUMNS)
        return True

    def fake_transform(self, players):
        return __import__("numpy").zeros((len(players), 1))

    def fake_predict(self, matrix, return_std=False):
        import numpy as np
        weekly = np.full(len(matrix), weekly_prediction)
        if return_std:
            return weekly, np.full(len(matrix), 0.5)
        return weekly

    import fpl_nextgw
    # This test owns the repaired formula. The next-gameweek model is a separate path.
    monkeypatch.setattr(fpl_nextgw, "model_is_default", lambda path=None: False)
    for module in (v2, v3):
        frame = _projection_frame(module)
        engineer = module.AdvancedFeatureEngineer(_bootstrap([_element(7, 100)]), pd.DataFrame(), {})
        featured = engineer.engineer_features(frame)
        gameweeks = 18
        cameo = module.AdvancedFeatureEngineer(_bootstrap([_element(8, 100, points=10, ppg=10.0, minutes=90)]), pd.DataFrame(), {})
        cameo_frame = cameo.engineer_features(_projection_frame_player(module, 8, points=10, ppg=10.0, minutes=90))
        _, cameo_labels = module.EnsemblePredictor(gameweeks=gameweeks).prepare_training_data(cameo_frame)
        assert float(cameo_labels[0]) == pytest.approx(10 / gameweeks)
        assert float(cameo_labels[0]) != 10.0
        _, labels = module.EnsemblePredictor(gameweeks=gameweeks).prepare_training_data(featured)
        assert float(labels[0]) == pytest.approx(157 / gameweeks)
        monkeypatch.setattr(module.EnsemblePredictor, "load_models", fake_load)
        monkeypatch.setattr(module.EnsemblePredictor, "transform_features", fake_transform)
        monkeypatch.setattr(module.EnsemblePredictor, "predict", fake_predict)
        projected = module.run_ml_prediction(frame, engineer, horizon=horizon, gameweeks=gameweeks)
        assert float(projected["proj_horizon"].iloc[0]) == weekly_prediction * horizon
        assert float(projected["proj_per_match"].iloc[0]) == weekly_prediction


def test_formation_minima_are_enforced():
    import fpl_optimizer as v1

    rows = []
    # Points favour 1 goalkeeper, 2 defenders, 5 midfielders and 3 forwards.
    # A legal eleven must still start at least 3 defenders, 2 midfielders and 1 forward.
    specs = (
        [("GKP", 8.0 if i == 0 else 1.0) for i in range(2)]
        + [("DEF", 1.0) for _ in range(5)]
        + [("MID", 20.0) for _ in range(5)]
        + [("FWD", 40.0) for _ in range(3)]
    )
    for pid, (pos, points) in enumerate(specs, start=1):
        rows.append({
            "player_id": pid,
            "cost_m": 4.0,
            "team_id": (pid % 6) + 1,
            "pos": pos,
            "proj_horizon": points,
        })
    solution = v1.solve_optimal_squad(pd.DataFrame(rows), budget_m=100.0)
    positions = {pid: rows[pid - 1]["pos"] for pid in solution["starters"]}
    counts = {pos: sum(v == pos for v in positions.values()) for pos in ("GKP", "DEF", "MID", "FWD")}
    assert len(solution["starters"]) == 11
    assert counts["GKP"] == 1
    assert counts["DEF"] >= 3
    assert counts["MID"] >= 2
    assert counts["FWD"] >= 1
    assert counts["DEF"] + counts["MID"] + counts["FWD"] == 10


def test_forward_minimum_is_enforced():
    import fpl_optimizer as v1

    specs = (
        [("GKP", 1.0) for _ in range(2)]
        + [("DEF", 20.0) for _ in range(5)]
        + [("MID", 20.0) for _ in range(5)]
        + [("FWD", 0.1) for _ in range(3)]
    )
    rows = [{
        "player_id": pid,
        "cost_m": 4.0,
        "team_id": (pid % 6) + 1,
        "pos": pos,
        "proj_horizon": points,
    } for pid, (pos, points) in enumerate(specs, start=1)]
    solution = v1.solve_optimal_squad(pd.DataFrame(rows), budget_m=100.0)
    forwards = sum(rows[pid - 1]["pos"] == "FWD" for pid in solution["starters"])
    assert forwards == 1


def test_fallback_weighed_by_expected_minutes():
    import fpl_optimizer as v1

    players = pd.DataFrame([
        {
            "player_id": 1,
            "minutes": 0,
            "total_points": 0,
            "points_per_game": 0.0,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "team_id": 1,
            "ep_next": 0.0,
            "pos": "MID",
            "ict_index": 200.0,
        },
        {
            "player_id": 2,
            "minutes": 900,
            "total_points": 50,
            "points_per_game": 5.0,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "team_id": 1,
            "ep_next": 0.0,
            "pos": "MID",
            "ict_index": 0.0,
        },
        {
            "player_id": 3,
            "minutes": 90,
            "total_points": 9,
            "points_per_game": 1.0,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "team_id": 1,
            "ep_next": 0.0,
            "pos": "MID",
            "ict_index": 0.0,
        },
        {
            "player_id": 4,
            "minutes": 0,
            "total_points": 0,
            "points_per_game": 0.0,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "team_id": 1,
            "ep_next": 8.0,
            "pos": "MID",
            "ict_index": 0.0,
        },
    ])
    gameweeks = 18
    projected = v1.project_points(
        players, {1: [3, 3, 3, 3, 3, 3]}, horizon=6, use_summaries=False, gameweeks=gameweeks,
    )
    by_id = projected.set_index("player_id")
    assert by_id.loc[1, "proj_per_match"] == 0.0
    assert by_id.loc[2, "proj_per_match"] == pytest.approx(5.0 * 900 / (90 * gameweeks))
    assert by_id.loc[3, "proj_per_match"] == pytest.approx(9.0 / gameweeks)
    assert by_id.loc[3, "proj_per_match"] < 1.0
    assert by_id.loc[4, "proj_per_match"] == pytest.approx(8.0)


def test_saved_model_predicts_without_fallback(tmp_path, monkeypatch, capsys):
    import fpl_optimizer_v2 as v2
    import fpl_optimizer_v3 as v3

    elements = []
    # Cross-validation runs only above 100 players, which is the path that starts workers.
    for i in range(1, 121):
        row = _element(i, 100, points=20 + i, ppg=2.0, minutes=900, cost=50)
        row["element_type"] = (i % 4) + 1
        row["team"] = (i % 6) + 1
        elements.append(row)
    teams = [{
        "id": tid,
        "name": f"T{tid}",
        "short_name": f"T{tid}",
        "strength_attack_home": 1100,
        "strength_attack_away": 1100,
        "strength_defence_home": 1100,
        "strength_defence_away": 1100,
        "strength_overall_home": 1100,
        "strength_overall_away": 1100,
    } for tid in range(1, 7)]
    positions = [
        {"id": 1, "singular_name_short": "GKP"},
        {"id": 2, "singular_name_short": "DEF"},
        {"id": 3, "singular_name_short": "MID"},
        {"id": 4, "singular_name_short": "FWD"},
    ]
    bootstrap = {
        "elements": elements,
        "teams": teams,
        "element_types": positions,
        "events": [{"finished": True}] * 18,
    }
    import fpl_nextgw
    monkeypatch.setattr(fpl_nextgw, "model_is_default", lambda path=None: False)
    for module in (v2, v3):
        model_dir = tmp_path / module.__name__
        model_dir.mkdir()
        monkeypatch.setattr(module, "MODEL_DIR", model_dir)
        strength = module.calculate_team_strength(bootstrap)
        frame = module.prepare_players_enhanced(bootstrap, strength)
        engineer = module.AdvancedFeatureEngineer(bootstrap, pd.DataFrame(), strength)
        module.run_ml_prediction(frame, engineer, horizon=6, gameweeks=18)
        trained = capsys.readouterr().out
        assert "ML prediction failed" not in trained
        assert "Models saved" in trained
        assert module.EnsemblePredictor(gameweeks=18).load_models(model_dir) is True
        again = module.run_ml_prediction(frame, engineer, horizon=6, gameweeks=18)
        loaded = capsys.readouterr().out
        assert "ML prediction failed" not in loaded
        assert "Models loaded" in loaded
        assert float(again["proj_horizon"].max()) < 120


def test_finished_gameweeks_counts_the_listed_season():
    import fpl_optimizer as v1
    import fpl_optimizer_v2 as v2
    import fpl_optimizer_v3 as v3

    mid_season = {"events": [{"finished": i < 18} for i in range(38)]}
    pre_season = {"events": [{"finished": False} for _ in range(38)]}
    for module in (v1, v2, v3):
        assert module.finished_gameweeks(mid_season) == 18
        assert module.finished_gameweeks(pre_season) == 38
        assert module.finished_gameweeks({"events": []}) == 1
    totals = pd.DataFrame({"total_points": [344]})
    weekly = float(v2.weekly_points(totals, v2.finished_gameweeks(pre_season))[0])
    assert weekly == pytest.approx(344 / 38)
    assert weekly < 20


def test_pinned_pulp_has_variable_dicts():
    import pulp

    pin = None
    for line in Path("requirements.txt").read_text().splitlines():
        if line.startswith("pulp=="):
            pin = line.split("==", 1)[1].strip()
    assert pin == pulp.__version__
    assert hasattr(pulp.LpVariable, "dicts")
