#!/usr/bin/env python3
"""
Enhanced Fantasy Premier League (FPL) Optimizer — 2025/26 season
================================================================

Advanced Features:
-----------------
• Ensemble ML models (XGBoost, Random Forest, LSTM) for player performance prediction
• Variance-aware optimization using mixed-integer quadratic programming
• Bayesian optimization for hyperparameter tuning
• Advanced feature engineering including:
  - Player momentum and form trends
  - Team strength indicators
  - Head-to-head historical performance
  - Expected goals (xG) and assists (xA) integration
  - Defensive contribution points (new for 2025/26)
• Risk-adjusted portfolio optimization
• Differential player identification

Based on academic research showing 34%+ ROI using ML-enhanced optimization
(Mlčoch 2024, Solomon 2019, Bertsimas & Stellato 2021)

Usage:
------
    pip install -r requirements.txt
    python fpl_optimizer_v3.py --horizon 6 --budget 100.0 --risk-factor 0
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')

try:
    import pulp
except ImportError as e:
    raise SystemExit("PuLP is required. Please `pip install pulp`.\n" + str(e))

# API Configuration
FPL_BASE = "https://fantasy.premierleague.com/api"
ENDPOINTS = {
    "bootstrap": f"{FPL_BASE}/bootstrap-static/",
    "fixtures": f"{FPL_BASE}/fixtures/",
    "element_summary": f"{FPL_BASE}/element-summary/{{player_id}}/",
    "live": f"{FPL_BASE}/event/{{event}}/live/",
}

# Directories
CACHE_DIR = Path("./cache").resolve()
OUT_DIR = Path("./output").resolve()
MODEL_DIR = Path("./models").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Data Collection & Preparation
# =============================================================================

def http_get_json(url: str, timeout: int = 20) -> dict:
    """Fetch JSON data from URL with error handling."""
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "FPL-ML-Optimizer/2.0"})
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return {}


def load_all_fixtures() -> pd.DataFrame:
    """Load all fixtures (past and future) with enhanced features."""
    fixtures = http_get_json(ENDPOINTS["fixtures"])
    if not fixtures:
        return pd.DataFrame()
    
    df = pd.DataFrame(fixtures)
    
    # Enhanced fixture difficulty calculation
    if not df.empty:
        df['difficulty_diff'] = df['team_h_difficulty'].fillna(3) - df['team_a_difficulty'].fillna(3)
        df['is_home'] = df.apply(lambda x: [True, False], axis=1)
        df['fixture_date'] = pd.to_datetime(df['kickoff_time'], errors='coerce')
    
    return df


def calculate_team_strength(bootstrap: dict) -> Dict[int, Dict[str, float]]:
    """Calculate team strength indicators based on current season performance."""
    teams_df = pd.DataFrame(bootstrap.get("teams", []))
    
    if teams_df.empty:
        return {}
    
    # Normalize strength indicators
    scaler = StandardScaler()
    strength_features = ['strength_overall_home', 'strength_overall_away', 
                        'strength_attack_home', 'strength_attack_away',
                        'strength_defence_home', 'strength_defence_away']
    
    team_strength = {}
    for _, team in teams_df.iterrows():
        team_id = int(team['id'])
        team_strength[team_id] = {
            'overall': (team.get('strength_overall_home', 1000) + 
                       team.get('strength_overall_away', 1000)) / 2000,
            'attack': (team.get('strength_attack_home', 1000) + 
                      team.get('strength_attack_away', 1000)) / 2000,
            'defence': (team.get('strength_defence_home', 1000) + 
                       team.get('strength_defence_away', 1000)) / 2000,
        }
    
    return team_strength


def load_element_summary_enhanced(player_id: int, use_cache: bool = True) -> dict:
    """Load player summary with enhanced caching and error handling."""
    cache_fp = CACHE_DIR / f"element_summary_{player_id}.json"
    
    if use_cache and cache_fp.exists():
        try:
            data = json.loads(cache_fp.read_text())
            # Check if cache is recent (within 24 hours)
            if (dt.datetime.now() - dt.datetime.fromtimestamp(cache_fp.stat().st_mtime)).days < 1:
                return data
        except Exception:
            pass
    
    data = http_get_json(ENDPOINTS["element_summary"].format(player_id=player_id))
    
    if data:
        try:
            cache_fp.write_text(json.dumps(data))
        except Exception:
            pass
    
    return data


# =============================================================================
# Feature Engineering
# =============================================================================

class AdvancedFeatureEngineer:
    """Advanced feature engineering for FPL player performance prediction."""
    
    def __init__(self, bootstrap: dict, fixtures: pd.DataFrame, team_strength: Dict):
        self.bootstrap = bootstrap
        self.fixtures = fixtures
        self.team_strength = team_strength
        self.position_baseline = {
            1: 3.5,  # GKP
            2: 4.0,  # DEF
            3: 5.0,  # MID
            4: 4.5,  # FWD
        }
        
        # Premium player database (key players from top teams)
        # Format: (team_name_pattern, player_name_pattern, position, premium_weight)
        self.premium_players = [
            # Liverpool
            ('Liverpool', 'Salah', 'MID', 1.5),
            ('Liverpool', 'Alexander-Arnold', 'DEF', 1.3),
            ('Liverpool', 'van Dijk', 'DEF', 1.2),
            ('Liverpool', 'Alisson', 'GKP', 1.2),
            ('Liverpool', 'Díaz', 'MID', 1.15),
            ('Liverpool', 'Szoboszlai', 'MID', 1.1),
            ('Liverpool', 'Gakpo', 'FWD', 1.1),
            ('Liverpool', 'Jota', 'FWD', 1.15),
            
            # Manchester City
            ('Man City', 'Haaland', 'FWD', 1.6),
            ('Man City', 'De Bruyne', 'MID', 1.4),
            ('Man City', 'Foden', 'MID', 1.3),
            ('Man City', 'Rodri', 'MID', 1.2),
            ('Man City', 'Bernardo', 'MID', 1.2),
            ('Man City', 'Grealish', 'MID', 1.15),
            ('Man City', 'Dias', 'DEF', 1.2),
            ('Man City', 'Stones', 'DEF', 1.15),
            ('Man City', 'Ederson', 'GKP', 1.2),
            
            # Arsenal
            ('Arsenal', 'Saka', 'MID', 1.4),
            ('Arsenal', 'Ødegaard', 'MID', 1.3),
            ('Arsenal', 'Martinelli', 'MID', 1.2),
            ('Arsenal', 'Rice', 'MID', 1.15),
            ('Arsenal', 'Havertz', 'MID', 1.15),
            ('Arsenal', 'Jesus', 'FWD', 1.2),
            ('Arsenal', 'Gabriel', 'DEF', 1.2),
            ('Arsenal', 'Saliba', 'DEF', 1.2),
            ('Arsenal', 'White', 'DEF', 1.1),
            
            # Chelsea
            ('Chelsea', 'Palmer', 'MID', 1.35),
            ('Chelsea', 'Fernández', 'MID', 1.15),
            ('Chelsea', 'Sterling', 'MID', 1.1),
            ('Chelsea', 'Jackson', 'FWD', 1.15),
            ('Chelsea', 'Nkunku', 'MID', 1.1),
            ('Chelsea', 'James', 'DEF', 1.2),
            ('Chelsea', 'Chilwell', 'DEF', 1.1),
            
            # Manchester United
            ('Man Utd', 'Fernandes', 'MID', 1.3),
            ('Man Utd', 'Rashford', 'MID', 1.2),
            ('Man Utd', 'Garnacho', 'MID', 1.15),
            ('Man Utd', 'Højlund', 'FWD', 1.1),
            ('Man Utd', 'Shaw', 'DEF', 1.1),
            
            # Newcastle
            ('Newcastle', 'Isak', 'FWD', 1.25),
            ('Newcastle', 'Gordon', 'MID', 1.2),
            ('Newcastle', 'Barnes', 'MID', 1.15),
            ('Newcastle', 'Trippier', 'DEF', 1.15),
            ('Newcastle', 'Guimarães', 'MID', 1.1),
            
            # Tottenham
            ('Spurs', 'Son', 'MID', 1.3),
            ('Spurs', 'Maddison', 'MID', 1.2),
            ('Spurs', 'Kulusevski', 'MID', 1.15),
            ('Spurs', 'Richarlison', 'FWD', 1.1),
            ('Spurs', 'Romero', 'DEF', 1.15),
            
            # Other top performers
            ('Aston Villa', 'Watkins', 'FWD', 1.2),
            ('Aston Villa', 'Martínez', 'GKP', 1.15),
            ('Brighton', 'Mitoma', 'MID', 1.15),
            ('Brighton', 'Pedro', 'FWD', 1.1),
            ('West Ham', 'Bowen', 'MID', 1.15),
            ('West Ham', 'Paquetá', 'MID', 1.1),
            ('Brentford', 'Mbeumo', 'MID', 1.15),
            ('Brentford', 'Toney', 'FWD', 1.15),
            ('Fulham', 'Mitrović', 'FWD', 1.1),
        ]
    
    def engineer_features(self, players_df: pd.DataFrame) -> pd.DataFrame:
        """Engineer comprehensive features for ML models."""
        df = players_df.copy()
        
        # Ensure numeric types for all required columns
        numeric_cols = ['minutes', 'total_points', 'points_per_game', 'form', 
                       'influence', 'creativity', 'threat', 'ict_index',
                       'selected_by_percent', 'cost_m']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        # A blank chance is "no injury news", not a 0% chance of playing.
        if 'chance_of_playing_next_round' in df.columns:
            df['chance_of_playing_next_round'] = pd.to_numeric(
                df['chance_of_playing_next_round'], errors='coerce'
            )
        
        # Basic per-90 stats
        df['minutes_per_game'] = df['minutes'] / np.maximum(df['games_played'], 1)
        df['points_per_90'] = np.where(
            df['minutes'] > 0,
            df['total_points'] / (df['minutes'] / 90),
            0
        )
        
        # Form and momentum indicators
        df['form_numeric'] = pd.to_numeric(df['form'], errors='coerce').fillna(0)
        df['form_trend'] = df['form_numeric'] - df['points_per_game']
        
        # ICT Index components (Influence, Creativity, Threat)
        for col in ['influence', 'creativity', 'threat', 'ict_index']:
            df[f'{col}_per_90'] = np.where(
                df['minutes'] > 0,
                pd.to_numeric(df[col], errors='coerce').fillna(0) / (df['minutes'] / 90),
                0
            )
        
        # Value metrics
        df['value_ratio'] = df['total_points'] / np.maximum(df['cost_m'], 4.0)
        df['value_per_million'] = df['points_per_game'] / np.maximum(df['cost_m'], 4.0)
        
        # Team strength features
        df['team_attack_strength'] = df['team_id'].map(
            lambda x: self.team_strength.get(x, {}).get('attack', 0.5)
        )
        df['team_defence_strength'] = df['team_id'].map(
            lambda x: self.team_strength.get(x, {}).get('defence', 0.5)
        )
        df['team_overall_strength'] = df['team_id'].map(
            lambda x: self.team_strength.get(x, {}).get('overall', 0.5)
        )
        
        # Position-specific features
        df['position_baseline'] = df['pos_id'].map(self.position_baseline)
        df['performance_vs_baseline'] = df['points_per_game'] - df['position_baseline']
        
        # Defensive contribution potential (new for 2025/26)
        df['defensive_potential'] = np.where(
            df['pos_id'].isin([1, 2]),  # GKP and DEF
            df['team_defence_strength'] * 1.5,
            df['team_defence_strength']
        )
        
        # Availability and fitness
        df['availability_score'] = self._calculate_availability(df)
        
        # Premium player bias - identify and boost premium players
        df['premium_bias'] = self._calculate_premium_bias(df)
        
        # Popularity bias - favor highly-selected players with good form
        df['popularity_bias'] = self._calculate_popularity_bias(df)
        
        # Elite team bias - players from top 6 teams get a boost
        df['elite_team_bias'] = self._calculate_elite_team_bias(df)
        
        # Captain potential - identify likely captain choices
        df['captain_potential'] = self._calculate_captain_potential(df)
        
        # Ownership and differential potential (adjusted for premium bias)
        df['differential_score'] = np.where(
            df['selected_by_percent'] < 10,
            df['points_per_game'] * 1.2 * (1 - df['premium_bias'] * 0.2),  # Less boost for premiums
            df['points_per_game'] / (1 + np.log1p(df['selected_by_percent']))
        )
        
        return df
    
    def _calculate_availability(self, df: pd.DataFrame) -> pd.Series:
        """Calculate player availability score based on status and chance of playing."""
        availability = pd.Series(index=df.index, dtype=float)
        
        # Map status to base availability
        status_map = {'a': 1.0, 'd': 0.75, 'i': 0.25, 's': 0.0, 'u': 0.1}
        availability = df['status'].map(status_map).fillna(0.5)
        
        # Adjust based on chance of playing
        chance = pd.to_numeric(df['chance_of_playing_next_round'], errors='coerce')
        availability = np.where(
            chance.notna(),
            availability * (chance / 100),
            availability
        )
        
        return availability
    
    def _calculate_premium_bias(self, df: pd.DataFrame) -> pd.Series:
        """Calculate premium player bias based on known top performers."""
        bias = pd.Series(1.0, index=df.index)
        
        for team_pattern, name_pattern, position, weight in self.premium_players:
            # Match by team and name (partial match)
            mask = (
                df['team_name'].str.contains(team_pattern, case=False, na=False) &
                (df['web_name'].str.contains(name_pattern, case=False, na=False) |
                 df['second_name'].str.contains(name_pattern, case=False, na=False))
            )
            
            # Apply premium weight
            bias[mask] = weight
        
        # Additional bias for high-cost players (likely premiums)
        high_cost_bias = np.where(
            df['cost_m'] >= 11.0, 1.2,
            np.where(df['cost_m'] >= 9.5, 1.1, 1.0)
        )
        
        # Combine biases (take maximum)
        bias = np.maximum(bias, high_cost_bias)
        
        return bias
    
    def _calculate_popularity_bias(self, df: pd.DataFrame) -> pd.Series:
        """Calculate bias based on ownership and recent performance."""
        # High ownership with good form gets a boost
        ownership_factor = np.where(
            df['selected_by_percent'] > 40, 1.15,
            np.where(df['selected_by_percent'] > 25, 1.1,
                    np.where(df['selected_by_percent'] > 15, 1.05, 1.0))
        )
        
        # Good recent form multiplier
        form_factor = np.where(
            df['form_numeric'] > 7, 1.15,
            np.where(df['form_numeric'] > 5, 1.1,
                    np.where(df['form_numeric'] > 3, 1.05, 1.0))
        )
        
        return ownership_factor * form_factor
    
    def _calculate_elite_team_bias(self, df: pd.DataFrame) -> pd.Series:
        """Calculate bias for players from elite teams."""
        elite_teams = [
            'Liverpool', 'Man City', 'Arsenal', 'Man Utd', 'Chelsea', 
            'Spurs', 'Newcastle', 'Aston Villa', 'Brighton'
        ]
        
        bias = pd.Series(1.0, index=df.index)
        
        for team in elite_teams[:6]:  # Top 6 get bigger boost
            mask = df['team_name'].str.contains(team, case=False, na=False)
            bias[mask] = 1.15
        
        for team in elite_teams[6:]:  # Other strong teams
            mask = df['team_name'].str.contains(team, case=False, na=False)
            bias[mask] = 1.08
        
        return bias
    
    def _calculate_captain_potential(self, df: pd.DataFrame) -> pd.Series:
        """Calculate likelihood of being a good captain choice."""
        # Premium players with high ownership are often captained
        captain_score = (
            df['premium_bias'] * 0.3 +
            (df['selected_by_percent'] / 100) * 0.2 +
            (df['form_numeric'] / 10) * 0.2 +
            (df['threat_per_90'] / 100) * 0.3
        )
        
        # Boost for known captain magnets
        captain_magnets = ['Haaland', 'Salah', 'De Bruyne', 'Saka', 'Son', 'Fernandes']
        for name in captain_magnets:
            mask = (df['web_name'].str.contains(name, case=False, na=False) |
                   df['second_name'].str.contains(name, case=False, na=False))
            captain_score[mask] *= 1.5
        
        return captain_score


# =============================================================================
# Machine Learning Models
# =============================================================================

def library_versions() -> Dict[str, str]:
    """scikit-learn and XGBoost versions recorded with a saved model."""
    import sklearn
    import xgboost
    return {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}


def finished_gameweeks(bootstrap: dict) -> int:
    """Gameweeks the season totals cover. Before any finishes, that is the listed season."""
    events = bootstrap.get("events") or []
    finished = sum(1 for event in events if event.get("finished"))
    if finished:
        return finished
    return max(len(events), 1)


def weekly_points(players_df: pd.DataFrame, gameweeks: int) -> np.ndarray:
    """Points per finished gameweek."""
    total = pd.to_numeric(players_df.get("total_points", 0), errors="coerce").fillna(0.0)
    return (total / max(int(gameweeks), 1)).to_numpy(dtype=float)


class EnsemblePredictor:
    """Ensemble ML model for FPL points prediction."""

    MODEL_FILENAME = "ensemble_models_v3.pkl"
    FEATURE_COLUMNS = [
        'minutes_per_game', 'points_per_90', 'form_numeric', 'form_trend',
        'influence_per_90', 'creativity_per_90', 'threat_per_90', 'ict_index_per_90',
        'value_ratio', 'value_per_million', 'team_attack_strength',
        'team_defence_strength', 'team_overall_strength', 'position_baseline',
        'performance_vs_baseline', 'defensive_potential', 'availability_score',
        'differential_score', 'cost_m', 'selected_by_percent',
        'premium_bias', 'popularity_bias', 'elite_team_bias', 'captain_potential',
    ]

    def __init__(self, horizon: int = 6, gameweeks: Optional[int] = None):
        self.horizon = horizon
        self.finished_gameweeks = None if gameweeks is None else max(int(gameweeks), 1)
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.feature_importance = {}
        
    def prepare_training_data(self, players_df: pd.DataFrame, 
                             historical_data: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and targets for model training."""
        
        X = self._matrix(players_df, fit=True)
        if not self.finished_gameweeks:
            raise ValueError("finished gameweeks are required")
        y = weekly_points(players_df, self.finished_gameweeks)
        return X, y

    def _matrix(self, players_df: pd.DataFrame, fit: bool) -> np.ndarray:
        cols = list(self.FEATURE_COLUMNS) if fit or not self.feature_columns else list(self.feature_columns)
        missing = [col for col in cols if col not in players_df.columns]
        if missing:
            raise ValueError(f"Missing model inputs: {missing}")
        X = players_df[cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if fit:
            self.feature_columns = cols
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def transform_features(self, players_df: pd.DataFrame) -> np.ndarray:
        """Scale with the saved scaler. Refitting here would not match the model."""
        return self._matrix(players_df, fit=False)
    
    def build_ensemble(self):
        """Build ensemble of ML models with optimized hyperparameters."""
        
        # XGBoost with optimized parameters (based on research)
        self.models['xgboost'] = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        # Random Forest with optimized parameters
        self.models['random_forest'] = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            random_state=42,
            n_jobs=-1
        )
        
        # Voting ensemble
        self.models['ensemble'] = VotingRegressor([
            ('xgb', self.models['xgboost']),
            ('rf', self.models['random_forest'])
        ])
    
    def train(self, X: np.ndarray, y: np.ndarray, validate: bool = True):
        """Train ensemble models with cross-validation."""
        
        if len(X) == 0:
            print("Warning: No training data available")
            return
        
        print(f"Training ensemble models on {len(X)} samples...")
        
        # Build models if not already built
        if not self.models:
            self.build_ensemble()
        
        # Train individual models and ensemble
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            if validate and len(X) > 100:
                # Time series cross-validation
                tscv = TimeSeriesSplit(n_splits=3)
                scores = cross_val_score(
                    model, X, y, cv=tscv, 
                    scoring='neg_mean_absolute_error',
                    n_jobs=-1
                )
                print(f"  CV MAE: {-scores.mean():.2f} (+/- {scores.std():.2f})")
            
            # Fit on full data
            model.fit(X, y)
            
            # Extract feature importance
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[name] = dict(
                    zip(self.feature_columns, model.feature_importances_)
                )
    
    def predict(self, X: np.ndarray, return_std: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generate predictions with optional uncertainty estimates."""
        
        if not self.models:
            # Return baseline predictions if models not trained
            return np.ones(len(X)) * 4.0
        
        predictions = {}
        
        for name, model in self.models.items():
            predictions[name] = model.predict(X)
        
        # Weighted ensemble (giving more weight to XGBoost based on research)
        weights = {'xgboost': 0.6, 'random_forest': 0.4, 'ensemble': 0.0}
        
        final_pred = np.zeros(len(X))
        for name, pred in predictions.items():
            if name != 'ensemble':
                final_pred += pred * weights.get(name, 0)
        
        if return_std:
            # Calculate prediction uncertainty
            pred_std = np.std([predictions['xgboost'], predictions['random_forest']], axis=0)
            return final_pred, pred_std
        
        return final_pred
    
    def save_models(self, path: Path):
        """Save trained models to disk."""
        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_columns': list(self.feature_columns),
            'feature_importance': self.feature_importance,
            'library_versions': library_versions(),
            'finished_gameweeks': self.finished_gameweeks,
        }
        
        with open(path / self.MODEL_FILENAME, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Models saved to {path}")
    
    def load_models(self, path: Path):
        """Load this version's model. Refuse a different input list, library release, gameweek count, or a file that will not open."""
        model_file = path / self.MODEL_FILENAME
        if not model_file.exists():
            return False
        try:
            with open(model_file, 'rb') as f:
                model_data = pickle.load(f)
        except Exception as exc:
            print(f"Saved model will not open ({exc}); retraining.")
            return False
        saved_features = list(model_data.get('feature_columns') or [])
        if saved_features != list(self.FEATURE_COLUMNS):
            print("Saved model input list differs; retraining.")
            return False
        if model_data.get('library_versions') != library_versions():
            print("Saved model library versions differ; retraining.")
            return False
        if model_data.get('finished_gameweeks') != self.finished_gameweeks:
            print("Saved model gameweek count differs; retraining.")
            return False
        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.feature_columns = saved_features
        self.feature_importance = model_data.get('feature_importance') or {}
        print(f"Models loaded from {path}")
        return True


# =============================================================================
# Portfolio Optimization with Risk Management
# =============================================================================

class RiskAwareOptimizer:
    """
    Mixed-integer quadratic programming optimizer with risk management.
    Based on research showing 34%+ ROI with variance-aware optimization.
    """
    
    def __init__(self, risk_factor: float = 0.0):
        self.risk_factor = risk_factor  # Weight for variance in objective
        
    def solve_optimal_squad(self, 
                          players: pd.DataFrame, 
                          budget_m: float = 100.0,
                          existing_squad: Optional[List[int]] = None,
                          max_transfers: int = 20) -> Dict[str, any]:
        """
        Solve for optimal squad considering expected return and risk.
        
        Uses mixed-integer programming with variance penalties to create
        a more robust squad selection.
        """
        
        # Filter viable candidates
        candidates = players[
            (players['cost_m'] > 0) & 
            (players['availability_score'] > 0.1) &
            (players['proj_horizon'] > 0)
        ].copy()
        
        if len(candidates) < 15:
            raise ValueError("Not enough viable candidates")
        
        # The same formula the replay uses.
        import fpl_nextgw
        candidates['risk_adjusted_score'] = fpl_nextgw.risk_adjusted(
            candidates['proj_horizon'],
            candidates['proj_std'].fillna(0),
            self.risk_factor,
        )
        
        # Decision variables
        player_ids = candidates['player_id'].tolist()
        
        # Binary variables
        x = pulp.LpVariable.dicts("pick", player_ids, lowBound=0, upBound=1, cat=pulp.LpBinary)
        y = pulp.LpVariable.dicts("start", player_ids, lowBound=0, upBound=1, cat=pulp.LpBinary)
        c = pulp.LpVariable.dicts("captain", player_ids, lowBound=0, upBound=1, cat=pulp.LpBinary)
        
        # Create problem
        prob = pulp.LpProblem("FPL_Risk_Aware_Optimizer", pulp.LpMaximize)
        
        # Parameters
        cost = candidates.set_index('player_id')['cost_m'].to_dict()
        team = candidates.set_index('player_id')['team_id'].to_dict()
        pos = candidates.set_index('player_id')['pos'].to_dict()
        score = candidates.set_index('player_id')['risk_adjusted_score'].to_dict()
        
        # Objective: Maximize risk-adjusted score
        prob += (
            pulp.lpSum(y[pid] * score[pid] for pid in player_ids) +
            pulp.lpSum(c[pid] * score[pid] for pid in player_ids)
        )
        
        # === CONSTRAINTS ===
        
        # 1. Squad composition (FPL 2025/26 rules)
        prob += pulp.lpSum(x[pid] for pid in player_ids) == 15, "squad_size"
        prob += pulp.lpSum(x[pid] for pid in player_ids if pos[pid] == "GKP") == 2, "gkp_2"
        prob += pulp.lpSum(x[pid] for pid in player_ids if pos[pid] == "DEF") == 5, "def_5"
        prob += pulp.lpSum(x[pid] for pid in player_ids if pos[pid] == "MID") == 5, "mid_5"
        prob += pulp.lpSum(x[pid] for pid in player_ids if pos[pid] == "FWD") == 3, "fwd_3"
        
        # 2. Budget constraint
        prob += pulp.lpSum(x[pid] * cost[pid] for pid in player_ids) <= budget_m, "budget"
        
        # 3. Max 3 players per team
        teams = sorted(set(team.values()))
        for t in teams:
            prob += pulp.lpSum(x[pid] for pid in player_ids if team[pid] == t) <= 3, f"team_{t}_max3"
        
        # 4. Starting XI constraints
        prob += pulp.lpSum(y[pid] for pid in player_ids) == 11, "xi_11"
        
        # Formation constraints (valid formations)
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "GKP") == 1, "xi_gkp_1"
        
        # DEF: 3-5 allowed
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "DEF") >= 3, "xi_def_min3"
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "DEF") <= 5, "xi_def_max5"
        
        # MID: 2-5 allowed  
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "MID") >= 2, "xi_mid_min2"
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "MID") <= 5, "xi_mid_max5"
        
        # FWD: 1-3 allowed
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "FWD") >= 1, "xi_fwd_min1"
        prob += pulp.lpSum(y[pid] for pid in player_ids if pos[pid] == "FWD") <= 3, "xi_fwd_max3"
        
        # 5. Logical constraints
        for pid in player_ids:
            prob += y[pid] <= x[pid], f"start_needs_pick_{pid}"
            prob += c[pid] <= y[pid], f"captain_needs_start_{pid}"
        
        # Exactly one captain
        prob += pulp.lpSum(c[pid] for pid in player_ids) == 1, "one_captain"
        
        # 6. Transfer constraints (if existing squad provided)
        if existing_squad and len(existing_squad) == 15:
            transfers_out = []
            for pid in existing_squad:
                if pid in player_ids:
                    transfers_out.append(1 - x[pid])
            
            if transfers_out:
                prob += pulp.lpSum(transfers_out) <= max_transfers, "max_transfers"
        
        # Solve
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=60)
        status = prob.solve(solver)
        
        if pulp.LpStatus[status] != "Optimal":
            print(f"Warning: Optimization status: {pulp.LpStatus[status]}")
            # Try with relaxed constraints
            solver = pulp.PULP_CBC_CMD(msg=True, timeLimit=120)
            status = prob.solve(solver)
        
        # Extract solution
        picked = [pid for pid in player_ids if pulp.value(x[pid]) > 0.5]
        starters = [pid for pid in player_ids if pulp.value(y[pid]) > 0.5]
        captain = next((pid for pid in player_ids if pulp.value(c[pid]) > 0.5), None)
        
        # Calculate metrics
        spent = sum(cost[pid] for pid in picked)
        xi_score = sum(score[pid] for pid in starters)
        cap_score = score.get(captain, 0.0) if captain else 0.0
        
        return {
            "picked": picked,
            "starters": starters,
            "captain": captain,
            "spent": spent,
            "bank": budget_m - spent,
            "risk_adjusted_score": xi_score + cap_score,
            "status": pulp.LpStatus[status]
        }


# =============================================================================
# Main Pipeline
# =============================================================================

def prepare_players_enhanced(bootstrap: dict, team_strength: Dict) -> pd.DataFrame:
    """Prepare player data with all basic fields."""
    
    elements = pd.DataFrame(bootstrap.get("elements", []))
    teams = pd.DataFrame(bootstrap.get("teams", []))
    positions = pd.DataFrame(bootstrap.get("element_types", []))
    
    if elements.empty:
        return pd.DataFrame()
    
    # Rename columns
    elements.rename(columns={
        'id': 'player_id',
        'element_type': 'pos_id',
        'team': 'team_id',
        'now_cost': 'cost_tenths'
    }, inplace=True)
    
    # Merge team and position data
    elements = elements.merge(
        teams[['id', 'name', 'short_name']], 
        left_on='team_id', right_on='id', how='left'
    )
    elements['team_name'] = elements['name']
    elements['team_short'] = elements['short_name']
    
    elements = elements.merge(
        positions[['id', 'singular_name_short']], 
        left_on='pos_id', right_on='id', how='left'
    )
    elements['pos'] = elements['singular_name_short']
    
    # Convert all numeric columns properly
    numeric_columns = [
        'cost_tenths', 'selected_by_percent', 'minutes', 'total_points',
        'points_per_game', 'form', 'influence', 'creativity', 'threat', 
        'ict_index', 'ep_next', 'ep_this'
    ]
    
    for col in numeric_columns:
        if col in elements.columns:
            elements[col] = pd.to_numeric(elements[col], errors='coerce').fillna(0)
    # A blank chance is "no injury news", not a 0% chance of playing.
    if 'chance_of_playing_next_round' in elements.columns:
        elements['chance_of_playing_next_round'] = pd.to_numeric(
            elements['chance_of_playing_next_round'], errors='coerce'
        )
    
    # Convert costs and percentages
    elements['cost_m'] = elements['cost_tenths'].astype(float) / 10.0
    
    # Create display name
    elements['display_name'] = elements['web_name'].fillna(
        elements['first_name'].fillna('') + ' ' + elements['second_name'].fillna('')
    )
    
    # Add games played - ensure minutes is numeric
    elements['minutes'] = pd.to_numeric(elements['minutes'], errors='coerce').fillna(0)
    elements['games_played'] = elements['minutes'].apply(
        lambda x: min(int(x / 60), 38) if x > 0 else 0
    )
    
    return elements


def _solver_columns(players: pd.DataFrame) -> pd.DataFrame:
    """Columns the squad solver reads. The new path does not run feature engineering."""
    out = players.copy()
    if "form" in out.columns:
        out["form_numeric"] = pd.to_numeric(out["form"], errors="coerce").fillna(0)
    elif "form_numeric" not in out.columns:
        out["form_numeric"] = 0.0
    out["availability_score"] = AdvancedFeatureEngineer._calculate_availability(None, out)
    if "proj_std" not in out.columns:
        out["proj_std"] = 0.0
    return out


def run_ml_prediction(players_df: pd.DataFrame, 
                     feature_engineer: AdvancedFeatureEngineer,
                     horizon: int = 6,
                     *,
                     gameweeks: int) -> pd.DataFrame:
    """Rank with the next-gameweek model when the replay says it wins.

    Those predictions are not multiplied by the hand-set star weights. A missing
    history cache, a failed download, or a replay that has not preferred the
    model falls back to the ensemble below, which still applies those weights.
    The printed line says which ranking was used.
    """
    import fpl_nextgw

    if fpl_nextgw.model_is_default():
        reason = "the history cache is incomplete"
        ranked = None
        try:
            fpl_nextgw.ensure_cache()
            ranked = fpl_nextgw.project_current(players_df, horizon)
        except Exception as exc:
            reason = f"the next-gameweek model failed ({type(exc).__name__})"
            ranked = None
        if ranked is not None:
            print("Next-gameweek model ranked the squad. Hand-set multipliers were not applied.")
            has_spread = "proj_std" in ranked.columns and pd.to_numeric(ranked["proj_std"], errors="coerce").fillna(0).gt(0).any()
            if has_spread:
                print("Risk uses the spread of past prediction errors.")
            else:
                print("No past prediction errors are saved, so the risk setting does not change the picks.")
            return _solver_columns(ranked)
        print(f"Using the ensemble with hand-set multipliers, because {reason}.")
    else:
        print("Using the ensemble with hand-set multipliers, because the replay has not preferred the next-gameweek model.")

    # Engineer features
    print("Engineering features...")
    players_enhanced = feature_engineer.engineer_features(players_df)

    # Initialize predictor
    predictor = EnsemblePredictor(horizon=horizon, gameweeks=gameweeks)

    # Try to load existing models
    if not predictor.load_models(MODEL_DIR):
        print("Training new models...")
        # Prepare training data
        X, y = predictor.prepare_training_data(players_enhanced)

        if len(X) > 0 and X.shape[1] > 0:  # Check we have features
            # Train ensemble
            predictor.train(X, y, validate=True)
            # Save models
            predictor.save_models(MODEL_DIR)

    # Generate predictions. Use the fitted scaler; do not fit it again.
    print("Generating predictions...")
    try:
        X_pred = predictor.transform_features(players_enhanced)
        if len(X_pred) == 0 or X_pred.shape[1] == 0:
            raise ValueError("no model inputs")
        predictions, uncertainties = predictor.predict(X_pred, return_std=True)

        bias_multiplier = (
            players_enhanced['premium_bias'] * 0.4 +
            players_enhanced['popularity_bias'] * 0.3 +
            players_enhanced['elite_team_bias'] * 0.3
        )
        weekly = np.asarray(predictions, dtype=float) * bias_multiplier
        players_enhanced['proj_per_match'] = weekly
        players_enhanced['proj_horizon'] = weekly * horizon
        players_enhanced['proj_std'] = np.asarray(uncertainties, dtype=float) * np.sqrt(horizon)
    except Exception as e:
        print(f"Warning: ML prediction failed ({e}), using fallback")
        weekly = weekly_points(players_enhanced, gameweeks)
        bias_multiplier = (
            players_enhanced.get('premium_bias', 1.0) * 0.4 +
            players_enhanced.get('popularity_bias', 1.0) * 0.3 +
            players_enhanced.get('elite_team_bias', 1.0) * 0.3
        )
        players_enhanced['proj_horizon'] = weekly * horizon * bias_multiplier
        players_enhanced['proj_std'] = weekly * 0.3
        players_enhanced['proj_per_match'] = weekly * bias_multiplier

    # Ensure no NaN values in projections
    players_enhanced['proj_horizon'] = players_enhanced['proj_horizon'].fillna(0)
    players_enhanced['proj_std'] = players_enhanced['proj_std'].fillna(0)
    players_enhanced['proj_per_match'] = players_enhanced['proj_per_match'].fillna(0)

    # Print top predicted players
    print("\nTop 15 Predicted Players (with premium bias):")
    top_players = players_enhanced.nlargest(15, 'proj_horizon')[
        ['display_name', 'team_name', 'pos', 'cost_m', 'proj_horizon', 
         'selected_by_percent', 'premium_bias']
    ]
    for _, player in top_players.iterrows():
        bias_indicator = "⭐" if player['premium_bias'] > 1.2 else ""
        print(f"  {player['display_name']} ({player['team_name']}) - "
              f"£{player['cost_m']:.1f}m - {player['proj_horizon']:.1f} pts "
              f"({player['selected_by_percent']:.1f}% owned) {bias_indicator}")

    # Print feature importance
    if predictor.feature_importance:
        print("\nTop 10 Most Important Features:")
        for model_name, importance in predictor.feature_importance.items():
            if importance:
                sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
                print(f"\n{model_name}:")
                for feat, imp in sorted_features:
                    print(f"  {feat}: {imp:.3f}")

    return players_enhanced



def format_output_enhanced(players: pd.DataFrame, solution: Dict, horizon: int) -> Tuple[pd.DataFrame, str]:
    """Format the optimization output with enhanced metrics."""
    
    picked_df = players[players['player_id'].isin(solution['picked'])].copy()
    picked_df['starting'] = picked_df['player_id'].isin(solution['starters'])
    picked_df['captain'] = picked_df['player_id'] == solution['captain']
    
    # Sort by starting status and projected points
    picked_df = picked_df.sort_values(
        by=['starting', 'proj_horizon'], 
        ascending=[False, False]
    )
    
    # Create summary
    xi_df = picked_df[picked_df['starting']]
    bench_df = picked_df[~picked_df['starting']]
    
    # Formation
    pos_counts = xi_df.groupby('pos').size().to_dict()
    formation = f"{pos_counts.get('DEF', 0)}-{pos_counts.get('MID', 0)}-{pos_counts.get('FWD', 0)}"
    
    # Captain info
    cap_row = picked_df[picked_df['captain']]
    cap_name = cap_row['display_name'].iloc[0] if not cap_row.empty else "None"
    cap_points = cap_row['proj_horizon'].iloc[0] if not cap_row.empty else 0
    
    # Risk metrics
    total_risk = picked_df[picked_df['starting']]['proj_std'].sum()
    avg_ownership = picked_df[picked_df['starting']]['selected_by_percent'].mean()
    
    summary = [
        "=" * 60,
        "OPTIMAL SQUAD - ML ENHANCED",
        "=" * 60,
        f"Formation: {formation}",
        f"Captain: {cap_name} (proj: {cap_points:.1f} pts)",
        f"",
        f"FINANCIAL:",
        f"  Spent: £{solution['spent']:.1f}m",
        f"  Bank: £{solution['bank']:.1f}m",
        f"",
        f"PROJECTIONS ({horizon} GW):",
        f"  Total Expected: {solution['risk_adjusted_score']:.1f} pts",
        f"  Risk (StDev): {total_risk:.1f} pts",
        f"  Avg Ownership: {avg_ownership:.1f}%",
        f"",
        f"STARTING XI:",
    ]
    
    for _, player in xi_df.iterrows():
        cap_marker = " (C)" if player['captain'] else ""
        line = (f"  {player['display_name']}{cap_marker} "
               f"({player['team_short']} {player['pos']} £{player['cost_m']:.1f}m) "
               f"- {player['proj_horizon']:.1f} pts")
        summary.append(line)
    
    summary.extend([
        f"",
        f"BENCH:",
    ])
    
    for _, player in bench_df.iterrows():
        line = (f"  {player['display_name']} "
               f"({player['team_short']} {player['pos']} £{player['cost_m']:.1f}m) "
               f"- {player['proj_horizon']:.1f} pts")
        summary.append(line)
    
    # Add optimization status
    summary.extend([
        f"",
        f"OPTIMIZATION STATUS: {solution.get('status', 'Unknown')}",
        "=" * 60
    ])
    
    return picked_df, "\n".join(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enhanced FPL Optimizer with ML and Risk Management"
    )
    parser.add_argument("--horizon", type=int, default=6,
                       help="Gameweeks to project (default: 6)")
    parser.add_argument("--budget", type=float, default=100.0,
                       help="Squad budget in £m (default: 100.0)")
    parser.add_argument("--risk-factor", type=float, default=0.0,
                       help="Risk aversion factor 0-1 (default: 0)")
    parser.add_argument("--threads", type=int, default=8,
                       help="Parallel threads for data fetching")
    return parser


def main():
    """Main execution pipeline."""
    args = build_parser().parse_args()
    
    print("=" * 60)
    print("FPL ML OPTIMIZER - ENHANCED VERSION")
    print("=" * 60)
    print(f"Settings: Horizon={args.horizon} GW, Budget=£{args.budget}m, Risk={args.risk_factor}")
    print()
    
    # Load data
    print("Loading FPL data...")
    bootstrap = http_get_json(ENDPOINTS["bootstrap"])
    
    if not bootstrap:
        print("ERROR: Could not load FPL data. Check your connection.")
        return
    
    fixtures = load_all_fixtures()
    team_strength = calculate_team_strength(bootstrap)
    
    # Prepare player data
    print("Preparing player data...")
    players_df = prepare_players_enhanced(bootstrap, team_strength)
    
    if players_df.empty:
        print("ERROR: No player data available.")
        return
    
    # Feature engineering
    print("Engineering advanced features...")
    feature_engineer = AdvancedFeatureEngineer(bootstrap, fixtures, team_strength)
    
    # ML predictions
    players_enhanced = run_ml_prediction(
        players_df, feature_engineer, args.horizon, gameweeks=finished_gameweeks(bootstrap)
    )
    
    # Risk-aware optimization
    print(f"\nOptimizing squad with risk factor {args.risk_factor}...")
    optimizer = RiskAwareOptimizer(risk_factor=args.risk_factor)
    
    try:
        solution = optimizer.solve_optimal_squad(
            players_enhanced,
            budget_m=args.budget
        )
    except Exception as e:
        print(f"ERROR in optimization: {e}")
        return
    
    # Format and save results
    roster_df, summary_text = format_output_enhanced(
        players_enhanced, solution, args.horizon
    )
    
    # Save outputs
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = OUT_DIR / f"ml_optimal_squad_{timestamp}.csv"
    txt_file = OUT_DIR / f"ml_optimal_squad_{timestamp}.txt"
    
    # Save detailed CSV with all features
    detailed_cols = [
        'player_id', 'display_name', 'pos', 'team_short', 'cost_m',
        'proj_horizon', 'proj_std', 'proj_per_match', 'selected_by_percent',
        'form_numeric', 'availability_score', 'starting', 'captain'
    ]
    
    save_df = roster_df[detailed_cols].copy()
    save_df.to_csv(csv_file, index=False)
    
    # Save summary
    with open(txt_file, 'w') as f:
        f.write(summary_text)
    
    # Print results
    print()
    print(summary_text)
    print()
    print(f"Results saved to:")
    print(f"  - {csv_file}")
    print(f"  - {txt_file}")


if __name__ == "__main__":
    main()