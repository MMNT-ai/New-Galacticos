"""Portable domain constants, leakage-safe transformers, and lookup helpers for ML & API inference."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

SEED = 42

ROLE_TO_POS: dict[str, str] = {
    "Poacher_Finisher": "FWD",
    "Deep_Lying_Forward": "FWD",
    "Target_Man": "FWD",
    "Wide_Forward_Dribbler": "FWD",
    "Advanced_Playmaker_10": "MID",
    "Deep_Lying_Playmaker_Regista": "MID",
    "Box_To_Box_Midfielder": "MID",
    "Ball_Winning_Destroyer": "MID",
    "Ball_Playing_Defender": "DEF",
    "Attacking_Fullback_Wingback": "DEF",
    "Stopper_Defender": "DEF",
}

ORDERED_ROLES: list[str] = list(ROLE_TO_POS.keys())

LEAGUE_POWER_RANKINGS: dict[str, float] = {
    "UEFA Champions League (World)": 96.0,
    "Premier League (England)": 95.0,
    "La Liga (Spain)": 91.5,
    "Bundesliga (Germany)": 90.5,
    "Serie A (Italy)": 90.5,
    "Ligue 1 (France)": 86.5,
    "Serie A (Brazil)": 84.5,
    "UEFA Europa League (World)": 84.0,
    "CONMEBOL Libertadores (World)": 83.0,
    "Primeira Liga (Portugal)": 82.0,
    "Eredivisie (Netherlands)": 80.5,
    "Jupiler Pro League (Belgium)": 80.0,
    "Championship (England)": 79.5,
    "Liga Profesional Argentina (Argentina)": 79.0,
    "Süper Lig (Turkey)": 77.0,
    "UEFA Europa Conference League (World)": 77.0,
    "Major League Soccer (USA)": 76.0,
    "Liga MX (Mexico)": 76.0,
    "Czech Liga (Czech-Republic)": 75.5,
    "Super League 1 (Greece)": 75.0,
    "Ekstraklasa (Poland)": 74.5,
    "Superliga (Denmark)": 74.0,
    "Eliteserien (Norway)": 73.5,
    "Super League (Switzerland)": 72.5,
    "Bundesliga (Austria)": 72.0,
    "Premier League (Russia)": 71.5,
    "Premiership (Scotland)": 70.5,
    "Allsvenskan (Sweden)": 70.0,
    "Premier League (Ukraine)": 69.5,
    "Pro League (Saudi-Arabia)": 69.0,
    "K League 1 (South-Korea)": 68.5,
    "NB I (Hungary)": 67.5,
    "Premier League (Egypt)": 66.5,
    "Botola Pro (Morocco)": 65.5,
    "Stars League (Qatar)": 65.0,
    "Super League (China)": 64.0,
}

RATE_ZERO_FILL_COLS: list[str] = [
    "non_penalty_goals_per90", "goals_assists_per90", "shots_total_per90", "shots_on_per90",
    "passes_total_per90", "passes_key_per90", "dribbles_attempts_per90", "dribbles_success_per90",
    "tackles_total_per90", "tackles_interceptions_per90", "tackles_blocks_per90",
    "duels_total_per90", "duels_won_per90", "fouls_drawn_per90", "fouls_committed_per90",
    "penalty_scored_per90", "cards_yellow_per90",
    "on_ball_involvement_per90", "defensive_duel_intensity_per90", "discipline_cards_weighted_per90",
    "team_goals_share_pct", "team_assists_share_pct", "team_shots_share_pct",
    "team_key_passes_share_pct", "team_passes_share_pct", "team_goal_contributions_share_pct",
]

STAT_FEATURES_CORE: list[str] = [
    "height_cm", "weight_kg", "bmi_proxy",
    "shot_on_target_pct", "non_penalty_conversion_pct", "duel_win_pct", "dribble_success_pct",
    "passing_volume_share_pct", "shooting_volume_share_pct", "dribbling_volume_share_pct",
    "defensive_volume_share_pct", "playmaking_to_shooting_ratio", "key_pass_per_100_passes",
    "ball_retention_under_pressure_proxy", "on_ball_involvement_per90", "defensive_duel_intensity_per90",
    "discipline_cards_weighted_per90", "non_penalty_goals_per90", "goals_assists_per90",
    "shots_total_per90", "shots_on_per90", "passes_total_per90", "passes_key_per90",
    "dribbles_attempts_per90", "dribbles_success_per90", "tackles_total_per90",
    "tackles_interceptions_per90", "tackles_blocks_per90", "duels_total_per90", "duels_won_per90",
    "fouls_drawn_per90", "fouls_committed_per90", "team_goals_share_pct", "team_assists_share_pct",
    "team_shots_share_pct", "team_key_passes_share_pct", "team_passes_share_pct",
]

STYLE_EXTRA_COLS: list[str] = ["penalty_scored_per90", "cards_yellow_per90", "team_goal_contributions_share_pct"]

# Exact 40 base stats + position_group = canonical 41 model inputs
BASE_STAT_COLS_40: list[str] = list(dict.fromkeys(STAT_FEATURES_CORE + STYLE_EXTRA_COLS))
INPUT_COLS_41: list[str] = ["position_group"] + BASE_STAT_COLS_40
USAGE_COLS_2: list[str] = ["start_rate_pct", "minutes_per_appearance"]

MISSING_FLAG_CANDIDATES: list[str] = [
    "non_penalty_goals_per90", "non_penalty_conversion_pct",
    "tackles_blocks_per90", "shots_on_per90", "dribbles_success_per90", "height_cm",
]


def get_league_tier(power_rating: float) -> str:
    """Assign league quality tier from calibrated 0-100 league power score."""
    if pd.isna(power_rating):
        return "Unknown"
    if power_rating >= 86.0:
        return "Tier 1 (Top-5 / UCL)"
    if power_rating >= 79.0:
        return "Tier 2 (Strong Feeder)"
    if power_rating >= 71.0:
        return "Tier 3 (Mid-Tier)"
    return "Tier 4 (Emerging)"


def normalize_text(text: object) -> str:
    """Accent-insensitive, punctuation-normalized ASCII search key."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", ascii_only.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class PositionGroupImputer(BaseEstimator, TransformerMixin):
    """Fold-safe position-aware imputer with semantic MNAR event-rate handling."""

    def __init__(
        self,
        group_col: str = "position_group",
        num_cols: list[str] | None = None,
        semantic: bool = True,
        add_missing_indicators: bool = True,
        zero_fill_cols: list[str] | None = None,
    ):
        self.group_col = group_col
        self.num_cols = num_cols
        self.semantic = semantic
        self.add_missing_indicators = add_missing_indicators
        self.zero_fill_cols = zero_fill_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PositionGroupImputer":
        cols = self.num_cols if self.num_cols is not None else [
            c for c in X.select_dtypes(include=[np.number]).columns if c != self.group_col
        ]
        self.cols_ = [c for c in cols if c in X.columns]
        self.zero_cols_ = set(self.zero_fill_cols if self.zero_fill_cols is not None else RATE_ZERO_FILL_COLS)
        self.group_medians_ = X.groupby(self.group_col)[self.cols_].median()
        self.global_medians_ = X[self.cols_].median()
        self.flag_cols_ = [
            c for c in MISSING_FLAG_CANDIDATES if c in self.cols_ and X[c].isna().mean() >= 0.03
        ] if self.add_missing_indicators else []
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.add_missing_indicators and self.flag_cols_:
            for c in self.flag_cols_:
                out[f"{c}_is_missing"] = out[c].isna().astype(np.float32)

        for col in self.cols_:
            if self.semantic and col in self.zero_cols_:
                out[col] = out[col].fillna(0.0)
            else:
                fill_vals = out[self.group_col].map(self.group_medians_[col]).fillna(self.global_medians_[col])
                out[col] = out[col].fillna(fill_vals).fillna(0.0)
        return out


class ScoutingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Pure row-wise domain features derived strictly from prediction-time stats."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ScoutingFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled:
            return X.copy()

        out = X.copy()
        eps = 0.25

        def get(col: str, default: float = 0.0) -> pd.Series:
            return out[col].fillna(default) if col in out.columns else pd.Series(default, index=out.index)

        def_actions = get("tackles_total_per90") + get("tackles_interceptions_per90") + get("tackles_blocks_per90")
        out["fe_defensive_actions_per90"] = def_actions
        out["fe_np_goal_contrib_per90"] = get("non_penalty_goals_per90") + get("goals_assists_per90")

        att_vol = get("shots_total_per90") + get("passes_key_per90") + get("dribbles_success_per90")
        out["fe_attack_vs_defense_logratio"] = np.log1p(np.maximum(att_vol, 0.0)) - np.log1p(np.maximum(def_actions, 0.0))
        out["fe_shot_accuracy_smooth"] = get("shots_on_per90") / (np.maximum(get("shots_total_per90"), 0.0) + eps)
        out["fe_carry_threat_per90"] = get("dribbles_success_per90") + get("fouls_drawn_per90")
        out["fe_creativity_per_touch"] = get("passes_key_per90") / (np.maximum(get("on_ball_involvement_per90"), 0.0) + 1.0)
        out["fe_pass_to_defense_ratio"] = np.log1p(np.maximum(get("passes_total_per90"), 0.0)) - np.log1p(np.maximum(def_actions, 0.0))
        out["fe_physical_duel_index"] = (get("height_cm", 180.0) - 165.0) * (get("duel_win_pct", 50.0) / 100.0)
        out["fe_interception_share"] = get("tackles_interceptions_per90") / (np.maximum(def_actions, 0.0) + eps)
        out["fe_block_share"] = get("tackles_blocks_per90") / (np.maximum(def_actions, 0.0) + eps)
        return out


class WithinPositionQuantileTransformer(BaseEstimator, TransformerMixin):
    """Leakage-free empirical percentile/rank normalizer fitted per position_group."""

    def __init__(
        self,
        group_col: str = "position_group",
        num_cols: list[str] | None = None,
        output_distribution: str = "uniform",
        append: bool = True,
        n_quantiles: int = 400,
        random_state: int = SEED,
    ):
        self.group_col = group_col
        self.num_cols = num_cols
        self.output_distribution = output_distribution
        self.append = append
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "WithinPositionQuantileTransformer":
        if self.num_cols is None:
            cols = [c for c in X.select_dtypes(include=[np.number]).columns if c != self.group_col and not c.endswith("_is_missing")]
        else:
            cols = [c for c in self.num_cols if c in X.columns]
        self.cols_ = cols

        self.transformers_: dict[str, QuantileTransformer] = {}
        for grp, sub in X.groupby(self.group_col):
            nq = min(self.n_quantiles, max(10, len(sub)))
            qt = QuantileTransformer(
                n_quantiles=nq,
                output_distribution=self.output_distribution,
                subsample=100_000,
                random_state=self.random_state,
            )
            qt.fit(sub[self.cols_].to_numpy(dtype=np.float64))
            self.transformers_[str(grp)] = qt

        nq_all = min(self.n_quantiles, max(10, len(X)))
        self.global_qt_ = QuantileTransformer(
            n_quantiles=nq_all,
            output_distribution=self.output_distribution,
            subsample=100_000,
            random_state=self.random_state,
        ).fit(X[self.cols_].to_numpy(dtype=np.float64))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        arr = np.zeros((len(X), len(self.cols_)), dtype=np.float32)
        groups = X[self.group_col].astype(str).to_numpy()
        raw_vals = X[self.cols_].to_numpy(dtype=np.float64)

        for grp in np.unique(groups):
            idx = np.where(groups == grp)[0]
            qt = self.transformers_.get(grp, self.global_qt_)
            arr[idx] = qt.transform(raw_vals[idx]).astype(np.float32)

        if self.append:
            rank_cols = [f"{c}_pos_q" for c in self.cols_]
            out = pd.concat([out, pd.DataFrame(arr, columns=rank_cols, index=out.index)], axis=1)
        else:
            for j, c in enumerate(self.cols_):
                out[c] = arr[:, j]
        return out


class FrameEncoder(BaseEstimator, TransformerMixin):
    """Convert a cleaned DataFrame into a float32 model matrix (with position one-hot encoding)."""

    def __init__(self, group_col: str = "position_group", scale_numeric: bool = False):
        self.group_col = group_col
        self.scale_numeric = scale_numeric

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FrameEncoder":
        self.num_cols_ = [c for c in X.columns if c != self.group_col]
        transformers: list[tuple[str, Any, list[str]]] = [
            ("num", StandardScaler() if self.scale_numeric else "passthrough", self.num_cols_)
        ]
        self.has_group_ = self.group_col in X.columns
        if self.has_group_:
            transformers.append(
                ("pos", OneHotEncoder(categories=[["DEF", "MID", "FWD"]], sparse_output=False, handle_unknown="ignore"), [self.group_col])
            )
        self.ct_ = ColumnTransformer(transformers)
        self.ct_.fit(X)
        self.feature_names_ = list(self.num_cols_) + (["pos_DEF", "pos_MID", "pos_FWD"] if self.has_group_ else [])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.ct_.transform(X).astype(np.float32)


def build_tabular_preprocessor(
    num_cols: list[str] | None = None,
    semantic: bool = True,
    add_fe: bool = True,
    add_pos_q: bool = True,
    scale: bool = False,
) -> Pipeline:
    """Assemble leakage-free preprocessing pipeline compatible with both trees and neural nets."""
    cols = num_cols or BASE_STAT_COLS_40
    steps: list[tuple[str, Any]] = [
        ("imp", PositionGroupImputer(
            group_col="position_group",
            num_cols=cols,
            semantic=semantic,
            add_missing_indicators=True,
        ))
    ]
    if add_fe:
        steps.append(("fe", ScoutingFeatureEngineer(enabled=True)))
    if add_pos_q:
        steps.append(("pos_q", WithinPositionQuantileTransformer(
            group_col="position_group",
            output_distribution="uniform",
            append=True,
            random_state=SEED,
        )))
    steps.append(("enc", FrameEncoder(group_col="position_group", scale_numeric=scale)))
    return Pipeline(steps)


def mask_and_renormalize(
    proba: np.ndarray,
    pos_arr: np.ndarray,
    classes: list[str] | np.ndarray,
    role_to_pos: dict[str, str] | None = None,
) -> np.ndarray:
    """Zero out cross-position roles and renormalize probabilities per player."""
    r2p = role_to_pos or ROLE_TO_POS
    classes_arr = np.asarray(classes)
    out = np.zeros_like(proba, dtype=np.float64)
    for pos in ("DEF", "MID", "FWD"):
        mask = np.array([r2p[c] == pos for c in classes_arr], dtype=bool)
        rows = np.where(pos_arr == pos)[0]
        if len(rows) == 0:
            continue
        sub = np.clip(proba[np.ix_(rows, mask)], 1e-9, 1.0)
        sub /= sub.sum(axis=1, keepdims=True)
        out[np.ix_(rows, mask)] = sub
    return out
