import numpy as np
import pandas as pd

from build_features import INPUT_COLS_41, build


def raw_fixture():
    base = dict(
        league_key="test", league_name="Test League", season_label="25/26",
        sofascore_tournament_id=17, sofascore_season_id=1,
        league_power_rating=95.0, team_id=10, team_name="Team A",
        date_of_birth="2000-01-01",
    )
    rows = [
        # Striker: 1800 min, 10 goals (2 pens), 5 assists, 50 shots/25 on
        dict(player_id=1, player_name="Striker", position_code="F",
             height_cm=180, weight_kg=75, appearances=25, matches_started=20,
             minutes_played=1800, goals=10, assists=5, penalty_goals=2,
             total_shots=50, shots_on_target=25, key_passes=30,
             total_passes=600, dribbles_attempts=80, dribbles_success=40,
             tackles=10, interceptions=5, blocks=2, duels_won=60,
             duels_total=120, fouls_drawn=30, fouls_committed=20,
             yellow_cards=4, red_cards=1),
        # Defender: no shots, no key passes -> NaN pcts, ratio 0.0
        dict(player_id=2, player_name="Defender", position_code="D",
             height_cm=np.nan, weight_kg=np.nan, appearances=30,
             matches_started=30, minutes_played=2700, goals=1, assists=2,
             penalty_goals=0, total_shots=0, shots_on_target=0, key_passes=0,
             total_passes=1500, dribbles_attempts=10, dribbles_success=5,
             tackles=60, interceptions=40, blocks=20, duels_won=100,
             duels_total=160, fouls_drawn=10, fouls_committed=30,
             yellow_cards=6, red_cards=0),
        # Goalkeeper: excluded from output, counted in team totals
        dict(player_id=3, player_name="Keeper", position_code="G",
             height_cm=195, weight_kg=90, appearances=30, matches_started=30,
             minutes_played=2700, goals=0, assists=1, penalty_goals=0,
             total_shots=0, shots_on_target=0, key_passes=0,
             total_passes=900, dribbles_attempts=0, dribbles_success=0,
             tackles=0, interceptions=0, blocks=0, duels_won=0,
             duels_total=0, fouls_drawn=0, fouls_committed=1,
             yellow_cards=1, red_cards=0),
        # Low-minute sub: excluded (<450), counted in team totals
        dict(player_id=4, player_name="Sub", position_code="M",
             height_cm=170, weight_kg=65, appearances=10, matches_started=0,
             minutes_played=200, goals=1, assists=0, penalty_goals=0,
             total_shots=10, shots_on_target=5, key_passes=5,
             total_passes=100, dribbles_attempts=20, dribbles_success=10,
             tackles=5, interceptions=2, blocks=0, duels_won=10,
             duels_total=25, fouls_drawn=5, fouls_committed=5,
             yellow_cards=0, red_cards=0),
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def test_build():
    out = build(raw_fixture())
    assert list(out.columns[-41:]) == INPUT_COLS_41
    assert set(out["player_name"]) == {"Striker", "Defender"}
    assert set(out["position_group"]) <= {"DEF", "MID", "FWD"}

    s = out.set_index("player_name").loc["Striker"]
    assert s["shot_on_target_pct"] == 50.0
    assert s["non_penalty_conversion_pct"] == 16.0        # (10-2)/50
    assert s["non_penalty_goals_per90"] == 0.4            # 8 * 90/1800
    assert s["goals_assists_per90"] == 0.25               # assists ONLY
    assert s["playmaking_to_shooting_ratio"] == 30 / 80
    assert abs(s["discipline_cards_weighted_per90"] - 6 * 90 / 1800) < 1e-9
    # Team goals = 10+1+0+1 = 12 (GK and sub included in denominator)
    assert abs(s["team_goals_share_pct"] - 10 / 12 * 100) < 1e-9
    # Team assists = 5+2+1+0 = 8
    assert abs(s["team_assists_share_pct"] - 5 / 8 * 100) < 1e-9
    assert abs(s["bmi_proxy"] - 75 / 1.8 ** 2) < 1e-9
    assert s["start_rate_pct"] == 80.0

    d = out.set_index("player_name").loc["Defender"]
    assert np.isnan(d["shot_on_target_pct"])              # 0 shots -> NaN
    assert np.isnan(d["non_penalty_conversion_pct"])
    assert d["playmaking_to_shooting_ratio"] == 0.0       # sole exception
    assert np.isnan(d["height_cm"]) and np.isnan(d["bmi_proxy"])
    assert d["key_pass_per_100_passes"] == 0.0            # 0/1500 is real 0

    pct_cols = [c for c in INPUT_COLS_41 if c.endswith("_pct")]
    assert out[pct_cols].apply(lambda c: c.dropna().between(0, 100).all()).all()
    assert out["playmaking_to_shooting_ratio"].between(0, 1).all()
    print("OK", out.shape)


if __name__ == "__main__":
    test_build()
