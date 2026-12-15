# StatsBomb-Aligned Football Event Definitions & VLM Annotation Guide
> **Version:** `1.0.0` (Locked to `shared/contracts.py`)  
> **Audience:** CV / Gemini 2.5 Flash Event Extractor (`Partner B`) & `feature_bridge.py` (`Partner A`)

This specification defines exact, unambiguous football rules for extracting `events.json` (`VideoEventsPayload`) from player video clips so that downstream rates (`_per90`) and percentages (`%`) align with the **8,697-player `ML Project` training distribution**.

---

## 1. Global Annotation Rules (Mandatory for VLM Prompt)

1. **Target Player Exclusivity:** Log an event **only** when the highlighted target player (`target_track_id`) performs the action (or directly suffers a foul in `foul_won`). Ignore teammates' passes, shots, or tackles unless the target player is the direct actor.
2. **Zero Replay Double-Counting:** Broadcast highlights frequently replay goals, tackles, or near-misses from multiple angles. Log each physical match event **once** at its live-action `timestamp_sec`.
3. **Clip Window Normalization (`active_minutes`):** Record the exact net minutes of active match footage observed in `clip.active_minutes` (excluding halftime breaks or replay-only montages). Never emit raw counts without `active_minutes > 0`.
4. **No Double-Counting Across Event Types:** A single physical action maps to **one primary `event_type`**:
   - A 1v1 challenge against a ball-carrier is a **`tackle`** (do *not* also log it as a `duel`).
   - A 50/50 loose-ball contest or aerial header contest where neither player cleanly possessed the ball beforehand is a **`duel`** (do *not* also log it as a `tackle`).
   - *(Note: `feature_bridge.py` aggregates `tackles + loose-ball/aerial duels` when computing `duels_total_per90` to match API-Football conventions).*
5. **Conservative Confidence Rule:** Set `confidence` in `[0.0, 1.0]`. If occlusion or camera cuts hide the outcome (e.g., whether a long pass reached a teammate off-screen), either omit uncertain guesses (`confidence < 0.50`) or mark the outcome conservatively and note `"off_screen"` in `notes`.

---

## 2. Exact Event Definitions (StatsBomb Standard)

### 2.1 `pass`
Any intentional played ball from the target player to a teammate using foot, head, or chest (including crosses, through-balls, switches, cutbacks, corners, and free-kick deliveries; throw-ins count only if tagged `is_set_piece=true`).
* **Valid `outcome` values:**
  * `"complete"`: Ball reaches an intended teammate cleanly (or teammate controls possession first).
  * `"incomplete"`: Ball goes out of play, is intercepted by an opponent, or goes straight to the goalkeeper without a teammate touch.
  * `"blocked"`: Ball is blocked almost immediately (`< 2 meters`) by a closing defender before traveling into open space.
* **Sub-flags:**
  * `is_key_pass`: **`true` ONLY** if the receiving teammate takes a **shot** directly following the pass (usually within 1–3 touches without an intervening dribble past multiple defenders). Every assist is automatically `is_key_pass = true`.
  * `is_assist`: **`true` ONLY** if the pass directly leads to a **goal** scored by the teammate (with no major defender reset/clear in between; minor non-directional deflections still count as assists).
  * `is_set_piece`: **`true`** for corners, direct/indirect free-kick deliveries, or throw-ins.

> **Edge Case — Cross vs Shot:** A whipped ball from the wing aimed at teammates inside the box is a `pass` (`outcome="incomplete"` if cleared), **not** a `shot`, unless the ball clearly goes directly toward the goal frame as an intentional attempt to score.

---

### 2.2 `shot`
A deliberate attempt by the target player to score a goal (with foot or head) directed toward the opponent's goal frame.
* **Valid `outcome` values:**
  * `"goal"`: Ball completely crosses the goal line between the posts and under the crossbar (counts toward `shots_on_per90` AND `goals`).
  * `"saved"`: Shot would have entered the goal frame and is stopped/parried by the goalkeeper — or cleared off the goal line by a last-man defender (counts toward `shots_on_per90`).
  * `"blocked"`: Shot is blocked by an outfield defender before reaching the goalkeeper/goal line (**does NOT count** as `shots_on_per90`, counts only toward `shots_total_per90`).
  * `"off_target"`: Shot goes wide or over the crossbar without touching goalkeeper or goal frame (**does NOT count** as `shots_on_per90`).
  * `"woodwork"`: Shot strikes the post or crossbar and stays out (**does NOT count** as `shots_on_per90` in standard feeds).
* **Sub-flags:**
  * `is_penalty`: **`true`** if taken from the penalty spot (`penalty_scored_per90` vs `non_penalty_goals_per90`).
  * `is_set_piece`: **`true`** for direct free-kick shots.

---

### 2.3 `dribble` (StatsBomb "Take-On")
An **active 1v1 attempt** by the target player with the ball to beat/bypass an opposing defender.
* **Valid `outcome` values:**
  * `"success"`: Target player beats the defender (via skill move, burst of pace, drop of shoulder, or nutmeg) and **retains clean possession** past the defender.
  * `"fail"`: Defender tackles the ball away, forces the player out of bounds, or stops the forward dribble cleanly.
* **Crucial Distinction — Carry vs Dribble:** Simply running with the ball into uncontested open space (`Carry`) with no opposing defender actively challenging 1v1 is **NOT** a `dribble` event! Log `dribble` only when an opponent engages to stop the ball-carrier.

---

### 2.4 `tackle`
An attempt by the target player to **dispossess an opponent who currently has control of the ball**.
* **Valid `outcome` values:**
  * `"won"`: Target player wins the ball cleanly for their team or kicks it safely out of danger so the opponent loses possession.
  * `"lost"`: Opponent skips past the challenge (dribbled past) or retains possession after the tackle attempt.

---

### 2.5 `interception`
Target player anticipates and **cuts off an opponent's pass** without directly challenging the passer in possession.
* **Valid `outcome`:** `"success"` (even if the player touches and redirects the pass to break play, as long as the opponent pass fails to reach its target).
* **Boundary vs `tackle`:** If the opponent still had the ball at their feet, it is a `tackle`. If the ball was already traveling through the air/turf from an opponent pass, it is an `interception`.

---

### 2.6 `block`
Target player deliberately interposes their body, leg, or head to **stop an opponent's shot or cross**.
* **Valid `outcome`:** `"success"`.
* **Boundary vs `interception`:** Stopping a shot or high-velocity cross near the box = `block`; cutting off a normal pass in midfield/build-up = `interception`.

---

### 2.7 `duel` (Ground 50/50 & Aerial Contests)
A direct physical contest between the target player and an opponent for a **loose/unclaimed ball** or **aerial ball** (`duel_type` MUST be set!).
* **`duel_type` (Required):**
  * `"ground"`: Shoulder-to-shoulder or 50/50 race/challenge for a loose ball on the turf (where neither player clearly owned possession first).
  * `"aerial"`: Jumping contest to win a header from a long ball, goal kick, corner, or cross.
* **Valid `outcome` values:**
  * `"won"`: Target player wins first decisive contact sending the ball toward a teammate or gaining control.
  * `"lost"`: Opponent wins the header/50-50 challenge or forces target player off the ball cleanly.

---

### 2.8 `foul_won`
An opposing player commits an illegal challenge against the target player that the referee whistles as a free kick or penalty.
* **Valid `outcome`:** `"success"`.
* **Why It Matters:** Feeds both `fouls_drawn_per90` and `ball_retention_under_pressure_proxy = (dribbles_success + fouls_drawn) / (dribbles_attempts + fouls_drawn) * 100`.

---

### 2.9 `foul_committed`
The target player commits an illegal challenge against an opponent whistled by the referee.
* **Valid `outcome`:** `"complete"`.
* **`card` attribute:** `"none"`, `"yellow"`, `"second_yellow"`, or `"red"`.

---

## 3. Mapping Events to the 40 ML Features (`feature_bridge.py` Reference)

| ML Feature Group | Exact Formula from `events.json` (`active_minutes = M`) |
|---|---|
| `non_penalty_goals_per90` | `(non_penalty_goals * 90) / M` |
| `penalty_scored_per90` | `(penalty_goals * 90) / M` |
| `goals_assists_per90` | `(assists * 90) / M` |
| `shots_total_per90`, `shots_on_per90` | `shots_on = count(outcome in {"goal", "saved"})`; `(count * 90) / M` |
| `shot_on_target_pct` | `(shots_on / shots_total) * 100` (`None` if `shots_total == 0`) |
| `non_penalty_conversion_pct` | `(non_penalty_goals / non_penalty_shots) * 100` (`None` if `0`) |
| `passes_total_per90`, `passes_key_per90` | `(passes_total * 90) / M`, `(key_passes * 90) / M` |
| `key_pass_per_100_passes` | `(key_passes / passes_total) * 100` (`None` if `passes_total == 0`) |
| `playmaking_to_shooting_ratio` | `key_passes / (shots_total + key_passes)` (`None` if denominator `0`) |
| `dribbles_attempts_per90`, `dribbles_success_per90` | `(attempts * 90) / M`, `(success * 90) / M` |
| `dribble_success_pct` | `(dribbles_success / dribbles_attempts) * 100` (`None` if `0`) |
| `ball_retention_under_pressure_proxy` | `((dribbles_success + fouls_won) / (dribbles_attempts + fouls_won)) * 100` |
| `tackles_total_per90`, `tackles_interceptions_per90`, `tackles_blocks_per90` | `tackles_total = count(event=="tackle" & outcome=="won")`; `(count * 90) / M` |
| `duels_total_per90`, `duels_won_per90`, `duel_win_pct` | `duels_total = count(tackle) + count(duel) + count(dribble) + count(foul_won)`; `duels_won = won(tackle) + won(duel) + success(dribble) + count(foul_won)` *(or direct `tackle + duel`)* |
| `on_ball_involvement_per90` | `touch_proxy = passes_total + shots_total + dribbles_attempts + (tackles_won + interceptions + blocks) + fouls_won`; `(touch_proxy * 90) / M` |
| `passing/shooting/dribbling/defensive_volume_share_pct` | `(component / touch_proxy) * 100` |
| `defensive_duel_intensity_per90` | `((def_actions + fouls_committed) * 90) / M` |
| `discipline_cards_weighted_per90` | `((yellow + 2*second_yellow + 3*red) * 90) / M` |
| `team_*_share_pct` (6 cols) | Computed only when `team_totals` is provided; capped to `[0, 100]`; `None` in highlight-clip mode. |

---

## 4. Drop-In System Prompt Snippet for Gemini 2.5 Flash (`Partner B`)

```text
You are an elite StatsBomb-certified football video analyst.
Inspect the clipped sequences around the highlighted target player (Track ID: {target_track_id}, Name: {player_name}).
Output ONLY valid JSON matching `VideoEventsPayload` (`schema_version = "1.0.0"`).

Strict rules:
1. Log ONLY events performed by (or fouls suffered directly by) the target player.
2. Ignore slow-motion replays—never log the same match action twice.
3. Allowed `event_type` values: pass, shot, dribble, tackle, interception, block, duel, foul_won, foul_committed.
4. Distinguish clearly:
   - Open-space running with the ball is NOT a `dribble`; log `dribble` only on active 1v1 take-ons.
   - Stopping an opponent's pass = `interception`; challenging a ball-carrier = `tackle`; stopping a shot/cross = `block`; 50/50 loose ball or header = `duel` (must include `duel_type`: "ground" or "aerial").
   - Set `is_key_pass=true` ONLY if a teammate shoots directly from that pass; `is_assist=true` ONLY if that shot scores a goal.
   - Shot hitting defender = "blocked" (not on target); goalkeeper save = "saved" (on target); post/bar = "woodwork".
5. Provide realistic `confidence` in [0.0, 1.0] and concise 1-line `notes` for every event.
```
