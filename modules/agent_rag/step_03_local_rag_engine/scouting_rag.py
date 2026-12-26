"""Local Hybrid RAG index over New Galácticos datasets (API FB + NextGen) & ML scouting docs."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.core.config import settings
from backend.app.services.csv_repository import PlayerCSVRepository, normalize_text

logger = logging.getLogger(__name__)


CURATED_KNOWLEDGE_CHUNKS: list[dict[str, str]] = [
    {
        "source": "ML_MODELS_REFERENCE · Model 1 (Tactical Role Classifier)",
        "title": "11-Role Outfield Tactical Taxonomy",
        "text": (
            "Model 1 classifies outfield players into 11 tactical roles across 3 position groups: "
            "FWD (Goal_Threat_Winger, Complete_Forward, Target_Poacher, Creative_Winger), "
            "MID (Playmaker, Box_to_Box_Midfielder, Deep_Lying_Playmaker, Defensive_Destroyer), "
            "DEF (Attacking_Fullback, Ball_Playing_Defender, Traditional_Defender). "
            "It uses a soft-voting ensemble of PLRMultiTaskRoleNet (0.2381), CatBoost (0.4232), LightGBM (0.0076), and XGBoost (0.3311). "
            "Verified holdout accuracy: Top-1 85.12%, Top-2 98.58%, Macro-F1 0.8274."
        ),
    },
    {
        "source": "ML_MODELS_REFERENCE · Model 2 (Playing Style Matching)",
        "title": "Style Twins & Cross-Position Similarity Engine",
        "text": (
            "Model 2 uses a 32-D Denoising Metric Autoencoder combined with 11-D Hellinger Role Posteriors "
            "to build a 43-D Hybrid Tactical Embedding scored by cosine similarity mapped to 0-100. "
            "Supports filtered similarity across both API Football (7,033 players, 36 leagues) and NextGen 2025/26 (17,724 players), "
            "allowing queries like finding players similar to Lionel Messi in the Egyptian Premier League under age 24. "
            "Verified benchmarks: Same-Pos@5 100%, Same-Role@5 81.95%, Role Overlap@5 97.25%."
        ),
    },
    {
        "source": "ML_MODELS_REFERENCE · Model 3 (U23 Breakout Detector & xRating)",
        "title": "Age-Blind Zero-Shot U23 Breakout & xRating",
        "text": (
            "Model 3 is trained strictly on Senior players (Age > 23, n=5,510) and evaluated zero-shot on unseen U23 prospects (n=1,457). "
            "It predicts calibrated Breakout Probability and Expected Rating (xRating) against Senior 80th percentile cutoffs: "
            "DEF 7.038, FWD 7.097, MID 7.107. Verified U23 ROC-AUC = 0.9434, Usage-Blind ROC-AUC = 0.9208 (used automatically for video clips), "
            "xRating RMSE = 0.1081, R2 = 0.7316."
        ),
    },
    {
        "source": "DATA_HYGIENE · 41-Feature Contract & MNAR Rules",
        "title": "Zero-Hallucination 41-Column ML Schema",
        "text": (
            "All models consume the exact 41-column schema (position_group + 40 numeric stats). "
            "Missing unattempted ratios (zero denominators) remain None/NaN (MNAR) and are imputed cleanly by PositionGroupImputer "
            "with zero-fill for rates and within-position medians for percentages/biometrics. All percentage columns are strictly clamped to [0, 100]. "
            "Note: goals_assists_per90 in the API-Football training schema represents pure assists per 90 (goals.assists), "
            "and playmaking_to_shooting_ratio equals passes_key / (shots_total + passes_key)."
        ),
    },
    {
        "source": "CV_PIPELINE · Video Tracking & Physical Telemetry",
        "title": "Chunked GPU Computer Vision & Pitch Calibration",
        "text": (
            "The CV pipeline runs Roboflow Football-trained YOLO or RF-DETR with ByteTrack, camera motion compensation (CMC), "
            "SigLIP visual ReID anchor locking, and automated 2D Pitch Homography calibration to extract passes, key passes, dribbles, "
            "tackles, interceptions, shots, top speed (km/h), distance per 90 (km), and sprint count per 90. "
            "Long videos auto-split into 60-second chunks with cross-chunk ReID stitching."
        ),
    },
    {
        "source": "DATASETS · API Football vs NextGen Pools",
        "title": "Dual-Pool Scouting Architecture",
        "text": (
            "New Galácticos provides two integrated pools: "
            "1) API Football (7,033 outfield players across 36 leagues including Premier League Egypt, Saudi Pro League, Botola Pro, Top-5 Europe) with 41/41 observed ML features and official portraits; "
            "2) NextGen 2025/26 (17,724 unique players including 321 Egyptian Premier League players and GKs) with live Transfermarkt-style Market Value EUR valuations for Bargain/Fair Value/Premium audits and Budget XI building."
        ),
    },
]


def _chunk_markdown(path: Path, max_chars: int = 900) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    chunks: list[dict[str, str]] = []
    sections = re.split(r"\n(?=#{1,3}\s+)", raw)
    for sec in sections:
        sec_clean = sec.strip()
        if len(sec_clean) < 80:
            continue
        first_line = sec_clean.splitlines()[0].lstrip("#").strip()[:100]
        text = re.sub(r"\s+", " ", sec_clean)[:max_chars]
        chunks.append(
            {
                "source": f"docs/{path.name} · {first_line}",
                "title": first_line,
                "text": text,
            }
        )
    return chunks


class ScoutingRAGIndex:
    """Fast local TF-IDF RAG engine over scouting docs + unified player corpus."""

    def __init__(self, repo: PlayerCSVRepository):
        self.repo = repo
        self.doc_chunks: list[dict[str, str]] = []
        self._doc_vectorizer: Optional[TfidfVectorizer] = None
        self._doc_matrix: Any = None

        self._player_meta: list[dict[str, Any]] = []
        self._player_vectorizer: Optional[TfidfVectorizer] = None
        self._player_matrix: Any = None
        self._build_indices()

    def _build_indices(self) -> None:
        # 1. Documentation & Methodology Knowledge Base
        chunks = list(CURATED_KNOWLEDGE_CHUNKS)
        docs_dir = settings.root_dir / "docs"
        for fname in ("ML_MODELS_REFERENCE.md", "ARCHITECTURE.md", "CV_PIPELINE_AND_OPERATIONS.md"):
            chunks.extend(_chunk_markdown(docs_dir / fname))
        self.doc_chunks = chunks
        if chunks:
            doc_texts = [f"{c['title']} {c['text']}" for c in chunks]
            self._doc_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
            self._doc_matrix = self._doc_vectorizer.fit_transform(doc_texts)

        # 2. Unified Player Semantic Profile Index (API FB + high-signal NextGen rows, fast tuple iteration)
        p_texts: list[str] = []
        p_meta: list[dict[str, Any]] = []

        def _add_df(df: Any, source: str) -> None:
            if df is None or df.empty:
                return
            cols = list(df.columns)
            col_idx = {c: i for i, c in enumerate(cols)}
            i_pid = col_idx.get("player_id")
            i_nm = col_idx.get("name")
            i_tm = col_idx.get("team")
            i_lgd = col_idx.get("league_display")
            i_lg = col_idx.get("league")
            i_ct = col_idx.get("country")
            i_pos = col_idx.get("position")
            i_pg = col_idx.get("position_group")
            i_mlpg = col_idx.get("ml_position_group")
            i_age = col_idx.get("age")
            i_mv = col_idx.get("market_value_eur")
            i_rt = col_idx.get("rating")
            for row in df.itertuples(index=False, name=None):
                nm = str(row[i_nm] or "") if i_nm is not None else ""
                tm = str(row[i_tm] or "") if i_tm is not None else ""
                lg_raw = row[i_lgd] if (i_lgd is not None and row[i_lgd]) else (row[i_lg] if i_lg is not None else "")
                lg = str(lg_raw or "")
                ct = str(row[i_ct] or "") if (i_ct is not None and row[i_ct] == row[i_ct]) else ""
                pos = str(row[i_pos] or "") if i_pos is not None else ""
                pg = str(row[i_pg] or "") if i_pg is not None else ""
                ml_pg = str(row[i_mlpg] or "") if (i_mlpg is not None and row[i_mlpg] == row[i_mlpg]) else ""
                age = row[i_age] if i_age is not None else None
                age_ok = age is not None and age == age
                age_tag = f"age {int(age)}" if age_ok else ""
                u23_tag = "u23 youth prospect young" if (age_ok and float(age) <= 23) else ""
                mv = row[i_mv] if i_mv is not None else None
                mv_ok = mv is not None and mv == mv and float(mv) > 0
                mv_tag = f"value {round(float(mv)/1e6, 1)}M" if mv_ok else ""
                rt = row[i_rt] if i_rt is not None else None
                rt_ok = rt is not None and rt == rt
                rt_tag = f"rating {round(float(rt), 2)}" if rt_ok else ""
                p_texts.append(f"{normalize_text(nm)} {nm} {tm} {lg} {ct} {pos} {pg} {ml_pg} {age_tag} {u23_tag} {mv_tag} {rt_tag}")
                p_meta.append(
                    {
                        "player_id": int(row[i_pid]) if i_pid is not None else 0,
                        "name": nm,
                        "team": tm,
                        "league": lg,
                        "country": ct,
                        "position": pos,
                        "position_group": pg,
                        "age": int(age) if age_ok else None,
                        "rating": round(float(rt), 2) if rt_ok else None,
                        "market_value_eur": round(float(mv), 0) if mv_ok else None,
                        "dataset": source,
                    }
                )

        _add_df(self.repo.api_df, "api_football")
        # Include NextGen players (>= 180 min or notable value) so index stays ultra-fast (< 0.5s build)
        ng = self.repo.df
        if not ng.empty:
            ng_sub = ng[(ng["minutes"].fillna(0) >= 180) | (ng["market_value_eur"].fillna(0) >= 500_000)]
            _add_df(ng_sub, "nextgen")

        self._player_meta = p_meta
        if p_texts:
            self._player_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True)
            self._player_matrix = self._player_vectorizer.fit_transform(p_texts)
            logger.info("ScoutingRAGIndex built: %d doc chunks, %d player profiles.", len(chunks), len(p_meta))

    def search_knowledge(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        if not query.strip() or self._doc_vectorizer is None or self._doc_matrix is None:
            return []
        q_norm = self._expand_query_bilingual(query)
        q_vec = self._doc_vectorizer.transform([q_norm])
        scores = (self._doc_matrix @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(-scores)[:top_k]
        out: list[dict[str, Any]] = []
        for idx in top_idx:
            sc = float(scores[int(idx)])
            if sc <= 0.02:
                continue
            ch = self.doc_chunks[int(idx)]
            out.append({"source": ch["source"], "title": ch["title"], "text": ch["text"], "score": round(sc, 3)})
        return out

    def search_players_semantic(self, query: str, top_k: int = 8, dataset: Optional[str] = None) -> list[dict[str, Any]]:
        if not query.strip() or self._player_vectorizer is None or self._player_matrix is None:
            return []
        q_norm = self._expand_query_bilingual(query)
        q_vec = self._player_vectorizer.transform([q_norm])
        scores = (self._player_matrix @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(-scores)[: top_k * 4]
        out: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for idx in top_idx:
            sc = float(scores[int(idx)])
            if sc <= 0.03:
                break
            meta = self._player_meta[int(idx)]
            if dataset and dataset in ("api_football", "nextgen") and meta["dataset"] != dataset:
                continue
            nk = normalize_text(meta["name"])
            if nk in seen_names:
                continue
            seen_names.add(nk)
            item = dict(meta)
            item["rag_score"] = round(sc, 3)
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    @staticmethod
    def _expand_query_bilingual(query: str) -> str:
        """Bridge common Arabic football scouting terms into English index tokens for bilingual RAG."""
        replacements = {
            "المصري": "Egypt EGY Premier League",
            "مصر": "Egypt EGY",
            "السعودي": "Saudi Pro League KSA",
            "السعودية": "Saudi Pro League KSA",
            "المغربي": "Morocco Botola Pro MAR",
            "القطري": "Qatar Stars League QAT",
            "الانجليزي": "England Premier League ENG",
            "الاسباني": "Spain La Liga ESP",
            "الايطالي": "Italy Serie A ITA",
            "الالماني": "Germany Bundesliga GER",
            "الفرنسي": "France Ligue 1 FRA",
            "ميسي": "Lionel Messi",
            "صلاح": "Mohamed Salah",
            "مبابي": "Kylian Mbappe",
            "هالاند": "Erling Haaland",
            "يامال": "Lamine Yamal",
            "بيلينجهام": "Jude Bellingham",
            "ساكا": "Bukayo Saka",
            "مرموش": "Omar Marmoush",
            "زيزو": "Ahmed Sayed Zizo",
            "امام عاشور": "Emam Ashour",
            "مهاجم": "FWD FW striker forward complete forward poacher",
            "جناح": "FWD FW winger LW RW",
            "صانع العاب": "MID MF playmaker AM CAM",
            "خط وسط": "MID MF midfielder CM CDM",
            "وسط": "MID MF midfielder",
            "مدافع": "DEF DF defender CB",
            "ظهير": "DEF DF fullback LB RB",
            "حارس": "GK goalkeeper",
            "شباب": "u23 youth prospect young",
            "ناشئ": "u23 youth prospect young",
            "موديل": "model tactical role style matching u23 breakout xRating",
            "تقييم": "rating xRating breakout",
            "فيديو": "video CV tracking homography calibration speed distance",
        }
        extra: list[str] = [query, normalize_text(query)]
        q_low = query.lower()
        for ar, en in replacements.items():
            if ar in query or ar in q_low:
                extra.append(en)
        return " ".join(extra)
