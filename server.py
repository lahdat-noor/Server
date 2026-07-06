# =========================================================
# VERIFIED SERVER BUILD
# FastConformer -> original process_chunk_text / SequentialTracker
# Required live route: POST /quran-fastconformer-window
# Build: FC_CONTEXT_ACCUMULATION_V8
# =========================================================

from pathlib import Path
import re
import sqlite3
import threading
import wave
import time
from difflib import SequenceMatcher
from collections import defaultdict

import librosa
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from rapidfuzz import fuzz
from quran_asr_onnx import quran_asr


# =========================================================
# Paths and settings
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "quran.db"
AUDIO_DIR = BASE_DIR / "received_audio"
AUDIO_DIR.mkdir(exist_ok=True)

LATEST_AUDIO_PATH = AUDIO_DIR / "latest_imam_chunk.wav"

DEVICE = "cpu"

SILENCE_RMS_THRESHOLD = 0.003

# Safety limit for word-level Catch-up inside one long ayah.
# Small gaps are filled from the official Quran text; large jumps keep the
# original behavior to avoid displaying a long section based on a bad match.
MAX_WORD_CATCH_UP_GAP = 8

# Explicit recitation lock states. A new rakah always starts locked to
# Al-Fatiha. FastConformer text is never allowed to break the active lock.
FATIHA_LOCKED = "FATIHA_LOCKED"
WAITING_FOR_NEXT_SURAH = "WAITING_FOR_NEXT_SURAH"
SURAH_LOCKED = "SURAH_LOCKED"

FATIHA_SURAH = 1
FATIHA_LAST_AYAH = 7

# A normal (non-opening-letter) surah start can be accepted immediately only
# when the transcript is very strong. Otherwise the same surah must be seen
# again in a later audio window.
NEW_SURAH_STRONG_SCORE = 97
NEW_SURAH_CONFIRM_SCORE = 88

# V8 accumulates evidence from several overlapping FastConformer windows.
# A noisy single window cannot lock a surah, while two different ayahs that
# support the same surah can confirm it quickly.
DISCOVERY_MAX_WINDOWS = 6
DISCOVERY_MIN_SCORE = 82
DISCOVERY_MIN_MARGIN = 7.0
DISCOVERY_CONFIRM_POINTS = 34.0


# =========================================================
# Load Quran audio model once
# =========================================================

print("FastConformer Quran ASR will load lazily on first status/live request.")


# =========================================================
# Load Quran database once
# =========================================================

if not DB_PATH.exists():
    raise FileNotFoundError(f"Quran database was not found: {DB_PATH}")

with sqlite3.connect(DB_PATH) as conn:
    quran_df = pd.read_sql_query(
        """
        SELECT
            sora,
            sora_name_ar,
            aya_no,
            aya_text_emlaey,
            aya_text_tashkil
        FROM quran
        ORDER BY sora, aya_no
        """,
        conn
    )

print(f"Total Quran ayahs loaded: {len(quran_df)}")


# =========================================================
# Arabic text helpers
# =========================================================

def normalize_arabic(text):
    text = str(text)

    arabic_diacritics = re.compile(r"""
        ّ | َ | ً | ُ | ٌ | ِ | ٍ | ْ | ـ
    """, re.VERBOSE)

    text = re.sub(arabic_diacritics, "", text)
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ٱ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")

    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


quran_df["normalized_text"] = quran_df["aya_text_emlaey"].apply(normalize_arabic)


def contains_basmala(text):
    normalized = normalize_arabic(text)

    basmala_full = normalize_arabic("بسم الله الرحمن الرحيم")
    basmala_alt = normalize_arabic("بسم الله الرحمان الرحيم")

    return basmala_full in normalized or basmala_alt in normalized


def get_basmala_display():
    return "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"


def looks_like_basmala(text):
    """
    Accepts small FastConformer spelling errors such as:
    "بم الله الرحمن الرحيم".

    This does not choose an ayah. It only canonicalizes the known Basmala
    phrase before the original matcher receives it.
    """
    normalized = normalize_arabic(text)
    target = normalize_arabic("بسم الله الرحمن الرحيم")
    words = normalized.split()

    if "الله" not in words:
        return False

    has_rahman_family = any(
        word.startswith("الرحم")
        for word in words
    )

    if not has_rahman_family:
        return False

    return (
        fuzz.ratio(normalized, target) >= 78
        or fuzz.token_set_ratio(normalized, target) >= 86
    )


# =========================================================
# Quran opening letters (Al-Huruf Al-Muqatta'ah)
# =========================================================

# All 14 opening-letter forms found at the beginnings of 29 surahs.
# Some forms belong to one surah only, while others are shared by several
# surahs. Shared forms are displayed immediately, then the next confirmed
# ayah resolves the correct surah without guessing.
QURAN_OPENINGS = {
    "الم": {
        "surahs": [2, 3, 29, 30, 31, 32],
        "display": "الٓمٓ"
    },
    "المص": {
        "surahs": [7],
        "display": "الٓمٓصٓ"
    },
    "الر": {
        "surahs": [10, 11, 12, 14, 15],
        "display": "الٓر"
    },
    "المر": {
        "surahs": [13],
        "display": "الٓمٓر"
    },
    "كهيعص": {
        "surahs": [19],
        "display": "كٓهيعٓصٓ"
    },
    "طه": {
        "surahs": [20],
        "display": "طه"
    },
    "طسم": {
        "surahs": [26, 28],
        "display": "طسٓمٓ"
    },
    "طس": {
        "surahs": [27],
        "display": "طسٓ"
    },
    "يس": {
        "surahs": [36],
        "display": "يسٓ"
    },
    "ص": {
        "surahs": [38],
        "display": "صٓ"
    },
    "حم": {
        "surahs": [40, 41, 42, 43, 44, 45, 46],
        "display": "حمٓ"
    },
    "ق": {
        "surahs": [50],
        "display": "قٓ"
    },
    "ن": {
        "surahs": [68],
        "display": "نٓ"
    }
}


# Azure can return either the written letters or their spoken letter names.
# Every alias is normalized with the same function used by the Quran matcher.
OPENING_ALIASES_RAW = {
    "الم": [
        "الم",
        "ألف لام ميم",
        "الف لام ميم"
    ],
    "المص": [
        "المص",
        "ألف لام ميم صاد",
        "الف لام ميم صاد",
        "ألف لام ميم ص",
        "الف لام ميم ص"
    ],
    "الر": [
        "الر",
        "ألف لام راء",
        "الف لام راء",
        "ألف لام را",
        "الف لام را"
    ],
    "المر": [
        "المر",
        "ألف لام ميم راء",
        "الف لام ميم راء",
        "ألف لام ميم را",
        "الف لام ميم را"
    ],
    "كهيعص": [
        "كهيعص",
        "كاف هاء ياء عين صاد",
        "كاف ها يا عين صاد",
        "كاف هاء يا عين صاد"
    ],
    "طه": [
        "طه",
        "طا ها",
        "طا هاء",
        "طاء ها",
        "طاء هاء",
        "طاها"
    ],
    "طسم": [
        "طسم",
        "طا سين ميم",
        "طاء سين ميم"
    ],
    "طس": [
        "طس",
        "طا سين",
        "طاء سين"
    ],
    "يس": [
        "يس",
        "يا سين",
        "ياء سين",
        "ياسين"
    ],
    "ص": [
        "ص",
        "صاد"
    ],
    "حم": [
        "حم",
        "حا ميم",
        "حاء ميم"
    ],
    "حم عسق": [
        "حم عسق",
        "حا ميم عسق",
        "حاء ميم عسق",
        "حا ميم عين سين قاف",
        "حاء ميم عين سين قاف"
    ],
    "عسق": [
        "عسق",
        "عين سين قاف"
    ],
    "ق": [
        "ق",
        "قاف"
    ],
    "ن": [
        "ن",
        "نون"
    ]
}


OPENING_ALIAS_MAP = {}

for canonical_opening, aliases in OPENING_ALIASES_RAW.items():
    for alias in aliases:
        OPENING_ALIAS_MAP[
            normalize_arabic(alias)
        ] = canonical_opening


def detect_quran_opening(text):
    """Returns a canonical opening-letter form for an exact alias match."""
    normalized = normalize_arabic(text)
    return OPENING_ALIAS_MAP.get(normalized)


def is_reliable_chunk_text(text, min_words=2):
    normalized = normalize_arabic(text)
    words = normalized.split()

    if len(words) < min_words:
        return False

    if len(normalized) < 8:
        return False

    return True


def clean_display_text_for_recitation(display_text, transcribed_text):
    original_display_text = str(display_text).strip()

    # إذا التقط المودل البسملة كاملة، نعرض النص الرسمي مباشرة
    if contains_basmala(transcribed_text):
        return get_basmala_display()

    cleaned_text = original_display_text.replace(
        "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
        ""
    ).strip()

    cleaned_text = cleaned_text.replace(
        "بسم الله الرحمن الرحيم",
        ""
    ).strip()

    # إذا كانت الآية نفسها هي البسملة، لا نرجع نصًا فارغًا
    if not cleaned_text:
        normalized_original = normalize_arabic(
            original_display_text
        )

        normalized_basmala = normalize_arabic(
            "بسم الله الرحمن الرحيم"
        )

        if normalized_original == normalized_basmala:
            return get_basmala_display()

    if not cleaned_text:
        return get_basmala_display()

    return cleaned_text


# =========================================================
# Quran matching
# =========================================================

def locate_verse_from_db(
    transcribed_text,
    min_score=85,
    allowed_surahs=None
):
    """
    Locate the best Quran ayah while respecting the active surah lock.

    allowed_surahs=None means a global search is intentionally allowed
    (only while waiting to identify a new surah). Any list/set value limits
    the search before scoring, so an unrelated surah can never win.
    """
    normalized_input = normalize_arabic(transcribed_text)
    input_words = normalized_input.split()
    input_word_set = set(input_words)

    if allowed_surahs is None:
        search_rows = quran_df
    else:
        allowed_set = {int(surah) for surah in allowed_surahs}
        search_rows = quran_df[quran_df["sora"].isin(allowed_set)]

    candidates = []

    for _, row in search_rows.iterrows():
        ayah_text = row["normalized_text"]
        ayah_words = ayah_text.split()
        ayah_word_set = set(ayah_words)

        overlap_words = input_word_set.intersection(ayah_word_set)
        overlap_count = len(overlap_words)

        if len(ayah_words) <= 2 and len(input_words) > 3:
            continue

        if len(input_words) > 2 and overlap_count < 2:
            continue

        partial_score = fuzz.partial_ratio(normalized_input, ayah_text)
        token_score = fuzz.token_set_ratio(normalized_input, ayah_text)
        final_score = (partial_score * 0.6) + (token_score * 0.4)

        candidates.append({
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": int(row["aya_no"]),
            "score": round(final_score, 2),
            "partial_score": round(partial_score, 2),
            "token_score": round(token_score, 2),
            "overlap_count": overlap_count,
            "plain_text": row["aya_text_emlaey"],
            "display_text": row["aya_text_tashkil"]
        })

    if not candidates:
        return {
            "status": "NO_CANDIDATES",
            "best_match": None,
            "top_candidates": []
        }

    candidates = sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]
    status = (
        "MATCH_FOUND"
        if best["score"] >= min_score
        else "NO_CONFIDENT_MATCH"
    )

    return {
        "status": status,
        "best_match": best,
        "top_candidates": candidates[:10]
    }

def find_exact_short_ayah_candidates(
    chunk_text,
    max_words=3,
    allowed_surahs=None
):
    normalized_chunk = normalize_arabic(chunk_text)
    chunk_words = normalized_chunk.split()

    if len(chunk_words) > max_words:
        return []

    if allowed_surahs is None:
        search_rows = quran_df
    else:
        allowed_set = {int(surah) for surah in allowed_surahs}
        search_rows = quran_df[quran_df["sora"].isin(allowed_set)]

    matches = []

    for _, row in search_rows.iterrows():
        ayah_norm = row["normalized_text"]
        ayah_words = ayah_norm.split()

        if len(ayah_words) <= max_words and normalized_chunk == ayah_norm:
            matches.append({
                "surah": int(row["sora"]),
                "surah_name": row["sora_name_ar"],
                "ayah": int(row["aya_no"]),
                "score": 100.0,
                "overlap_count": len(chunk_words),
                "plain_text": row["aya_text_emlaey"],
                "display_text": row["aya_text_tashkil"]
            })

    return matches

def get_display_phrase(
    chunk_text,
    official_display_text,
    max_words=10,
    min_words=4,
    min_match_words=2
):
    official_words = official_display_text.split()
    official_norm_words = [
        normalize_arabic(word)
        for word in official_words
    ]

    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words:
        return official_display_text

    if len(official_words) <= max_words:
        return official_display_text

    if not chunk_norm_words:
        return official_display_text

    matcher = SequenceMatcher(
        None,
        official_norm_words,
        chunk_norm_words
    )

    match = matcher.find_longest_match(
        0,
        len(official_norm_words),
        0,
        len(chunk_norm_words)
    )

    if match.size < min_match_words:
        return official_display_text

    start = match.a
    end = match.a + match.size

    while (end - start) < min_words:
        if end < len(official_words):
            end += 1
        elif start > 0:
            start -= 1
        else:
            break

    if (end - start) > max_words:
        end = start + max_words

    return " ".join(official_words[start:end])


def get_display_phrase_with_span(
    chunk_text,
    official_display_text,
    max_words=10,
    min_words=4,
    min_match_words=2
):
    """
    Builds the same display phrase as get_display_phrase, while also returning
    the displayed word range inside the official ayah.

    The returned indexes are used only for long-ayah word catch-up. If a safe
    word span cannot be identified, both indexes are returned as None so the
    existing display behavior remains unchanged.
    """
    official_words = official_display_text.split()
    official_norm_words = [
        normalize_arabic(word)
        for word in official_words
    ]

    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words or not chunk_norm_words:
        return official_display_text, None, None

    matcher = SequenceMatcher(
        None,
        official_norm_words,
        chunk_norm_words
    )

    match = matcher.find_longest_match(
        0,
        len(official_norm_words),
        0,
        len(chunk_norm_words)
    )

    if match.size < min_match_words:
        return official_display_text, None, None

    start = match.a
    end = match.a + match.size

    while (end - start) < min_words:
        if end < len(official_words):
            end += 1
        elif start > 0:
            start -= 1
        else:
            break

    if (end - start) > max_words:
        end = start + max_words

    display_phrase = " ".join(official_words[start:end])

    return display_phrase, start, end



# =========================================================
# Catch-up
# =========================================================

def get_missing_ayahs_for_display(surah, from_ayah, to_ayah):
    """
    Returns the official Quran text for every missing ayah after the last
    displayed ayah and through the newly detected ayah.
    """
    rows = quran_df[
        (quran_df["sora"] == surah)
        & (quran_df["aya_no"] > from_ayah)
        & (quran_df["aya_no"] <= to_ayah)
    ].sort_values("aya_no")

    messages = []

    for _, row in rows.iterrows():
        messages.append({
            "mode": "QURAN",
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": int(row["aya_no"]),
            "text": row["aya_text_tashkil"],
            "decision": "CATCH_UP_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        })

    return messages


# =========================================================
# Sequential tracker
# =========================================================

class SequentialTracker:
    def __init__(self, max_forward_jump=1, resync_score=98):
        self.max_forward_jump = max_forward_jump
        self.resync_score = resync_score
        self.reset()

    def reset(self):
        # A new rakah always begins locked to Al-Fatiha. last_surah remains
        # None until the first Fatiha ayah is actually confirmed.
        self.phase = FATIHA_LOCKED
        self.locked_surah = FATIHA_SURAH

        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None

        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.pending_opening_display = None

        # Tracks whether Al-Fatiha's basmala was already emitted in this rakah.
        # This lets a late first FastConformer match catch up from the start
        # without duplicating a basmala that was already shown.
        self.fatiha_basmala_seen = False

        self.new_surah_candidate = None
        self.new_surah_candidate_count = 0

        # Post-Fatiha context accumulated across overlapping ASR windows.
        # Each entry represents one window and keeps only the best candidate
        # for each surah, so one noisy window cannot vote repeatedly.
        self.discovery_window_id = 0
        self.discovery_history = []
        self.discovery_last_summary = {}

    def clear_new_surah_discovery(self):
        self.new_surah_candidate = None
        self.new_surah_candidate_count = 0
        self.discovery_window_id = 0
        self.discovery_history = []
        self.discovery_last_summary = {}

    def get_discovery_summary(self):
        return self.discovery_last_summary

    def consider_new_surah_evidence(
        self,
        locator_result,
        chunk_text,
        unique_exact_short=False
    ):
        """
        Return a confirmed candidate only after strong immediate evidence or
        accumulated evidence from multiple windows. The accumulated path
        requires different ayahs from the same surah, preventing a repeated
        noisy fragment from locking the tracker.
        """
        if self.phase != WAITING_FOR_NEXT_SURAH:
            return None

        candidates = list(
            (locator_result or {}).get("top_candidates") or []
        )
        if not candidates:
            return None

        words = normalize_arabic(chunk_text).split()
        best = candidates[0]

        if int(best["surah"]) == self.last_surah:
            candidates = [
                candidate for candidate in candidates
                if int(candidate["surah"]) != self.last_surah
            ]
            if not candidates:
                return None
            best = candidates[0]

        if unique_exact_short:
            confirmed = dict(best)
            confirmed["_discovery_start_ayah"] = int(best["ayah"])
            confirmed["_discovery_windows"] = 1
            confirmed["_discovery_distinct_ayahs"] = 1
            self.clear_new_surah_discovery()
            return confirmed

        best_score = float(best.get("score", 0))
        best_overlap = int(best.get("overlap_count", 0))

        different_surah_scores = [
            float(candidate.get("score", 0))
            for candidate in candidates[1:]
            if int(candidate["surah"]) != int(best["surah"])
        ]
        runner_score = max(different_surah_scores) if different_surah_scores else 0.0
        immediate_margin = best_score - runner_score

        strong_immediate = (
            best_score >= NEW_SURAH_STRONG_SCORE
            and len(words) >= 4
            and best_overlap >= 3
            and immediate_margin >= 6.0
        )

        if strong_immediate:
            prior_ayahs = []
            prior_windows = 0
            for window in self.discovery_history:
                prior = window["candidates"].get(int(best["surah"]))
                if prior is not None:
                    prior_ayahs.append(int(prior["ayah"]))
                    prior_windows += 1

            confirmed = dict(best)
            confirmed["_discovery_start_ayah"] = min(
                prior_ayahs + [int(best["ayah"])]
            )
            confirmed["_discovery_windows"] = prior_windows + 1
            confirmed["_discovery_distinct_ayahs"] = len(
                set(prior_ayahs + [int(best["ayah"])])
            )
            self.clear_new_surah_discovery()
            return confirmed

        # Two-word fragments such as "تنزيل الكتاب" are useful as weak
        # history but can never confirm a surah by themselves.
        if len(words) < 2:
            return None

        best_per_surah = {}
        for candidate in candidates:
            surah = int(candidate["surah"])
            if surah == self.last_surah:
                continue

            score = float(candidate.get("score", 0))
            overlap = int(candidate.get("overlap_count", 0))
            required_score = (
                90 if len(words) == 2 else DISCOVERY_MIN_SCORE
            )
            if score < required_score or overlap < 2:
                continue

            previous = best_per_surah.get(surah)
            if previous is None or (score, overlap) > (
                float(previous.get("score", 0)),
                int(previous.get("overlap_count", 0)),
            ):
                best_per_surah[surah] = dict(candidate)

        if not best_per_surah:
            return None

        self.discovery_window_id += 1
        self.discovery_history.append({
            "window_id": self.discovery_window_id,
            "text": normalize_arabic(chunk_text),
            "candidates": best_per_surah,
        })
        self.discovery_history = self.discovery_history[-DISCOVERY_MAX_WINDOWS:]

        aggregate = defaultdict(lambda: {
            "points": 0.0,
            "windows": set(),
            "ayahs": set(),
            "best_candidate": None,
            "latest_candidate": None,
        })

        current_window_candidates = best_per_surah
        for window in self.discovery_history:
            for surah, candidate in window["candidates"].items():
                score = float(candidate.get("score", 0))
                overlap = int(candidate.get("overlap_count", 0))
                points = max(0.0, score - 80.0) * 1.2 + overlap * 3.0

                if (
                    self.pending_candidate_surahs
                    and surah in self.pending_candidate_surahs
                ):
                    points += 3.0

                item = aggregate[surah]
                item["points"] += points
                item["windows"].add(window["window_id"])
                item["ayahs"].add(int(candidate["ayah"]))
                item["latest_candidate"] = candidate

                previous_best = item["best_candidate"]
                if previous_best is None or (
                    score, overlap
                ) > (
                    float(previous_best.get("score", 0)),
                    int(previous_best.get("overlap_count", 0)),
                ):
                    item["best_candidate"] = candidate

        ranked = sorted(
            aggregate.items(),
            key=lambda pair: (
                pair[1]["points"],
                len(pair[1]["ayahs"]),
                len(pair[1]["windows"]),
            ),
            reverse=True,
        )

        self.discovery_last_summary = {
            str(surah): {
                "points": round(data["points"], 2),
                "windows": len(data["windows"]),
                "ayahs": sorted(data["ayahs"]),
            }
            for surah, data in ranked[:5]
        }

        if not ranked:
            return None

        winner_surah, winner = ranked[0]
        runner_points = ranked[1][1]["points"] if len(ranked) > 1 else 0.0
        winner_margin = winner["points"] - runner_points

        confirmed = (
            len(words) >= 3
            and len(winner["windows"]) >= 2
            and len(winner["ayahs"]) >= 2
            and winner["points"] >= DISCOVERY_CONFIRM_POINTS
            and winner_margin >= DISCOVERY_MIN_MARGIN
        )

        if not confirmed:
            return None

        chosen = current_window_candidates.get(winner_surah)
        if chosen is None:
            chosen = winner["latest_candidate"] or winner["best_candidate"]

        result = dict(chosen)
        result["_discovery_start_ayah"] = min(winner["ayahs"])
        result["_discovery_windows"] = len(winner["windows"])
        result["_discovery_distinct_ayahs"] = len(winner["ayahs"])
        result["_discovery_points"] = round(winner["points"], 2)
        self.clear_new_surah_discovery()
        return result

    def current_allowed_surahs(self):
        if self.phase == FATIHA_LOCKED:
            return [FATIHA_SURAH]

        # A single opening-letter hypothesis is not a lock. FastConformer can
        # hallucinate short forms such as "حم" from the tail of "آمين" or from
        # silence. Keep global discovery open until the following Quran text
        # confirms one of the candidate surahs.
        if self.phase == SURAH_LOCKED and self.locked_surah is not None:
            return [self.locked_surah]

        # Global search is allowed only while waiting to identify a new surah.
        return None

    def set_pending_opening(self, opening, candidate_surahs, display_text=None):
        self.pending_opening = opening
        self.pending_candidate_surahs = list(candidate_surahs)
        self.pending_opening_display = display_text
        self.clear_new_surah_discovery()

    def clear_pending_opening(self):
        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.pending_opening_display = None

    def lock_new_surah(self, surah, ayah, display_text):
        self.phase = SURAH_LOCKED
        self.locked_surah = int(surah)
        self.last_surah = int(surah)
        self.last_ayah = int(ayah)
        self.last_display_text = display_text
        self.last_word_end_index = None
        self.clear_pending_opening()
        self.clear_new_surah_discovery()

    def _update_phase_after_accept(self):
        if (
            self.last_surah == FATIHA_SURAH
            and self.last_ayah is not None
            and self.last_ayah >= FATIHA_LAST_AYAH
        ):
            self.phase = WAITING_FOR_NEXT_SURAH
            self.locked_surah = None
            self.clear_new_surah_discovery()
            return

        if (
            self.phase == SURAH_LOCKED
            and self.is_current_surah_finished()
        ):
            # Keep the last confirmed position, but allow a separately
            # confirmed new surah to start after the current one finishes.
            self.phase = WAITING_FOR_NEXT_SURAH
            self.locked_surah = None
            self.clear_new_surah_discovery()

    def consider_new_surah_candidate(
        self,
        best_match,
        chunk_text,
        unique_exact_short=False
    ):
        locator_result = {
            "top_candidates": [best_match],
            "best_match": best_match,
            "status": "MATCH_FOUND",
        }
        return self.consider_new_surah_evidence(
            locator_result,
            chunk_text,
            unique_exact_short=unique_exact_short,
        ) is not None

    def get_last_ayah_in_surah(self, surah):
        rows = quran_df[quran_df["sora"] == surah]

        if rows.empty:
            return None

        return int(rows["aya_no"].max())

    def is_current_surah_finished(self):
        if self.last_surah is None or self.last_ayah is None:
            return False

        final_ayah = self.get_last_ayah_in_surah(self.last_surah)

        if final_ayah is None:
            return False

        return self.last_ayah >= final_ayah

    def check_transition(self, best_match, safety_decision, display_text):
        if safety_decision != "SAFE_TO_DISPLAY":
            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": "Safety gate rejected the match",
                "display_text": self.last_display_text
            }

        current_surah = int(best_match["surah"])
        current_ayah = int(best_match["ayah"])
        current_score = float(best_match["score"])

        # Hard lock: while Fatiha is not complete, no other surah can enter.
        if (
            self.phase == FATIHA_LOCKED
            and current_surah != FATIHA_SURAH
        ):
            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": "Fatiha lock rejected another surah",
                "display_text": self.last_display_text
            }

        # Hard lock: once the second surah is known, only that surah is valid.
        if (
            self.phase == SURAH_LOCKED
            and self.locked_surah is not None
            and current_surah != self.locked_surah
        ):
            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": (
                    f"Surah lock rejected {current_surah}; "
                    f"locked to {self.locked_surah}"
                ),
                "display_text": self.last_display_text
            }

        # Resolve shared opening letters only inside their candidate set.
        if (
            self.pending_candidate_surahs
            and current_surah in self.pending_candidate_surahs
            and current_score >= 85
            and best_match.get("_new_surah_confirmed")
        ):
            pending_opening = self.pending_opening
            self.lock_new_surah(
                current_surah,
                current_ayah,
                display_text
            )

            return {
                "tracker_decision": "ACCEPT_PENDING_OPENING_SURAH",
                "reason": (
                    f"Opening {pending_opening} resolved "
                    f"to surah {current_surah}"
                ),
                "display_text": display_text
            }

        if self.last_surah is None:
            self.last_surah = current_surah
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self._update_phase_after_accept()

            return {
                "tracker_decision": "ACCEPT_FIRST_MATCH",
                "reason": "First confirmed ayah inside active lock",
                "display_text": display_text
            }

        if current_surah != self.last_surah:
            if (
                self.phase == WAITING_FOR_NEXT_SURAH
                and best_match.get("_new_surah_confirmed")
            ):
                previous_surah = self.last_surah
                self.lock_new_surah(
                    current_surah,
                    current_ayah,
                    display_text
                )

                return {
                    "tracker_decision": "ACCEPT_NEW_SURAH_CONFIRMED",
                    "reason": (
                        f"New surah {current_surah} confirmed after "
                        f"surah {previous_surah}"
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Unconfirmed surah change rejected: "
                    f"{self.last_surah} -> {current_surah}"
                ),
                "display_text": self.last_display_text
            }

        ayah_diff = current_ayah - self.last_ayah

        if ayah_diff == 0:
            self.last_display_text = display_text

            return {
                "tracker_decision": "ACCEPT_REPEAT",
                "reason": "Same ayah repeated or overlapping chunk",
                "display_text": display_text
            }

        if 1 <= ayah_diff <= self.max_forward_jump:
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self._update_phase_after_accept()

            return {
                "tracker_decision": "ACCEPT_FORWARD",
                "reason": f"Moved forward by {ayah_diff} ayah(s)",
                "display_text": display_text
            }

        if ayah_diff < 0:
            backward_distance = abs(ayah_diff)

            if (
                (backward_distance <= 5 and current_score >= 90)
                or current_score >= 98
            ):
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None

                return {
                    "tracker_decision": "ACCEPT_BACKWARD_REPEAT",
                    "reason": (
                        "Imam repeated a previous ayah. "
                        f"Moved backward by {backward_distance} ayah(s)"
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Backward jump rejected because confidence was too low. "
                    f"Distance={backward_distance}, score={current_score}"
                ),
                "display_text": self.last_display_text
            }

        # Preserve unlimited ayah catch-up inside the already locked surah.
        # The caller will return every missing ayah in order.
        if ayah_diff > self.max_forward_jump and current_score >= 90:
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self._update_phase_after_accept()

            return {
                "tracker_decision": "ACCEPT_FORWARD_CATCH_UP",
                "reason": (
                    f"Confirmed forward jump by {ayah_diff} ayahs "
                    "inside the active surah lock"
                ),
                "display_text": display_text
            }

        return {
            "tracker_decision": "KEEP_LAST_CONFIRMED",
            "reason": (
                "Forward jump rejected. Expected ayah "
                f"{self.last_ayah + 1}, but got ayah {current_ayah}"
            ),
            "display_text": self.last_display_text
        }


tracker = SequentialTracker(max_forward_jump=1, resync_score=98)


def process_quran_opening(chunk_text):
    """
    Treat opening letters as a hypothesis, not as immediately displayable
    Quran text. FastConformer can hallucinate very short forms such as "حم"
    from the end of "آمين" or from low-energy audio.

    A normal opening is stored silently and is displayed only when the next
    reliable ayah confirms one of its candidate surahs. The combined unique
    form "حم عسق" remains immediately confirmable because both opening parts
    are present in the same transcription.
    """
    if tracker.phase != WAITING_FOR_NEXT_SURAH:
        return None

    canonical_opening = detect_quran_opening(chunk_text)

    if canonical_opening is None:
        return None

    # The complete two-part opening uniquely identifies Ash-Shura.
    if canonical_opening == "حم عسق":
        tracker.lock_new_surah(42, 2, "عٓسٓقٓ")

        return [
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 1,
                "text": "حمٓ",
                "decision": "OPENING_LETTERS_CONFIRMED",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            },
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 2,
                "text": "عٓسٓقٓ",
                "decision": "OPENING_LETTERS_CONFIRMED",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            }
        ]

    # A second part can resolve a previously heard "حم".
    if canonical_opening == "عسق":
        if (
            tracker.pending_opening != "حم"
            or 42 not in tracker.pending_candidate_surahs
        ):
            return None

        opening_display = tracker.pending_opening_display or "حمٓ"
        tracker.lock_new_surah(42, 2, "عٓسٓقٓ")

        return [
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 1,
                "text": opening_display,
                "decision": "OPENING_LETTERS_CONFIRMED",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            },
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 2,
                "text": "عٓسٓقٓ",
                "decision": "OPENING_LETTERS_CONFIRMED",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            }
        ]

    opening_info = QURAN_OPENINGS.get(canonical_opening)

    if opening_info is None:
        return None

    tracker.set_pending_opening(
        canonical_opening,
        opening_info["surahs"],
        opening_info["display"]
    )

    # Do not show or lock from one short ASR result. The next reliable Quran
    # text either confirms this opening or replaces the false hypothesis.
    return [{
        "mode": "QURAN",
        "surah": None,
        "ayah": None,
        "text": None,
        "decision": "OPENING_CANDIDATE_WAITING_CONTEXT",
        "safety": "DO_NOT_DISPLAY",
        "score": 100.0,
        "transcription": chunk_text
    }]


def select_current_ayah(
    locator_result,
    min_score=90,
    locked_surah_min_score=80
):
    if locator_result["status"] == "NO_CANDIDATES":
        return None

    candidates = locator_result["top_candidates"]

    if not candidates:
        return None

    allowed_surahs = tracker.current_allowed_surahs()

    if allowed_surahs is not None:
        allowed_set = set(allowed_surahs)
        locked_candidates = [
            candidate
            for candidate in candidates
            if candidate["surah"] in allowed_set
        ]

        if not locked_candidates:
            return None

        locked_candidates.sort(
            key=lambda item: (item["score"], item["overlap_count"]),
            reverse=True
        )

        best_locked = locked_candidates[0]
        return (
            best_locked
            if best_locked["score"] >= locked_surah_min_score
            else None
        )

    # We are deliberately waiting for a new surah. Return only a globally
    # strong candidate; confirmation happens before tracker transition.
    best_candidate = candidates[0]
    return best_candidate if best_candidate["score"] >= min_score else None

def contextual_safety_gate(
    selected_match,
    strict_score=90,
    context_score=85,
    resync_score=98
):
    if selected_match is None:
        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": "No selected match",
            "best_score": 0
        }

    score = selected_match["score"]
    surah = selected_match["surah"]
    ayah = selected_match["ayah"]
    overlap_count = int(
        selected_match.get("overlap_count", 0)
    )

    if score >= strict_score:
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": "High confidence match",
            "best_score": score
        }

    # V8 may confirm a new surah from several different audio windows.
    # The final current window can be imperfect, so accumulated confirmation
    # is allowed at the discovery floor instead of requiring one 90+ result.
    if (
        selected_match.get("_new_surah_confirmed")
        and score >= DISCOVERY_MIN_SCORE
        and overlap_count >= 2
    ):
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": "New surah confirmed by accumulated window context",
            "best_score": score
        }

    # Shared opening letters provide safe context for one of their candidate
    # surahs even when the score is slightly below the strict first-match
    # threshold.
    if (
        tracker.pending_candidate_surahs
        and surah in tracker.pending_candidate_surahs
        and score >= context_score
    ):
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": (
                "Match confirmed by pending Quran "
                "opening letters"
            ),
            "best_score": score
        }

    if tracker.last_surah is None:
        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": "First match needs high confidence",
            "best_score": score
        }

    if surah == tracker.last_surah:
        ayah_diff = ayah - tracker.last_ayah

        if (
            0 <= ayah_diff <= tracker.max_forward_jump
            and score >= context_score
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Contextual safe match: same surah and "
                    f"logical movement, score={score}"
                ),
                "best_score": score
            }

        # Expected-next-ayah recovery:
        # Azure قد يشوّه أول أو آخر كلمة من الآية، لكن إذا كانت
        # النتيجة هي الآية التالية مباشرة وبها كلمتان مشتركتان
        # على الأقل، نسمح بدرجة أقل قليلًا. هذا لا يسمح بالقفز
        # ولا يفتح الانتقال إلى سورة أخرى.
        if (
            ayah_diff == 1
            and score >= 78
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Expected next ayah accepted with Quran "
                    "sequence context, "
                    f"score={score}, overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            ayah_diff > tracker.max_forward_jump
            and score >= resync_score
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Resync accepted with very high confidence, "
                    f"score={score}"
                ),
                "best_score": score
            }

    return {
        "decision": "DO_NOT_DISPLAY",
        "reason": (
            "Low confidence or unsafe transition, "
            f"score={score}"
        ),
        "best_score": score
    }


def build_quran_json(
    selected_match,
    final_display,
    safety_decision,
    tracker_decision
):
    if selected_match is None:
        return {
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": final_display,
            "decision": tracker_decision,
            "safety": safety_decision
        }

    return {
        "mode": "QURAN",
        "surah": selected_match["surah"],
        "surah_name": selected_match["surah_name"],
        "ayah": selected_match["ayah"],
        "text": final_display,
        "decision": tracker_decision,
        "safety": safety_decision
    }


# =========================================================
# Low-latency partial preview (does not mutate tracker)
# =========================================================

def _score_preview_candidate(normalized_input, input_words, row):
    ayah_text = row["normalized_text"]
    ayah_words = ayah_text.split()

    input_word_set = set(input_words)
    ayah_word_set = set(ayah_words)
    overlap_count = len(
        input_word_set.intersection(ayah_word_set)
    )

    partial_score = fuzz.partial_ratio(
        normalized_input,
        ayah_text
    )
    token_score = fuzz.token_set_ratio(
        normalized_input,
        ayah_text
    )
    ratio_score = fuzz.ratio(
        normalized_input,
        ayah_text
    )

    final_score = (
        partial_score * 0.65
        + token_score * 0.25
        + ratio_score * 0.10
    )

    return {
        "surah": int(row["sora"]),
        "surah_name": row["sora_name_ar"],
        "ayah": int(row["aya_no"]),
        "score": round(final_score, 2),
        "overlap_count": overlap_count,
        "plain_text": row["aya_text_emlaey"],
        "display_text": row["aya_text_tashkil"]
    }


def _preview_opening_message(chunk_text):
    canonical_opening = detect_quran_opening(
        chunk_text
    )

    if canonical_opening is None:
        return None

    if canonical_opening == "حم عسق":
        return [
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 1,
                "text": "حمٓ",
                "decision": "PARTIAL_OPENING_PREVIEW",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            },
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 2,
                "text": "عٓسٓقٓ",
                "decision": "PARTIAL_OPENING_PREVIEW",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            }
        ]

    if canonical_opening == "عسق":
        if (
            tracker.pending_opening == "حم"
            and 42 in tracker.pending_candidate_surahs
        ):
            return [{
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 2,
                "text": "عٓسٓقٓ",
                "decision": "PARTIAL_OPENING_PREVIEW",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            }]

        return None

    opening_info = QURAN_OPENINGS.get(
        canonical_opening
    )

    if opening_info is None:
        return None

    candidate_surahs = opening_info["surahs"]
    confirmed_surah = (
        candidate_surahs[0]
        if len(candidate_surahs) == 1
        else None
    )

    surah_name = None

    if confirmed_surah is not None:
        rows = quran_df[
            quran_df["sora"] == confirmed_surah
        ]

        if not rows.empty:
            surah_name = rows.iloc[0][
                "sora_name_ar"
            ]

    return [{
        "mode": "QURAN",
        "surah": confirmed_surah,
        "surah_name": surah_name,
        "ayah": 1,
        "text": opening_info["display"],
        "decision": "PARTIAL_OPENING_PREVIEW",
        "safety": "SAFE_TO_DISPLAY",
        "score": 100.0,
        "transcription": chunk_text
    }]


def process_preview_text(chunk_text):
    """
    Matches Azure Recognizing (partial) text with low latency.

    This function NEVER changes the sequential tracker. It first searches the
    current ayah and the next three ayahs. A whole-Quran search is used only
    when there is no locked context or when a strong new-surah signal appears
    near the end of Al-Fatiha.
    """
    if contains_basmala(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": get_basmala_display(),
            "decision": "PARTIAL_BASMALA_PREVIEW",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    opening_messages = _preview_opening_message(
        chunk_text
    )

    if opening_messages is not None:
        return opening_messages

    normalized_input = normalize_arabic(
        chunk_text
    )
    input_words = normalized_input.split()

    if len(input_words) < 2 or len(normalized_input) < 6:
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "PARTIAL_TOO_SHORT",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    contextual_candidates = []

    if (
        tracker.pending_candidate_surahs
    ):
        candidate_rows = quran_df[
            quran_df["sora"].isin(
                tracker.pending_candidate_surahs
            )
            & (quran_df["aya_no"] <= 4)
        ]

        for _, row in candidate_rows.iterrows():
            contextual_candidates.append(
                _score_preview_candidate(
                    normalized_input,
                    input_words,
                    row
                )
            )

    elif (
        tracker.last_surah is not None
        and tracker.last_ayah is not None
    ):
        from_ayah = max(1, tracker.last_ayah)
        to_ayah = tracker.last_ayah + 3

        candidate_rows = quran_df[
            (quran_df["sora"] == tracker.last_surah)
            & (quran_df["aya_no"] >= from_ayah)
            & (quran_df["aya_no"] <= to_ayah)
        ]

        for _, row in candidate_rows.iterrows():
            contextual_candidates.append(
                _score_preview_candidate(
                    normalized_input,
                    input_words,
                    row
                )
            )

    contextual_candidates.sort(
        key=lambda item: (
            item["score"],
            item["overlap_count"]
        ),
        reverse=True
    )

    selected = None

    for candidate in contextual_candidates:
        overlap = candidate["overlap_count"]
        score = candidate["score"]

        if tracker.last_ayah is None:
            ayah_diff = 0
        else:
            ayah_diff = (
                candidate["ayah"]
                - tracker.last_ayah
            )

        required_overlap = (
            1 if len(input_words) == 2 else 2
        )

        if overlap < required_overlap:
            continue

        if ayah_diff == 0 and score >= 68:
            selected = candidate
            break

        if ayah_diff == 1 and score >= 65:
            selected = candidate
            break

        if 2 <= ayah_diff <= 3 and score >= 78:
            selected = candidate
            break

        if (
            tracker.pending_candidate_surahs
            and score >= 72
        ):
            selected = candidate
            break

    # Strong fallback for the first detected ayah or for a new surah after
    # near-complete Al-Fatiha. This is deliberately strict because the search
    # spans the whole Quran.
    if selected is None:
        global_result = locate_verse_from_db(
            chunk_text,
            min_score=90
        )

        global_candidate = global_result.get(
            "best_match"
        )

        if global_candidate is not None:
            required_overlap = (
                1 if len(input_words) == 2 else 2
            )

            no_context = tracker.last_surah is None
            after_fatiha = (
                tracker.last_surah == 1
                and tracker.last_ayah is not None
                and tracker.last_ayah >= 6
            )

            if (
                global_candidate["overlap_count"]
                >= required_overlap
                and (
                    (
                        no_context
                        and global_candidate["score"] >= 90
                    )
                    or (
                        after_fatiha
                        and global_candidate["score"] >= 92
                    )
                )
            ):
                selected = global_candidate

    if selected is None:
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "PARTIAL_NO_SAFE_MATCH",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    display_text = clean_display_text_for_recitation(
        selected["display_text"],
        chunk_text
    )

    return [{
        "mode": "QURAN",
        "surah": selected["surah"],
        "surah_name": selected["surah_name"],
        "ayah": selected["ayah"],
        "text": display_text,
        "decision": "PARTIAL_CONTEXT_PREVIEW",
        "safety": "SAFE_TO_DISPLAY",
        "score": selected["score"],
        "transcription": chunk_text
    }]


def get_expected_phrases(limit=4):
    """Returns a small rolling phrase list for Azure, never the whole Quran."""
    phrases = []

    if tracker.pending_candidate_surahs:
        for surah in tracker.pending_candidate_surahs:
            rows = quran_df[
                (quran_df["sora"] == surah)
                & (quran_df["aya_no"] >= 2)
                & (quran_df["aya_no"] <= 3)
            ]

            for phrase in rows["aya_text_emlaey"].tolist():
                if phrase not in phrases:
                    phrases.append(phrase)

                if len(phrases) >= 12:
                    return phrases

        return phrases

    if (
        tracker.last_surah is not None
        and tracker.last_ayah is not None
    ):
        start_ayah = max(1, tracker.last_ayah)
        end_ayah = tracker.last_ayah + limit

        rows = quran_df[
            (quran_df["sora"] == tracker.last_surah)
            & (quran_df["aya_no"] >= start_ayah)
            & (quran_df["aya_no"] <= end_ayah)
        ].sort_values("aya_no")

        return rows["aya_text_emlaey"].tolist()

    # At prayer start, prime Azure with Al-Fatiha only.
    rows = quran_df[
        quran_df["sora"] == 1
    ].sort_values("aya_no")

    return rows["aya_text_emlaey"].tolist()


# =========================================================
# FastConformer transcription
# =========================================================

def transcribe_quran_audio(audio_path):
    """Convert one completed recitation segment to text only."""
    result = quran_asr.transcribe_file(audio_path)
    return result["text"], result["rms"]


# =========================================================
# FastConformer safety helpers
# =========================================================

def prepend_confirmed_opening_if_needed(messages, opening, opening_display, surah, transcription):
    if not opening or not opening_display or not messages:
        return messages

    surah_rows = quran_df[quran_df["sora"] == int(surah)]
    surah_name = (
        surah_rows.iloc[0]["sora_name_ar"]
        if not surah_rows.empty
        else None
    )

    opening_message = {
        "mode": "QURAN",
        "surah": int(surah),
        "surah_name": surah_name,
        "ayah": 1,
        "text": opening_display,
        "decision": "OPENING_LETTERS_CONFIRMED",
        "safety": "SAFE_TO_DISPLAY",
        "score": 100.0,
        "transcription": transcription,
    }

    return [opening_message] + list(messages)


def clear_conflicting_opening_hypothesis(selected, chunk_text):
    """Drop a one-window opening guess when strong Quran context contradicts it."""
    if not tracker.pending_candidate_surahs or selected is None:
        return

    current_surah = int(selected["surah"])

    if current_surah in tracker.pending_candidate_surahs:
        return

    words = normalize_arabic(chunk_text).split()
    score = float(selected.get("score", 0))
    overlap = int(selected.get("overlap_count", 0))

    if score >= 90 and len(words) >= 3 and overlap >= 2:
        tracker.clear_pending_opening()
        tracker.new_surah_candidate = None
        tracker.new_surah_candidate_count = 0


def get_fatiha_bootstrap_messages(to_ayah, transcription):
    """Catch up from the beginning when the server became ready late."""
    messages = []

    if not tracker.fatiha_basmala_seen:
        messages.append({
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": get_basmala_display(),
            "decision": "FATIHA_START_CATCH_UP",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": transcription,
        })
        tracker.fatiha_basmala_seen = True

    rows = quran_df[
        (quran_df["sora"] == FATIHA_SURAH)
        & (quran_df["aya_no"] >= 2)
        & (quran_df["aya_no"] <= int(to_ayah))
    ].sort_values("aya_no")

    for _, row in rows.iterrows():
        messages.append({
            "mode": "QURAN",
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": int(row["aya_no"]),
            "text": row["aya_text_tashkil"],
            "decision": "FATIHA_START_CATCH_UP",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": transcription,
        })

    return messages


def get_new_surah_discovery_messages(
    surah,
    from_ayah,
    to_ayah,
    transcription
):
    """Return the ordered ayahs supported by accumulated discovery."""
    rows = quran_df[
        (quran_df["sora"] == int(surah))
        & (quran_df["aya_no"] >= int(from_ayah))
        & (quran_df["aya_no"] <= int(to_ayah))
    ].sort_values("aya_no")

    return [{
        "mode": "QURAN",
        "surah": int(row["sora"]),
        "surah_name": row["sora_name_ar"],
        "ayah": int(row["aya_no"]),
        "text": row["aya_text_tashkil"],
        "decision": "NEW_SURAH_CONTEXT_CATCH_UP",
        "safety": "SAFE_TO_DISPLAY",
        "score": 100.0,
        "transcription": transcription,
    } for _, row in rows.iterrows()]


# =========================================================
# Process one live chunk using the existing matching pipeline
# =========================================================

def process_chunk_text(chunk_text):
    """
    Processes one transcription and always returns a list of display messages.

    Usually the list contains one message. During Catch-up, it contains every
    missing ayah in order, ending with the newly detected ayah.
    """

    # 1. Basmala
    if contains_basmala(chunk_text) or looks_like_basmala(chunk_text):
        if tracker.phase == FATIHA_LOCKED:
            tracker.fatiha_basmala_seen = True
        elif tracker.phase == WAITING_FOR_NEXT_SURAH:
            # A basmala starts a fresh post-Fatiha surah attempt. Any opening
            # hypothesis heard before it (for example a hallucinated "حم"
            # from "آمين") is stale and must not constrain the next surah.
            tracker.clear_pending_opening()
            tracker.clear_new_surah_discovery()

        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": get_basmala_display(),
            "decision": "BASMALA_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        }]

    # 2. Quran opening letters
    opening_messages = process_quran_opening(
        chunk_text
    )

    if opening_messages is not None:
        return opening_messages

    # 3. Very short ayahs, restricted to the active lock.
    allowed_surahs = tracker.current_allowed_surahs()

    short_matches = find_exact_short_ayah_candidates(
        chunk_text,
        max_words=3,
        allowed_surahs=allowed_surahs
    )

    if len(short_matches) == 1:
        selected = short_matches[0]

        display_phrase = clean_display_text_for_recitation(
            selected["display_text"],
            chunk_text
        )

        previous_surah = tracker.last_surah
        previous_ayah = tracker.last_ayah
        pending_opening_before = tracker.pending_opening
        pending_opening_display_before = tracker.pending_opening_display

        clear_conflicting_opening_hypothesis(
            selected,
            chunk_text
        )

        if (
            tracker.phase == WAITING_FOR_NEXT_SURAH
            and selected["surah"] != tracker.last_surah
            and not tracker.pending_candidate_surahs
        ):
            if not tracker.consider_new_surah_candidate(
                selected,
                chunk_text,
                unique_exact_short=True
            ):
                return [{
                    "mode": "QURAN",
                    "surah": tracker.last_surah,
                    "ayah": tracker.last_ayah,
                    "text": None,
                    "decision": "WAITING_NEW_SURAH_CONFIRMATION",
                    "safety": "DO_NOT_DISPLAY",
                    "transcription": chunk_text
                }]

            selected = dict(selected)
            selected["_new_surah_confirmed"] = True

        tracker_result = tracker.check_transition(
            selected,
            "SAFE_TO_DISPLAY",
            display_phrase
        )

        tracker_decision = tracker_result["tracker_decision"]

        if (
            tracker_decision == "ACCEPT_FIRST_MATCH"
            and previous_surah is None
            and selected["surah"] == FATIHA_SURAH
            and selected["ayah"] >= 2
        ):
            bootstrap_messages = get_fatiha_bootstrap_messages(
                selected["ayah"],
                chunk_text
            )
            if bootstrap_messages:
                tracker.last_display_text = bootstrap_messages[-1]["text"]
                return bootstrap_messages

        # إذا قفزنا أكثر من آية داخل السورة نفسها،
        # نرسل الآيات الفائتة بالترتيب.
        if (
            tracker_decision == "ACCEPT_FORWARD_CATCH_UP"
            and previous_surah is not None
            and previous_ayah is not None
            and selected["surah"] == previous_surah
            and selected["ayah"] > previous_ayah + 1
        ):
            catch_up_messages = get_missing_ayahs_for_display(
                surah=selected["surah"],
                from_ayah=previous_ayah,
                to_ayah=selected["ayah"]
            )

            if catch_up_messages:
                tracker.last_display_text = catch_up_messages[-1]["text"]
                tracker.last_word_end_index = len(
                    selected["display_text"].split()
                )

                for message in catch_up_messages:
                    message["score"] = selected["score"]
                    message["transcription"] = chunk_text

                return catch_up_messages

        # إذا المتتبع رفض الانتقال، لا نعرض النص القديم مرة ثانية.
        final_safety = (
            "DO_NOT_DISPLAY"
            if tracker_decision == "KEEP_LAST_CONFIRMED"
            else "SAFE_TO_DISPLAY"
        )

        message = build_quran_json(
            selected,
            tracker_result["display_text"],
            final_safety,
            tracker_decision
        )

        message["score"] = selected["score"]
        message["transcription"] = chunk_text

        messages = [message]
        if tracker_decision == "ACCEPT_PENDING_OPENING_SURAH":
            messages = prepend_confirmed_opening_if_needed(
                messages,
                pending_opening_before,
                pending_opening_display_before,
                selected["surah"],
                chunk_text
            )

        return messages

    if len(short_matches) > 1:
        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": short_matches[0]["display_text"],
            "decision": "AMBIGUOUS_SHORT_AYAH_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        }]

    # 4. Unreliable text
    if not is_reliable_chunk_text(chunk_text, min_words=2):
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": tracker.last_display_text,
            "decision": "SKIPPED_UNRELIABLE_TEXT",
            "safety": "DO_NOT_DISPLAY"
        }]

    # 5. Database matching
    locator_result = locate_verse_from_db(
        chunk_text,
        min_score=82 if tracker.phase == WAITING_FOR_NEXT_SURAH else 85,
        allowed_surahs=tracker.current_allowed_surahs()
    )

    selected = None
    if tracker.phase == WAITING_FOR_NEXT_SURAH:
        selected = tracker.consider_new_surah_evidence(
            locator_result,
            chunk_text,
            unique_exact_short=False,
        )
        if selected is not None:
            selected = dict(selected)
            selected["_new_surah_confirmed"] = True
    else:
        selected = select_current_ayah(
            locator_result,
            min_score=90,
            locked_surah_min_score=80
        )

    if selected is None:
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": tracker.last_display_text,
            "decision": (
                "WAITING_NEW_SURAH_CONTEXT"
                if tracker.phase == WAITING_FOR_NEXT_SURAH
                else "NO_CANDIDATES_KEEP_LAST"
            ),
            "safety": "DO_NOT_DISPLAY",
            "discovery": tracker.get_discovery_summary(),
            "transcription": chunk_text,
        }]

    pending_opening_before = tracker.pending_opening
    pending_opening_display_before = tracker.pending_opening_display

    clear_conflicting_opening_hypothesis(
        selected,
        chunk_text
    )

    # 6. Safety gate and display phrase
    safety_result = contextual_safety_gate(
        selected,
        strict_score=90,
        context_score=85,
        resync_score=98
    )

    clean_display = clean_display_text_for_recitation(
        selected["display_text"],
        chunk_text
    )

    official_words = clean_display.split()
    official_word_count = len(official_words)
    is_long_ayah = official_word_count > 10

    # نحفظ حالة المتتبع قبل تحديثها
    previous_surah = tracker.last_surah
    previous_ayah = tracker.last_ayah
    previous_word_end = tracker.last_word_end_index

    display_start = None
    display_end = None

    # هل هذه أول مرة ندخل هذه الآية بشكل طبيعي للأمام؟
    #
    # نعم في الحالات التالية:
    # 1) أول آية مؤكدة بعد بدء الجلسة.
    # 2) الانتقال إلى سورة جديدة.
    # 3) الانتقال إلى آية لاحقة داخل نفس السورة.
    #
    # أما الرجوع لآية سابقة أو إعادة نفس الآية،
    # فلا نجبر العرض أن يبدأ من أول الآية.
    is_new_forward_ayah = (
        previous_surah is None
        or selected["surah"] != previous_surah
        or (
            selected["surah"] == previous_surah
            and previous_ayah is not None
            and selected["ayah"] > previous_ayah
        )
    )

    # Word-level tracking is intentionally limited to long ayahs only.
    # Short ayahs keep using the exact original behavior.
    if is_long_ayah:
        (
            matched_phrase,
            matched_start,
            matched_end
        ) = get_display_phrase_with_span(
            chunk_text,
            clean_display,
            max_words=10
        )

        if is_new_forward_ayah:
            # أول مرة ندخل آية جديدة:
            # نبدأ دائمًا من أول كلمة في الآية،
            # ثم نكمل إلى نهاية الجزء الذي التقطه Azure.
            display_start = 0

            if matched_end is not None:
                display_end = min(
                    matched_end,
                    len(official_words)
                )
            else:
                # احتياط إذا لم نقدر نحدد موضع الكلام بدقة
                display_end = min(
                    10,
                    len(official_words)
                )

            display_phrase = " ".join(
                official_words[
                    display_start:display_end
                ]
            )
        else:
            # نفس الآية أو رجوع لآية سابقة:
            # نحافظ على مكان الإعادة الحقيقي.
            display_phrase = matched_phrase
            display_start = matched_start
            display_end = matched_end

    else:
        display_phrase = get_display_phrase(
            chunk_text,
            clean_display,
            max_words=10
        )

    word_catch_up = False

    # Apply word Catch-up only when all safety conditions are met:
    # 1) Python accepted the match as safe.
    # 2) We are still in the exact same surah and ayah.
    # 3) The ayah is long and both word ranges are known.
    # 4) The new recognized section starts after the last displayed word,
    #    meaning there is a real missing gap to fill.
    if (
        safety_result["decision"] == "SAFE_TO_DISPLAY"
        and is_long_ayah
        and previous_surah == selected["surah"]
        and previous_ayah == selected["ayah"]
        and previous_word_end is not None
        and display_start is not None
        and display_end is not None
        and display_start > previous_word_end
        and (
            display_start - previous_word_end
        ) <= MAX_WORD_CATCH_UP_GAP
        and display_end > previous_word_end
    ):
        catch_up_start = min(
            previous_word_end,
            len(official_words)
        )

        catch_up_end = min(
            display_end,
            len(official_words)
        )

        if catch_up_end > catch_up_start:
            display_phrase = " ".join(
                official_words[catch_up_start:catch_up_end]
            )
            word_catch_up = True

    tracker_result = tracker.check_transition(
        selected,
        safety_result["decision"],
        display_phrase
    )

    if (
        tracker_result["tracker_decision"] == "ACCEPT_FIRST_MATCH"
        and previous_surah is None
        and selected["surah"] == FATIHA_SURAH
        and selected["ayah"] >= 2
    ):
        bootstrap_messages = get_fatiha_bootstrap_messages(
            selected["ayah"],
            chunk_text
        )
        if bootstrap_messages:
            tracker.last_display_text = bootstrap_messages[-1]["text"]
            tracker.last_word_end_index = len(
                selected["display_text"].split()
            )
            return bootstrap_messages

    if tracker_result["tracker_decision"] in (
        "ACCEPT_NEW_SURAH_CONFIRMED",
        "ACCEPT_PENDING_OPENING_SURAH",
    ):
        discovery_start = int(
            selected.get("_discovery_start_ayah", selected["ayah"])
        )
        if pending_opening_before:
            discovery_start = max(2, discovery_start)

        if selected["ayah"] > discovery_start:
            discovery_messages = get_new_surah_discovery_messages(
                selected["surah"],
                discovery_start,
                selected["ayah"],
                chunk_text,
            )
            if discovery_messages:
                messages = discovery_messages
                if tracker_result["tracker_decision"] == "ACCEPT_PENDING_OPENING_SURAH":
                    messages = prepend_confirmed_opening_if_needed(
                        messages,
                        pending_opening_before,
                        pending_opening_display_before,
                        selected["surah"],
                        chunk_text,
                    )
                tracker.last_display_text = messages[-1]["text"]
                return messages

    # 7. Catch-up:
    # When a safe result jumps forward within the same surah, return every
    # missing ayah in order, including the newly detected ayah.
    if (
        tracker_result["tracker_decision"] == "ACCEPT_FORWARD_CATCH_UP"
        and safety_result["decision"] == "SAFE_TO_DISPLAY"
        and previous_surah is not None
        and previous_ayah is not None
        and selected["surah"] == previous_surah
        and selected["ayah"] > previous_ayah + 1
    ):
        catch_up_messages = get_missing_ayahs_for_display(
            surah=selected["surah"],
            from_ayah=previous_ayah,
            to_ayah=selected["ayah"]
        )

        if catch_up_messages:
            tracker.last_display_text = catch_up_messages[-1]["text"]
            tracker.last_word_end_index = len(
                selected["display_text"].split()
            )

            for message in catch_up_messages:
                message["score"] = selected["score"]
                message["transcription"] = chunk_text

            return catch_up_messages

    # Normal single-message output
    final_safety = (
        "DO_NOT_DISPLAY"
        if tracker_result["tracker_decision"] == "KEEP_LAST_CONFIRMED"
        else safety_result["decision"]
    )

    # Save word progress only for a safe, confidently located section of a
    # long ayah. Short ayahs and rejected results are untouched.
    if (
        final_safety == "SAFE_TO_DISPLAY"
        and is_long_ayah
        and display_end is not None
    ):
        if (
            previous_surah == selected["surah"]
            and previous_ayah == selected["ayah"]
        ):
            tracker.last_word_end_index = max(
                previous_word_end or 0,
                display_end
            )
        else:
            tracker.last_word_end_index = display_end

    message = build_quran_json(
        selected,
        tracker_result["display_text"],
        final_safety,
        tracker_result["tracker_decision"]
    )

    if word_catch_up and final_safety == "SAFE_TO_DISPLAY":
        message["decision"] = "WORD_CATCH_UP_DISPLAY"

    message["score"] = selected["score"]
    message["transcription"] = chunk_text

    messages = [message]
    if tracker_result["tracker_decision"] == "ACCEPT_PENDING_OPENING_SURAH":
        messages = prepend_confirmed_opening_if_needed(
            messages,
            pending_opening_before,
            pending_opening_display_before,
            selected["surah"],
            chunk_text
        )

    return messages




# =========================================================
# Direct FastConformer -> original matcher bridge
# =========================================================

class DirectFastConformerTextBridge:
    """
    FastConformer only converts audio to text.

    Every non-empty, non-identical transcript is passed directly to the
    original process_chunk_text() and SequentialTracker. No second Quran
    tracker and no stability gate are used here.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_normalized = ""

    def update(self, transcription):
        normalized = normalize_arabic(transcription)

        if not normalized:
            return {
                "new_text": None,
                "reason": "EMPTY_TRANSCRIPTION",
                "pending_text": "",
            }

        if normalized == self.last_normalized:
            return {
                "new_text": None,
                "reason": "EXACT_REPEAT",
                "pending_text": "",
            }

        self.last_normalized = normalized

        if looks_like_basmala(normalized):
            normalized = normalize_arabic(
                "بسم الله الرحمن الرحيم"
            )

        return {
            "new_text": normalized,
            "reason": "DIRECT_TO_ORIGINAL_MATCHER",
            "pending_text": "",
        }


fastconformer_text_bridge = DirectFastConformerTextBridge()


# =========================================================
# FastAPI server
# =========================================================

app = FastAPI(
    title="Quran Recognition Server",
    version="2.2.0"
)

model_lock = threading.Lock()



_fastconformer_warm_lock = threading.Lock()
_fastconformer_inference_warmed = False


def ensure_fastconformer_warmed():
    """
    Load the ONNX model and run one tiny real inference before Unity starts
    the broadcast. This prevents the first Quran result from waiting for the
    model's one-time initialization.
    """
    global _fastconformer_inference_warmed

    quran_asr.load()

    if _fastconformer_inference_warmed:
        return

    with _fastconformer_warm_lock:
        if _fastconformer_inference_warmed:
            return

        warm_path = AUDIO_DIR / "_fastconformer_warmup.wav"
        sample_rate = 16000
        frame_count = sample_rate

        with wave.open(str(warm_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)

            # Low-amplitude deterministic signal, used only to initialize
            # the ONNX execution path. Its transcription is discarded.
            frames = bytearray()
            for index in range(frame_count):
                value = 500 if (index // 80) % 2 == 0 else -500
                frames.extend(int(value).to_bytes(
                    2,
                    byteorder="little",
                    signed=True
                ))

            wav_file.writeframes(bytes(frames))

        try:
            quran_asr.transcribe_file(warm_path)
        finally:
            warm_path.unlink(missing_ok=True)

        _fastconformer_inference_warmed = True


@app.get("/quran-asr-status")
def quran_asr_status():
    """Load and fully warm FastConformer before the prayer broadcast."""
    try:
        started = time.perf_counter()
        ensure_fastconformer_warmed()

        return {
            "success": True,
            "message": "FastConformer loaded and inference warmed",
            "server_version": "FC_CONTEXT_ACCUMULATION_V8",
            "warmup_seconds": round(
                time.perf_counter() - started,
                3
            ),
            **quran_asr.status(),
        }
    except Exception as error:
        print("FastConformer load/warmup error:", error)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error),
            },
        )


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running",
        "server_version": "FC_CONTEXT_ACCUMULATION_V8",
        "live_endpoint": "/quran-fastconformer-window",
        "device": DEVICE,
        "audio_model": "Muno459/fastconformer-quran",
        "ayahs_loaded": len(quran_df)
    }


@app.post("/reset-session")
def reset_session():
    tracker.reset()
    fastconformer_text_bridge.reset()

    return {
        "success": True,
        "message": "Quran tracker reset; Fatiha lock active",
        "phase": tracker.phase,
        "locked_surah": tracker.locked_surah
    }
class TextMatchRequest(BaseModel):
    text: str
    is_final: bool = True


@app.post("/match-text")
def match_text(request: TextMatchRequest):
    try:
        received_text = request.text.strip()

        if not received_text:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Received text is empty"
                }
            )

        with model_lock:
            if request.is_final:
                messages = process_chunk_text(
                    received_text
                )
            else:
                messages = process_preview_text(
                    received_text
                )

            expected_phrases = get_expected_phrases(
                limit=4
            )

        # احتياط لو الدالة رجعت رسالة واحدة بدل قائمة
        if isinstance(messages, dict):
            messages = [messages]

        result = messages[-1] if messages else None

        response = {
            "success": True,
            "received_text": received_text,
            "result": result,
            "messages": messages,
            "is_final": request.is_final,
            "expected_phrases": expected_phrases
        }

        print("\n" + "-" * 60)
        print("Received Azure text:", received_text)
        print("Is final:", request.is_final)
        print("Result:", result)
        print("Messages count:", len(messages))
        print("-" * 60 + "\n")

        return response

    except Exception as error:
        print("Text matching error:", error)

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error)
            }
        )




@app.post("/quran-fastconformer-window")
async def quran_fastconformer_window(
    audio: UploadFile = File(...)
):
    request_start = time.perf_counter()
    temp_audio_path = (
        AUDIO_DIR
        / f"fastconformer_live_{time.time_ns()}.wav"
    )

    try:
        audio_bytes = await audio.read()

        if not audio_bytes:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Received audio file is empty",
                },
            )

        temp_audio_path.write_bytes(audio_bytes)

        ensure_fastconformer_warmed()

        with model_lock:
            asr_result = quran_asr.transcribe_file(
                temp_audio_path
            )

            transcription = asr_result["text"]
            bridge_result = (
                fastconformer_text_bridge.update(
                    transcription
                )
            )
            new_text = bridge_result["new_text"]

            if new_text:
                # This is the only Quran matching path. The old display and
                # catch-up behavior now runs behind an explicit surah lock.
                messages = process_chunk_text(new_text)
            else:
                messages = [{
                    "mode": "QURAN",
                    "surah": tracker.last_surah,
                    "ayah": tracker.last_ayah,
                    "text": None,
                    "decision": "NO_NEW_FASTCONFORMER_TEXT",
                    "safety": "DO_NOT_DISPLAY",
                    "transcription": transcription,
                }]

            if isinstance(messages, dict):
                messages = [messages]

            result = messages[-1] if messages else None

        total_seconds = time.perf_counter() - request_start

        response = {
            "success": True,
            "filename": audio.filename,
            "size_bytes": len(audio_bytes),
            "transcription": transcription,
            "new_text": new_text,
            "bridge_reason": bridge_result["reason"],
            "pending_text": bridge_result["pending_text"],
            "audio_rms": round(asr_result["rms"], 6),
            "audio_seconds": round(
                asr_result["audio_seconds"],
                2,
            ),
            "inference_seconds": round(
                asr_result["inference_seconds"],
                3,
            ),
            "total_seconds": round(total_seconds, 3),
            "result": result,
            "messages": messages,
            "tracker": {
                "phase": tracker.phase,
                "locked_surah": tracker.locked_surah,
                "surah": tracker.last_surah,
                "ayah": tracker.last_ayah,
                "pending_opening": tracker.pending_opening,
                "pending_opening_display": tracker.pending_opening_display,
                "pending_candidate_surahs": tracker.pending_candidate_surahs,
                "discovery": tracker.get_discovery_summary(),
            },
        }

        print("\n" + "=" * 60)
        print("FastConformer rolling transcription:", transcription)
        print("New text for old matcher:", new_text)
        print("Bridge reason:", bridge_result["reason"])
        print("Tracker:", tracker.phase, tracker.locked_surah, tracker.last_surah, tracker.last_ayah)
        print("Inference:", response["inference_seconds"])
        print("=" * 60 + "\n")

        return response

    except Exception as error:
        print("FastConformer rolling bridge error:", error)

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error),
            },
        )

    finally:
        try:
            temp_audio_path.unlink(missing_ok=True)
        except Exception:
            pass


@app.post("/upload-audio")
async def upload_audio(audio: UploadFile = File(...)):
    request_start = time.perf_counter()

    try:
        audio_bytes = await audio.read()

        if not audio_bytes:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Received audio file is empty"
                }
            )

        with open(LATEST_AUDIO_PATH, "wb") as audio_file:
            audio_file.write(audio_bytes)

        with model_lock:
            inference_start = time.perf_counter()

            transcription, rms = transcribe_quran_audio(
                LATEST_AUDIO_PATH
            )

            inference_seconds = (
                time.perf_counter() - inference_start
            )

            if not transcription:
                messages = [{
                    "mode": "QURAN",
                    "surah": tracker.last_surah,
                    "ayah": tracker.last_ayah,
                    "text": tracker.last_display_text,
                    "decision": "SILENCE_OR_LOW_AUDIO",
                    "safety": "DO_NOT_DISPLAY"
                }]
            else:
                messages = process_chunk_text(transcription)

            # Compatibility field: Unity can keep reading result for now.
            # During Catch-up, result is the final ayah and messages contains
            # the complete ordered sequence.
            result = messages[-1] if messages else None

        total_seconds = time.perf_counter() - request_start

        response = {
            "success": True,
            "filename": audio.filename,
            "size_bytes": len(audio_bytes),
            "audio_rms": round(rms, 6),
            "transcription": transcription,
            "inference_seconds": round(inference_seconds, 2),
            "total_seconds": round(total_seconds, 2),
            "result": result,
            "messages": messages
        }

        print("\n" + "-" * 60)
        print(f"Received: {audio.filename}")
        print(f"Size: {len(audio_bytes)} bytes")
        print(f"Audio RMS: {rms:.6f}")
        print(f"FastConformer transcription: {transcription}")
        print(f"Result: {result}")
        print(f"Messages count: {len(messages)}")
        if len(messages) > 1:
            print("Catch-up messages:")
            for message in messages:
                print(message)
        print(f"Inference time: {inference_seconds:.2f} seconds")
        print("-" * 60 + "\n")

        return response

    except Exception as error:
        print(f"Audio processing error: {error}")

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error)
            }
        )
