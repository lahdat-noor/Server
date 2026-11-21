"""Quran recognition HTTP routes and session-bound canonical tracking pipeline.

FastConformer hypotheses are untrusted input: Locator and Word Cursor guards
select verified reference words before publication. Installed tracking layers
share each recognition session's environment; weights and reference data are
process-wide. Prayer callbacks and request publication cooperate through the
existing locks and transaction guards, never by trusting client ASR text."""
from pathlib import Path
from contextlib import nullcontext
import re
import threading
import time
import unicodedata
import os
import io
import json
import uuid
import secrets
import numpy as np
import torch
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse
from phase1_broadcast import publisher, RequestTimingMiddleware, PublicationError
from broadcast_sessions import registry, SessionError
from recognition_sessions import (RecognitionSession, RecognitionSessions,
    RecognitionSessionError, current_recognition as _bound_recognition)
from rapidfuzz import fuzz
from difflib import SequenceMatcher
from prayer_context import parse_context, ContextError, Context
from prayer_runtime import PrayerRuntime
from azure_prayer import AzurePrayerRuntime
from listening_azure import ListeningAzure, ListeningAzureError
from quran_transaction import QuranTransaction, QuranRequestGuard
AZURE_PRAYER_ENABLED = False  # Existing broadcast mode remains unchanged.
ENABLE_LISTENING_AZURE = os.getenv('ENABLE_LISTENING_AZURE', 'false').lower() == 'true'

ENABLE_PRAYER_STATE = os.getenv('ENABLE_PRAYER_STATE', 'true').lower() == 'true'
PRAYER_CONTEXT_POLICY = os.getenv('PRAYER_CONTEXT_POLICY', 'OPT_IN').upper()
if PRAYER_CONTEXT_POLICY not in ('OPT_IN', 'REQUIRED'):
    raise ValueError('PRAYER_CONTEXT_POLICY must be OPT_IN or REQUIRED')
PRAYER_TEST_MOSQUE_IDS = frozenset(x.strip() for x in os.getenv('PRAYER_TEST_MOSQUE_IDS', '').split(',') if x.strip())

from nemo.core.classes import typecheck

# تعطيل فحص NeuralType لمنع الأخطاء في البث التدفقي
typecheck.set_typecheck_enabled(enabled=False)

# =========================================================
# Paths and settings
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "quran.db"
AUDIO_DIR = BASE_DIR / "received_audio"
AUDIO_DIR.mkdir(exist_ok=True)

SILENCE_RMS_THRESHOLD = 0.0001

# Safety limits for Catch-up and matching
MAX_WORD_CATCH_UP_GAP = 8
MAX_AYAH_CATCH_UP_GAP = 3

# Post-lock transition safety.
# Backward movement must have real evidence; one common word such as "الله"
# is never enough to move the tracker backward.
BACKWARD_MIN_OVERLAP = 2
BACKWARD_UNIQUE_TOKEN_MIN_SCORE = 90

# Conservative fuzzy rescue for the *next* ayah only after a surah is locked.
# It never locks a surah, never changes surahs, and never authorizes backward
# movement. It only rescues a weak next-ayah match when there is already one
# informative exact token plus one strong character-level near-match.
LOCKED_FORWARD_FUZZY_MIN_BASE_SCORE = 65.0
LOCKED_FORWARD_FUZZY_MIN_WORD_SIM = 55.0
LOCKED_FORWARD_FUZZY_MAX_TOKEN_POSITIONS = 40

# Continuity-first cross-surah safety. These are conservative trial thresholds,
# not calibrated probabilities: a shared common word is NOT a reliable match.
LOCKED_CONTINUITY_MIN_SCORE = 85.0
LOCKED_CONTINUITY_MIN_OVERLAP = 2
LOCKED_CONTINUITY_UNIQUE_MIN_SCORE = 95.0
CROSS_SURAH_FAST_MIN_SCORE = 97.0
CROSS_SURAH_FAST_MIN_CONSECUTIVE_WORDS = 3

# Initial Quran Search -> Confirm -> Lock thresholds.
# A normal fuzzy first lock needs strong multi-word evidence.
FIRST_MATCH_MIN_SCORE = 92
FIRST_MATCH_MIN_OVERLAP = 2
# A single exact Quran token may lock only when that token occurs in exactly one
# ayah in the Quran and the selected ayah is a very strong fuzzy match.
FIRST_MATCH_UNIQUE_TOKEN_MIN_SCORE = 95
# Weaker-but-plausible first evidence is kept as PENDING and must be confirmed
# by a following useful chunk from the same surah / nearby ayah.
INITIAL_PENDING_MIN_SCORE = 80
INITIAL_PENDING_MIN_OVERLAP = 1
INITIAL_CONFIRM_MIN_SCORE = 80
INITIAL_CONFIRM_MAX_AYAH_GAP = 2

# =========================================================
# Load FastConformer Quran Model — full-context POST baseline
# =========================================================
from asr_runtime import load_full_context_model, warmup_full_context_model_once
model_path, recognizer_model, device = load_full_context_model()

# Warm the exact same native full-context transcribe() path once at boot.
# This moves NeMo/Lhotse first-call initialization out of the Imam's first clip.
def _warmup_full_context_model_once():
    return warmup_full_context_model_once(recognizer_model, AUDIO_DIR)

_warmup_full_context_model_once()

# =========================================================
# Load Quran database once
# =========================================================

from quran_database import load_quran_database
quran_df = load_quran_database(DB_PATH)

# =========================================================
# Arabic text helpers
# =========================================================

from quran_text import (
    normalize_arabic,
    contains_basmala,
    get_basmala_display,
    strip_post_basmala_overlap,
    split_quran_display_words,
    clean_text_for_quran_word_index
)

quran_df["normalized_text"] = quran_df["aya_text_emlaey"].apply(normalize_arabic)



# After a confirmed basmala, the next overlapped WAV may contain only the
# trailing words of the same basmala.  Those words must never be allowed to
# lock the tracker onto Al-Fatiha (for example: "الرحمن الرحيم").
POST_BASMALA_GUARD_CHUNKS = 2




# Pre-compute where every normalized Quran token occurs.  This is used only for
# initial-lock evidence: a token such as "الصمد" can be highly discriminative,
# while a common token such as "الله" must never lock a surah by itself.
QURAN_TOKEN_POSITION_INDEX = {}
for _, _row in quran_df.iterrows():
    _surah = int(_row["sora"])
    _ayah = int(_row["aya_no"])
    _index_text = clean_text_for_quran_word_index(
        _row["aya_text_emlaey"], _surah, _ayah
    )
    for _token in set(normalize_arabic(_index_text).split()):
        if not _token:
            continue
        QURAN_TOKEN_POSITION_INDEX.setdefault(_token, set()).add((_surah, _ayah))

def get_unique_token_evidence(chunk_text, selected_match):
    """Return exact input tokens that uniquely identify the selected Quran ayah."""
    if selected_match is None:
        return []

    target = (int(selected_match["surah"]), int(selected_match["ayah"]))
    unique_tokens = []
    seen = set()

    for token in normalize_arabic(chunk_text).split():
        # Very short tokens are too fragile to use as a one-token global lock.
        if len(token) < 3 or token in seen:
            continue
        seen.add(token)
        positions = QURAN_TOKEN_POSITION_INDEX.get(token, set())
        if len(positions) == 1 and target in positions:
            unique_tokens.append(token)

    return unique_tokens

def get_informative_exact_tokens(chunk_text, selected_match, max_positions=LOCKED_FORWARD_FUZZY_MAX_TOKEN_POSITIONS):
    """Return exact input tokens that are useful enough to support a fuzzy forward rescue.

    Common Quran words are intentionally excluded. This helper is post-lock only
    and is never used to create the initial surah lock.
    """
    if selected_match is None:
        return []

    target_text = selected_match.get("plain_text") or selected_match.get("display_text") or ""
    target_words = set(normalize_arabic(target_text).split())
    informative = []
    seen = set()

    for token in normalize_arabic(chunk_text).split():
        if len(token) < 3 or token in seen or token not in target_words:
            continue
        seen.add(token)
        positions = QURAN_TOKEN_POSITION_INDEX.get(token, set())
        if 0 < len(positions) <= max_positions:
            informative.append(token)

    return informative

def get_best_fuzzy_token_pair(chunk_text, selected_match, anchor_tokens=None):
    """Return a sequence-anchored character-level near-match.

    Fuzzy comparison is intentionally local to an exact informative anchor.
    This prevents an unrelated input word from matching whichever Quran word
    happens to look most similar somewhere else in the ayah.
    """
    if selected_match is None:
        return None

    target_text = selected_match.get("plain_text") or selected_match.get("display_text") or ""
    input_words = normalize_arabic(chunk_text).split()
    target_words = normalize_arabic(target_text).split()
    anchors = list(anchor_tokens or [])

    best_pair = None
    for anchor in anchors:
        input_positions = [i for i, word in enumerate(input_words) if word == anchor]
        target_positions = [i for i, word in enumerate(target_words) if word == anchor]

        for input_anchor in input_positions:
            for target_anchor in target_positions:
                for offset in (-2, -1, 1, 2):
                    input_index = input_anchor + offset
                    target_index = target_anchor + offset
                    if not (0 <= input_index < len(input_words) and 0 <= target_index < len(target_words)):
                        continue

                    input_word = input_words[input_index]
                    target_word = target_words[target_index]
                    if input_word == target_word or len(input_word) < 3 or len(target_word) < 3:
                        continue

                    similarity = float(fuzz.ratio(input_word, target_word))
                    if best_pair is None or similarity > best_pair[2]:
                        best_pair = (input_word, target_word, similarity)

    return best_pair

def evaluate_locked_next_ayah_fuzzy_rescue(chunk_text, selected_match):
    """Conservatively rescue only the immediate next ayah inside a locked surah.

    Required evidence:
      * tracker is already locked;
      * candidate is exactly current ayah + 1 in the same surah;
      * base matcher score is still reasonably close;
      * at least one informative exact token is present; and
      * another token has strong character-level similarity.

    This cannot create a surah lock, change surahs, or move backward.
    """
    if selected_match is None or current_recognition().tracker.last_surah is None or current_recognition().tracker.last_ayah is None:
        return {"accepted": False, "reason": "Fuzzy rescue unavailable without an existing surah lock"}

    selected_surah = int(selected_match["surah"])
    selected_ayah = int(selected_match["ayah"])
    base_score = float(selected_match.get("score", 0.0))

    if selected_surah != int(current_recognition().tracker.last_surah) or selected_ayah != int(current_recognition().tracker.last_ayah) + 1:
        return {"accepted": False, "reason": "Fuzzy rescue is limited to the immediate next ayah"}

    input_words = normalize_arabic(chunk_text).split()
    if len(input_words) < 2 or base_score < LOCKED_FORWARD_FUZZY_MIN_BASE_SCORE:
        return {"accepted": False, "reason": "Insufficient base evidence for fuzzy next-ayah rescue"}

    informative_exact = get_informative_exact_tokens(chunk_text, selected_match)
    if not informative_exact:
        return {"accepted": False, "reason": "No informative exact token supports fuzzy next-ayah rescue"}

    fuzzy_pair = get_best_fuzzy_token_pair(chunk_text, selected_match, informative_exact)
    if fuzzy_pair is None or fuzzy_pair[2] < LOCKED_FORWARD_FUZZY_MIN_WORD_SIM:
        return {"accepted": False, "reason": "No strong character-level near-match supports fuzzy next-ayah rescue"}

    input_word, target_word, similarity = fuzzy_pair
    return {
        "accepted": True,
        "reason": (
            "Locked next-ayah fuzzy rescue | exact="
            + ",".join(informative_exact)
            + f" | fuzzy={input_word}~{target_word}:{similarity:.1f}%"
            + f" | base_score={base_score:.2f}"
        ),
        "best_score": base_score,
    }

def evaluate_backward_evidence(chunk_text, selected_match):
    """Require multi-word or globally unique exact evidence before moving backward."""
    if selected_match is None:
        return {"accepted": False, "reason": "No backward candidate"}

    score = float(selected_match.get("score", 0.0))
    overlap = int(selected_match.get("overlap_count", 0))

    if overlap >= BACKWARD_MIN_OVERLAP and score >= BACKWARD_UNIQUE_TOKEN_MIN_SCORE:
        return {
            "accepted": True,
            "reason": f"Backward multi-word evidence | score={score:.2f}, overlap={overlap}",
        }

    unique_tokens = get_unique_token_evidence(chunk_text or "", selected_match)
    if unique_tokens and score >= BACKWARD_UNIQUE_TOKEN_MIN_SCORE:
        return {
            "accepted": True,
            "reason": (
                "Backward unique-token evidence: "
                + ", ".join(unique_tokens)
                + f" | score={score:.2f}, overlap={overlap}"
            ),
        }

    return {
        "accepted": False,
        "reason": (
            f"Backward evidence rejected | score={score:.2f}, overlap={overlap}; "
            "needs >=2 exact words or one globally unique exact Quran token"
        ),
    }

def evaluate_initial_lock_evidence(chunk_text, selected_match, pending_match=None, top_candidates=None):
    """Classify first Quran evidence as LOCK, PENDING, or REJECT.

    This function is deliberately used only before the tracker has a locked
    surah.  Post-lock transition behavior is left unchanged in this version.
    """
    if selected_match is None:
        return {"status": "REJECT", "reason": "No initial Quran candidate"}

    score = float(selected_match.get("score", 0.0))
    overlap = int(selected_match.get("overlap_count", 0))
    surah = int(selected_match["surah"])
    ayah = int(selected_match["ayah"])

    unique_tokens = get_unique_token_evidence(chunk_text, selected_match)

    # Detect a near-tie before allowing a normal multi-word first lock.  This is
    # intentionally conservative: ambiguous Quran evidence should become PENDING
    # instead of committing the tracker to whichever row happened to sort first.
    competing_candidates = []
    for candidate in (top_candidates or []):
        candidate_pos = (int(candidate["surah"]), int(candidate["ayah"]))
        if candidate_pos == (surah, ayah):
            continue
        candidate_score = float(candidate.get("score", 0.0))
        candidate_overlap = int(candidate.get("overlap_count", 0))
        if candidate_score >= score - 4.0 and candidate_overlap >= max(1, overlap - 1):
            competing_candidates.append(candidate)
    ambiguous_first_evidence = len(competing_candidates) > 0

    if unique_tokens and score >= FIRST_MATCH_UNIQUE_TOKEN_MIN_SCORE and overlap >= 1:
        return {
            "status": "LOCK",
            "reason": (
                "Unique Quran token evidence: "
                + ", ".join(unique_tokens)
                + f" | score={score:.2f}, overlap={overlap}"
            ),
            "evidence": "UNIQUE_TOKEN",
            "unique_tokens": unique_tokens,
        }

    if (
        score >= FIRST_MATCH_MIN_SCORE
        and overlap >= FIRST_MATCH_MIN_OVERLAP
        and not ambiguous_first_evidence
    ):
        return {
            "status": "LOCK",
            "reason": f"Strong multi-word first evidence | score={score:.2f}, overlap={overlap}",
            "evidence": "STRONG_MULTI_WORD",
            "unique_tokens": unique_tokens,
        }

    if pending_match is not None:
        pending_surah = int(pending_match.get("surah", -1))
        pending_ayah = int(pending_match.get("ayah", -999))
        same_surah = surah == pending_surah
        nearby_ayah = abs(ayah - pending_ayah) <= INITIAL_CONFIRM_MAX_AYAH_GAP

        pending_tokens = set(pending_match.get("tokens", []))
        current_tokens = set(normalize_arabic(chunk_text).split())
        has_new_token_evidence = bool(current_tokens - pending_tokens)
        moved_to_nearby_ayah = ayah != pending_ayah

        if (
            same_surah
            and nearby_ayah
            and score >= INITIAL_CONFIRM_MIN_SCORE
            and overlap >= INITIAL_PENDING_MIN_OVERLAP
            and (has_new_token_evidence or moved_to_nearby_ayah)
        ):
            return {
                "status": "LOCK",
                "reason": (
                    f"Pending first evidence confirmed by following chunk | "
                    f"surah={surah}, previous_ayah={pending_ayah}, current_ayah={ayah}, "
                    f"new_token_evidence={has_new_token_evidence}, "
                    f"score={score:.2f}, overlap={overlap}"
                ),
                "evidence": "PENDING_CONFIRMED",
                "unique_tokens": unique_tokens,
            }

    if score >= INITIAL_PENDING_MIN_SCORE and overlap >= INITIAL_PENDING_MIN_OVERLAP:
        pending_reason = (
            "Ambiguous strong first evidence needs confirmation"
            if ambiguous_first_evidence
            else "Plausible first evidence needs confirmation"
        )
        return {
            "status": "PENDING",
            "reason": f"{pending_reason} | score={score:.2f}, overlap={overlap}",
            "evidence": "AMBIGUOUS_OR_WEAK_FIRST_EVIDENCE",
            "unique_tokens": unique_tokens,
        }

    return {
        "status": "REJECT",
        "reason": f"Initial evidence too weak | score={score:.2f}, overlap={overlap}",
        "evidence": "WEAK_OR_UNRELATED",
        "unique_tokens": unique_tokens,
    }

# =========================================================
# Opening Letters Configuration & Helper Aliases
# =========================================================

QURAN_OPENINGS = {
    "الم": {"surahs": [2, 3, 29, 30, 31, 32], "display": "الٓمٓ"},
    "المص": {"surahs": [7], "display": "الٓمٓصٓ"},
    "الر": {"surahs": [10, 11, 12, 14, 15], "display": "الٓر"},
    "المر": {"surahs": [13], "display": "الٓمٓر"},
    "كهيعص": {"surahs": [19], "display": "كٓهيعٓصٓ"},
    "طه": {"surahs": [20], "display": "طه"},
    "طسم": {"surahs": [26, 28], "display": "طسٓمٓ"},
    "طس": {"surahs": [27], "display": "طسٓ"},
    "يس": {"surahs": [36], "display": "يسٓ"},
    "ص": {"surahs": [38], "display": "صٓ"},
    "حم": {"surahs": [40, 41, 42, 43, 44, 45, 46], "display": "حمٓ"},
    "ق": {"surahs": [50], "display": "قٓ"},
    "ن": {"surahs": [68], "display": "نٓ"}
}

OPENING_ALIASES_RAW = {
    "الم": ["الم", "ألف لام ميم", "الف لام ميم"],
    "المص": ["المص", "ألف لام ميم صاد", "الف لام ميم صاد", "ألف لام ميم ص", "الف لام ميم ص"],
    "الر": ["الر", "ألف لام راء", "الف لام راء", "ألف لام را", "الف لام را"],
    "المر": ["المر", "ألف لام ميم راء", "الف لام ميم راء", "ألف لام ميم را", "الف لام ميم را"],
    "كهيعص": ["كهيعص", "كاف هاء ياء عين صاد", "كاف ها يا عين صاد", "كاف هاء يا عين صاد"],
    "طه": ["طه", "طا ها", "طا هاء", "طاء ها", "طاء هاء", "طاها"],
    "طسم": ["طسم", "طا سين ميم", "طاء سين ميم"],
    "طس": ["طس", "طا سين", "طاء سين"],
    "يس": ["يس", "يا سين", "ياء سين", "ياسين"],
    "ص": ["ص", "صاد"],
    "حم": ["حم", "حا ميم", "حاء ميم"],
    "حم عسق": ["حم عسق", "حا ميم عسق", "حاء ميم عسق", "حا ميم عين سين قاف", "حاء ميم عين سين قاف"],
    "عسق": ["عسق", "عين سين قاف"],
    "ق": ["ق", "قاف"],
    "ن": ["ن", "نون"]
}

OPENING_ALIAS_MAP = {}
for canonical_opening, aliases in OPENING_ALIASES_RAW.items():
    for alias in aliases:
        OPENING_ALIAS_MAP[normalize_arabic(alias)] = canonical_opening

def detect_quran_opening(text):
    normalized = normalize_arabic(text)
    return OPENING_ALIAS_MAP.get(normalized)

def is_reliable_chunk_text(text, min_words=1):
    normalized = normalize_arabic(text)
    words = normalized.split()
    if len(words) < min_words:
        return False
    return True

def clean_display_text_for_recitation(display_text, transcribed_text):
    original_display_text = str(display_text).strip()
    if contains_basmala(transcribed_text):
        return get_basmala_display()

    normalized_original = normalize_arabic(original_display_text)
    normalized_basmala = normalize_arabic("بسم الله الرحمن الرحيم")

    if normalized_original.startswith(normalized_basmala):
        original_words = original_display_text.split()
        basmala_word_count = len("بسم الله الرحمن الرحيم".split())
        cleaned_text = " ".join(original_words[basmala_word_count:]).strip()
        if not cleaned_text:
            return get_basmala_display()
        return cleaned_text

    return original_display_text

# =========================================================
# Quran Matching & Fuzzy Engine
# =========================================================

def locate_verse_from_db(transcribed_text, min_score=85, allowed_surahs=None, min_ayah=None, max_ayah=None):
    normalized_input = normalize_arabic(transcribed_text)
    input_words = normalized_input.split()
    input_word_set = set(input_words)

    candidate_rows = quran_df

    if allowed_surahs:
        candidate_rows = candidate_rows[candidate_rows["sora"].isin(list(allowed_surahs))]

    if min_ayah is not None:
        candidate_rows = candidate_rows[candidate_rows["aya_no"] >= int(min_ayah)]

    if max_ayah is not None:
        candidate_rows = candidate_rows[candidate_rows["aya_no"] <= int(max_ayah)]

    candidates = []
    required_overlap = 1 if len(input_words) <= 2 else 2

    for _, row in candidate_rows.iterrows():
        ayah_text = row["normalized_text"]
        ayah_words = ayah_text.split()
        ayah_word_set = set(ayah_words)

        overlap_words = input_word_set.intersection(ayah_word_set)
        overlap_count = len(overlap_words)

        if len(ayah_words) <= 2 and len(input_words) > 3:
            continue

        if overlap_count < required_overlap:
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
        return {"status": "NO_CANDIDATES", "best_match": None, "top_candidates": []}

    candidates = sorted(candidates, key=lambda item: (item["score"], item["overlap_count"]), reverse=True)
    best = candidates[0]
    status = "MATCH_FOUND" if best["score"] >= min_score else "NO_CONFIDENT_MATCH"

    return {"status": status, "best_match": best, "top_candidates": candidates[:10]}

def longest_consecutive_ayah_words(chunk_text, selected_match):
    """Find the longest exact, ordered run, not just a set of common tokens.

    Sliding overlap can repeat words, so this alone cannot confirm a transition;
    a distinctive word and strong score are also required for fast confirmation.
    """
    input_words = normalize_arabic(chunk_text).split()
    target_words = normalize_arabic(selected_match.get("plain_text", "")).split()
    if not input_words or not target_words:
        return 0
    longest = 0
    for i in range(len(input_words)):
        for j in range(len(target_words)):
            count = 0
            while (i + count < len(input_words) and j + count < len(target_words)
                   and input_words[i + count] == target_words[j + count]):
                count += 1
            longest = max(longest, count)
    return longest


def find_reliable_locked_match(chunk_text, candidate_result=None):
    """Is there safe evidence for staying in the already locked surah?

    A high fuzzy score on ONE common word does not count as continuity evidence.
    Check allowed nearby ayahs and their existing safety/transition guards.
    """
    if current_recognition().tracker.last_surah is None or current_recognition().tracker.last_ayah is None:
        return None
    if candidate_result is None:
        candidate_result = locate_verse_from_db(
            chunk_text, min_score=75,
            allowed_surahs=[current_recognition().tracker.last_surah],
            min_ayah=max(1, current_recognition().tracker.last_ayah - 5),
            max_ayah=current_recognition().tracker.last_ayah + MAX_AYAH_CATCH_UP_GAP
        )
    for candidate in candidate_result.get("top_candidates", []):
        if int(candidate["surah"]) != int(current_recognition().tracker.last_surah):
            continue
        score = float(candidate.get("score", 0))
        overlap = int(candidate.get("overlap_count", 0))
        consecutive = longest_consecutive_ayah_words(chunk_text, candidate)
        ordinary = (score >= LOCKED_CONTINUITY_MIN_SCORE
                    and overlap >= LOCKED_CONTINUITY_MIN_OVERLAP
                    and consecutive >= 2)
        unique_word = (score >= LOCKED_CONTINUITY_UNIQUE_MIN_SCORE
                       and bool(get_unique_token_evidence(chunk_text, candidate)))
        if not (ordinary or unique_word):
            continue
        gate = contextual_safety_gate(candidate, chunk_text=chunk_text)
        if gate["decision"] == "SAFE_TO_DISPLAY":
            return candidate
    return None


def locate_verse_with_tracker_context(transcribed_text, min_score=85):
    if current_recognition().tracker.pending_candidate_surahs and current_recognition().tracker.last_surah is None:
        pending_result = locate_verse_from_db(
            transcribed_text, min_score=min_score,
            allowed_surahs=current_recognition().tracker.pending_candidate_surahs, min_ayah=2, max_ayah=4
        )
        if pending_result["best_match"] is not None:
            return pending_result

    if current_recognition().tracker.last_surah is not None and current_recognition().tracker.last_ayah is not None:
        contextual_result = locate_verse_from_db(
            transcribed_text, min_score=min_score,
            allowed_surahs=[current_recognition().tracker.last_surah],
            min_ayah=max(1, current_recognition().tracker.last_ayah - 5),
            max_ayah=current_recognition().tracker.last_ayah + MAX_AYAH_CATCH_UP_GAP
        )
        # Requiring a SAFE, multi-word (or unique-token) local match avoids
        # trapping the reader in the old surah on one ubiquitous word.
        if find_reliable_locked_match(transcribed_text, contextual_result) is not None:
            current_recognition().tracker.pending_surah_transition = None
            return contextual_result
        # A weak/no local match permits discovery, but NOT automatic acceptance.
        return locate_verse_from_db(transcribed_text, min_score=min_score)

    return locate_verse_from_db(transcribed_text, min_score=min_score)


def verify_cross_surah_candidate(chunk_text, selected_match):
    """Fast-confirm unmistakable new verses, otherwise use independent evidence."""
    target_surah = int(selected_match["surah"])
    target_ayah = int(selected_match["ayah"])
    score = float(selected_match.get("score", 0))
    overlap = int(selected_match.get("overlap_count", 0))
    words = set(normalize_arabic(chunk_text).split())

    # Defense in depth: also guards exact-short-ayah matching, which bypasses
    # locate_verse_with_tracker_context() entirely.
    local_match = find_reliable_locked_match(chunk_text)
    if local_match is not None:
        current_recognition().tracker.pending_surah_transition = None
        return False, ("Reliable locked-surah match takes priority: "
                       f"{local_match['surah']}:{local_match['ayah']} "
                       f"score={local_match['score']:.2f}")

    unique_tokens = get_unique_token_evidence(chunk_text, selected_match)
    consecutive = longest_consecutive_ayah_words(chunk_text, selected_match)
    if (score >= CROSS_SURAH_FAST_MIN_SCORE
            and overlap >= CROSS_SURAH_FAST_MIN_CONSECUTIVE_WORDS
            and consecutive >= CROSS_SURAH_FAST_MIN_CONSECUTIVE_WORDS
            and unique_tokens):
        current_recognition().tracker.pending_surah_transition = None
        return True, ("FAST_CROSS_SURAH_CONFIRM | unique=" + ",".join(unique_tokens)
                      + f" | consecutive={consecutive} | score={score:.2f}")

    # No unique three-word consecutive proof: preserve the existing delayed
    # path to avoid a transition on generic expressions or ASR hallucinations.
    distinctive = bool(unique_tokens)
    strong = score >= 92 and (overlap >= 3 or (overlap >= 2 and distinctive))
    if not strong:
        current_recognition().tracker.pending_surah_transition = None
        return False, "New-surah evidence insufficient (needs strong distinctive multi-word match)"

    pending = current_recognition().tracker.pending_surah_transition
    if pending and pending["surah"] == target_surah and abs(pending["ayah"] - target_ayah) <= 2:
        fresh_words = words - pending["tokens"]
        candidate_words = set(normalize_arabic(selected_match.get("plain_text", "")).split())
        fresh_evidence = fresh_words & candidate_words
        if fresh_evidence:
            current_recognition().tracker.pending_surah_transition = None
            return True, "DELAYED_CROSS_SURAH_CONFIRM | new non-overlap Quran words"
    current_recognition().tracker.pending_surah_transition = {
        "surah": target_surah, "ayah": target_ayah, "tokens": words
    }
    return False, "New-surah candidate pending independent word evidence"


def hold_current_surah(chunk_text, reason):
    return ensure_message_diagnostics([{
        "mode": "QURAN", "surah": current_recognition().tracker.last_surah, "ayah": current_recognition().tracker.last_ayah,
        "text": None, "display_text": None,
        "decision": "CROSS_SURAH_PENDING_OR_REJECTED", "safety": "DO_NOT_DISPLAY",
        "last_confirmed_surah": current_recognition().tracker.last_surah,
        "last_confirmed_ayah": current_recognition().tracker.last_ayah,
        "last_confirmed_text": current_recognition().tracker.last_display_text,
        "safety_reason": reason, "tracker_reason": "Previous Quran position preserved"
    }], chunk_text)

def find_exact_short_ayah_candidates(chunk_text, max_words=3):
    normalized_chunk = normalize_arabic(chunk_text)
    chunk_words = normalized_chunk.split()

    if len(chunk_words) > max_words:
        return []

    matches = []
    for _, row in quran_df.iterrows():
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

def get_display_phrase(chunk_text, official_display_text, max_words=10, min_words=4, min_match_words=2):
    official_words = split_quran_display_words(official_display_text)
    official_norm_words = [normalize_arabic(word) for word in official_words]
    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words or len(official_words) <= max_words or not chunk_norm_words:
        return official_display_text

    matcher = SequenceMatcher(None, official_norm_words, chunk_norm_words)
    match = matcher.find_longest_match(0, len(official_norm_words), 0, len(chunk_norm_words))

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

def get_display_phrase_with_span(chunk_text, official_display_text, max_words=10, min_words=4, min_match_words=2):
    official_words = split_quran_display_words(official_display_text)
    official_norm_words = [normalize_arabic(word) for word in official_words]
    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words or not chunk_norm_words:
        return official_display_text, None, None

    matcher = SequenceMatcher(None, official_norm_words, chunk_norm_words)
    match = matcher.find_longest_match(0, len(official_norm_words), 0, len(chunk_norm_words))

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
# Catch-up Mechanism
# =========================================================

def get_missing_ayahs_for_display(surah, from_ayah, to_ayah):
    rows = quran_df[
        (quran_df["sora"] == surah)
        & (quran_df["aya_no"] > from_ayah)
        & (quran_df["aya_no"] <= to_ayah)
    ].sort_values("aya_no")

    messages = []
    for _, row in rows.iterrows():
        official_text = row["aya_text_tashkil"]
        word_count = len(split_quran_display_words(official_text))

        messages.append({
            "mode": "QURAN",
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": int(row["aya_no"]),
            "text": official_text,
            "display_text": official_text,
            "canonical_text": official_text,
            "matched_start_word": 0,
            "matched_end_word": word_count,
            "display_mode": "FULL_AYAH",
            "decision": "CATCH_UP_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        })

    return messages

def find_additional_consecutive_ayahs_in_chunk(chunk_text, surah, selected_ayah, max_lookahead=4):
    normalized_chunk = normalize_arabic(chunk_text)
    input_words = normalized_chunk.split()
    input_word_set = set(input_words)

    if not normalized_chunk or not input_words:
        return []

    rows = quran_df[
        (quran_df["sora"] == int(surah))
        & (quran_df["aya_no"] > int(selected_ayah))
        & (quran_df["aya_no"] <= int(selected_ayah) + int(max_lookahead))
    ].sort_values("aya_no")

    confirmed = []
    for _, row in rows.iterrows():
        ayah_normalized = row["normalized_text"]
        ayah_words = ayah_normalized.split()

        if not ayah_words:
            break

        overlap_count = len(input_word_set.intersection(set(ayah_words)))
        exact_phrase_found = ayah_normalized in normalized_chunk
        partial_score = fuzz.partial_ratio(normalized_chunk, ayah_normalized)
        token_score = fuzz.token_set_ratio(normalized_chunk, ayah_normalized)

        required_overlap = len(ayah_words) if len(ayah_words) <= 3 else max(2, round(len(ayah_words) * 0.6))
        strong_fuzzy_match = (partial_score >= 92 and token_score >= 85 and overlap_count >= required_overlap)

        if not exact_phrase_found and not strong_fuzzy_match:
            break

        confirmed.append({
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": int(row["aya_no"]),
            "score": round(max(partial_score, token_score), 2),
            "overlap_count": overlap_count,
            "plain_text": row["aya_text_emlaey"],
            "display_text": row["aya_text_tashkil"]
        })

    return confirmed

# =========================================================
# Sequential Tracker State Machine
# =========================================================

class SequentialTracker:
    """Retain verse-location continuity and pending transitions for one session.
    
    A candidate match is not automatically a location change. Initial, backward
    and cross-surah evidence have distinct guards to prevent common-word jumps."""
    def __init__(self, max_forward_jump=1, resync_score=98):
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None
        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.pending_initial_match = None
        self.pending_surah_transition = None
        self.post_basmala_guard_remaining = 0
        self.max_forward_jump = max_forward_jump
        self.resync_score = resync_score

    def reset(self):
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None
        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.pending_initial_match = None
        self.pending_surah_transition = None
        self.post_basmala_guard_remaining = 0

    def set_pending_opening(self, opening, candidate_surahs):
        self.pending_opening = opening
        self.pending_candidate_surahs = list(candidate_surahs)
        self.pending_initial_match = None

    def clear_pending_opening(self):
        self.pending_opening = None
        self.pending_candidate_surahs = []

    def set_pending_initial_match(self, selected_match, chunk_text):
        self.pending_initial_match = {
            "surah": int(selected_match["surah"]),
            "ayah": int(selected_match["ayah"]),
            "score": float(selected_match.get("score", 0.0)),
            "overlap_count": int(selected_match.get("overlap_count", 0)),
            "tokens": normalize_arabic(chunk_text).split(),
        }

    def clear_pending_initial_match(self):
        self.pending_initial_match = None

    def get_last_ayah_in_surah(self, surah):
        rows = quran_df[quran_df["sora"] == surah]
        return int(rows["aya_no"].max()) if not rows.empty else None

    def is_current_surah_finished(self):
        if self.last_surah is None or self.last_ayah is None:
            return False
        final_ayah = self.get_last_ayah_in_surah(self.last_surah)
        return False if final_ayah is None else self.last_ayah >= final_ayah

    def check_transition(self, best_match, safety_decision, display_text, evidence_text="", cross_surah_confirmed=False):
        if safety_decision != "SAFE_TO_DISPLAY":
            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": "Safety gate rejected the match",
                "display_text": self.last_display_text
            }

        current_surah = best_match["surah"]
        current_ayah = best_match["ayah"]
        current_score = best_match["score"]

        if (
            self.pending_candidate_surahs
            and current_surah in self.pending_candidate_surahs
            and current_score >= 85
        ):
            pending_opening = self.pending_opening
            self.last_surah = current_surah
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self.clear_pending_opening()

            return {
                "tracker_decision": "ACCEPT_PENDING_OPENING_SURAH",
                "reason": f"Opening {pending_opening} resolved to surah {current_surah}",
                "display_text": display_text
            }

        if self.last_surah is None:
            self.last_surah = current_surah
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self.clear_pending_opening()
            self.clear_pending_initial_match()

            print(
                f"[QURAN_LOCK] surah={current_surah} ayah={current_ayah} "
                f"score={current_score:.2f}"
            )

            return {
                "tracker_decision": "ACCEPT_FIRST_MATCH",
                "reason": "First confirmed ayah, surah locked",
                "display_text": display_text
            }

        if current_surah != self.last_surah:
            if not cross_surah_confirmed:
                return {
                    "tracker_decision": "KEEP_LAST_CONFIRMED",
                    "reason": "Cross-surah change lacks independent confirmation",
                    "display_text": self.last_display_text
                }
            previous_surah = self.last_surah
            self.last_surah = current_surah
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            self.clear_pending_opening()
            return {
                "tracker_decision": "ACCEPT_CONFIRMED_NEW_SURAH",
                "reason": f"Verified new surah {previous_surah} -> {current_surah}",
                "display_text": display_text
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
            return {
                "tracker_decision": "ACCEPT_FORWARD",
                "reason": f"Moved forward by {ayah_diff} ayah(s)",
                "display_text": display_text
            }

        if 2 <= ayah_diff <= MAX_AYAH_CATCH_UP_GAP:
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None
            return {
                "tracker_decision": "ACCEPT_FORWARD_GAP_FOR_CATCH_UP",
                "reason": f"Small forward gap accepted for Catch-up. Moved by {ayah_diff} ayahs",
                "display_text": display_text
            }

        if ayah_diff < 0:
            backward_distance = abs(ayah_diff)
            backward_evidence = evaluate_backward_evidence(evidence_text, best_match)
            if backward_distance <= 5 and backward_evidence["accepted"]:
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                return {
                    "tracker_decision": "ACCEPT_BACKWARD_REPEAT",
                    "reason": (
                        f"Imam repeated a previous ayah. Backward by {backward_distance} | "
                        + backward_evidence["reason"]
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": (
                    f"Backward jump rejected. Dist={backward_distance}, score={current_score} | "
                    + backward_evidence["reason"]
                ),
                "display_text": self.last_display_text
            }

        return {
            "tracker_decision": "KEEP_LAST_CONFIRMED",
            "reason": f"Forward jump rejected. Expected ayah {self.last_ayah + 1}, got {current_ayah}",
            "display_text": self.last_display_text
        }



def process_quran_opening(chunk_text):
    if current_recognition().tracker.last_surah is not None:
        return None  # Opening letters must not bypass a locked surah.
    canonical_opening = detect_quran_opening(chunk_text)
    if canonical_opening is None:
        return None

    if canonical_opening == "حم عسق":
        current_recognition().tracker.last_surah = 42
        current_recognition().tracker.last_ayah = 2
        current_recognition().tracker.last_display_text = "عٓسٓقٓ"
        current_recognition().tracker.last_word_end_index = None
        current_recognition().tracker.clear_pending_opening()
        current_recognition().tracker.clear_pending_initial_match()

        return [
            {
                "mode": "QURAN", "surah": 42, "surah_name": "الشورى", "ayah": 1,
                "text": "حمٓ", "display_text": "حمٓ", "canonical_text": "حمٓ",
                "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
                "decision": "OPENING_LETTERS_CONFIRMED", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
            },
            {
                "mode": "QURAN", "surah": 42, "surah_name": "الشورى", "ayah": 2,
                "text": "عٓسٓقٓ", "display_text": "عٓسٓقٓ", "canonical_text": "عٓسٓقٓ",
                "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
                "decision": "OPENING_LETTERS_CONFIRMED", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
            }
        ]

    if canonical_opening == "عسق":
        if current_recognition().tracker.pending_opening != "حم" or 42 not in current_recognition().tracker.pending_candidate_surahs:
            return None

        current_recognition().tracker.last_surah = 42
        current_recognition().tracker.last_ayah = 2
        current_recognition().tracker.last_display_text = "عٓسٓقٓ"
        current_recognition().tracker.last_word_end_index = None
        current_recognition().tracker.clear_pending_opening()
        current_recognition().tracker.clear_pending_initial_match()

        return [{
            "mode": "QURAN", "surah": 42, "surah_name": "الشورى", "ayah": 2,
            "text": "عٓسٓقٓ", "display_text": "عٓسٓقٓ", "canonical_text": "عٓسٓقٓ",
            "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
            "decision": "OPENING_LETTERS_CONFIRMED", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
        }]

    opening_info = QURAN_OPENINGS.get(canonical_opening)
    if opening_info is None:
        return None

    candidate_surahs = opening_info["surahs"]
    display_text = opening_info["display"]

    if len(candidate_surahs) > 1:
        current_recognition().tracker.set_pending_opening(canonical_opening, candidate_surahs)
        return [{
            "mode": "QURAN", "surah": None, "ayah": 1,
            "text": display_text, "display_text": display_text, "canonical_text": display_text,
            "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
            "decision": "OPENING_LETTERS_PENDING_SURAH", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
        }]

    confirmed_surah = candidate_surahs[0]
    current_recognition().tracker.last_surah = confirmed_surah
    current_recognition().tracker.last_ayah = 1
    current_recognition().tracker.last_display_text = display_text
    current_recognition().tracker.last_word_end_index = None
    current_recognition().tracker.clear_pending_opening()
    current_recognition().tracker.clear_pending_initial_match()

    surah_rows = quran_df[quran_df["sora"] == confirmed_surah]
    surah_name = surah_rows.iloc[0]["sora_name_ar"] if not surah_rows.empty else None

    return [{
        "mode": "QURAN", "surah": confirmed_surah, "surah_name": surah_name, "ayah": 1,
        "text": display_text, "display_text": display_text, "canonical_text": display_text,
        "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
        "decision": "OPENING_LETTERS_CONFIRMED", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
    }]

def select_current_ayah(locator_result, min_score=80, chunk_text=""):
    if locator_result["status"] == "NO_CANDIDATES":
        return None

    candidates = locator_result["top_candidates"]
    if not candidates:
        return None

    if current_recognition().tracker.pending_candidate_surahs:
        pending_candidates = [
            c for c in candidates if c["surah"] in current_recognition().tracker.pending_candidate_surahs
        ]
        if pending_candidates:
            pending_candidates = sorted(pending_candidates, key=lambda item: (item["score"], item["overlap_count"]), reverse=True)
            best_pending = pending_candidates[0]
            if best_pending["score"] >= 75:
                return best_pending

    if current_recognition().tracker.last_surah is not None:
        locked_candidates = [c for c in candidates if c["surah"] == current_recognition().tracker.last_surah]
        if locked_candidates:
            locked_candidates = sorted(locked_candidates, key=lambda item: (item["score"], item["overlap_count"]), reverse=True)
            reliable_local = find_reliable_locked_match(
                chunk_text, {"top_candidates": locked_candidates}
            )
            if reliable_local is not None:
                return reliable_local

    best_candidate = candidates[0]
    return best_candidate if best_candidate["score"] >= min_score else best_candidate

def contextual_safety_gate(selected_match, strict_score=85, context_score=75, resync_score=95, chunk_text=""):
    if selected_match is None:
        return {"decision": "DO_NOT_DISPLAY", "reason": "No selected match", "best_score": 0}

    score = selected_match["score"]
    surah = selected_match["surah"]
    ayah = selected_match["ayah"]
    overlap_count = int(selected_match.get("overlap_count", 0))

    if current_recognition().tracker.pending_candidate_surahs and surah in current_recognition().tracker.pending_candidate_surahs:
        if score >= context_score and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"Match confirmed by pending Quran opening, score={score}", "best_score": score}
        return {"decision": "DO_NOT_DISPLAY", "reason": f"Pending opening needs stronger evidence, score={score}", "best_score": score}

    if current_recognition().tracker.last_surah is None:
        if score >= 80 and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"First match accepted with evidence, score={score}", "best_score": score}
        return {"decision": "DO_NOT_DISPLAY", "reason": f"First match rejected: score={score}, overlap={overlap_count}", "best_score": score}

    if surah == current_recognition().tracker.last_surah:
        ayah_diff = ayah - current_recognition().tracker.last_ayah
        if 0 <= ayah_diff <= current_recognition().tracker.max_forward_jump and score >= context_score and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"Contextual safe match: same surah, score={score}", "best_score": score}

        if 2 <= ayah_diff <= MAX_AYAH_CATCH_UP_GAP and score >= strict_score and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"Small forward gap accepted for Catch-up, gap={ayah_diff}, score={score}", "best_score": score}

        if ayah_diff < 0:
            backward_evidence = evaluate_backward_evidence(chunk_text, selected_match)
            if score >= strict_score and backward_evidence["accepted"]:
                return {
                    "decision": "SAFE_TO_DISPLAY",
                    "reason": backward_evidence["reason"],
                    "best_score": score,
                }
            return {
                "decision": "DO_NOT_DISPLAY",
                "reason": backward_evidence["reason"],
                "best_score": score,
            }

        return {"decision": "DO_NOT_DISPLAY", "reason": f"Unsafe movement inside locked surah, diff={ayah_diff}, score={score}", "best_score": score}

    if score >= strict_score and overlap_count >= 1:
        return {"decision": "SAFE_TO_DISPLAY", "reason": f"Strong possible new-surah match, score={score}", "best_score": score}

    return {"decision": "DO_NOT_DISPLAY", "reason": f"Low confidence or unsafe surah transition, score={score}", "best_score": score}

def build_quran_json(selected_match, final_display, safety_decision, tracker_decision, canonical_text=None, matched_start_word=None, matched_end_word=None, display_mode="FULL_AYAH"):
    resolved_canonical = canonical_text if canonical_text is not None else final_display

    if selected_match is None:
        return {
            "mode": "QURAN", "surah": None, "ayah": None, "text": final_display,
            "display_text": final_display, "canonical_text": resolved_canonical,
            "matched_start_word": matched_start_word, "matched_end_word": matched_end_word,
            "display_mode": display_mode, "decision": tracker_decision, "safety": safety_decision
        }

    return {
        "mode": "QURAN", "surah": selected_match["surah"], "surah_name": selected_match["surah_name"], "ayah": selected_match["ayah"],
        "text": final_display, "display_text": final_display, "canonical_text": resolved_canonical,
        "matched_start_word": matched_start_word, "matched_end_word": matched_end_word,
        "display_mode": display_mode, "decision": tracker_decision, "safety": safety_decision
    }

# =========================================================
# Process Live Transcription via Pipeline
# =========================================================

def process_chunk_text(chunk_text):
    raw_chunk_text = str(chunk_text).strip()

    # ---------------------------------------------------------
    # Post-basmala overlap guard
    # ---------------------------------------------------------
    # Fixed overlapping WAVs can repeat the end of the basmala in the next
    # chunk.  Before the first surah is locked, strip only that known prefix.
    # If the chunk contains nothing except the repeated tail, HOLD instead of
    # searching the Quran and accidentally locking onto Al-Fatiha.
    if current_recognition().tracker.last_surah is None and current_recognition().tracker.post_basmala_guard_remaining > 0:
        cleaned_text, stripped_tail, stripped_prefix = strip_post_basmala_overlap(raw_chunk_text)
        current_recognition().tracker.post_basmala_guard_remaining = max(0, current_recognition().tracker.post_basmala_guard_remaining - 1)

        if stripped_tail:
            print(
                f"[POST_BASMALA_GUARD] stripped={stripped_prefix!r} "
                f"remaining={cleaned_text!r} guard_left={current_recognition().tracker.post_basmala_guard_remaining}"
            )

            if not cleaned_text:
                return ensure_message_diagnostics([{
                    "mode": "QURAN", "surah": None, "ayah": None, "text": None,
                    "decision": "POST_BASMALA_TAIL_HOLD", "safety": "DO_NOT_DISPLAY",
                    "last_confirmed_surah": current_recognition().tracker.last_surah,
                    "last_confirmed_ayah": current_recognition().tracker.last_ayah,
                    "last_confirmed_text": current_recognition().tracker.last_display_text,
                    "safety_reason": "Repeated basmala tail removed from overlapped chunk",
                    "tracker_reason": "Tracker remains unlocked; waiting for Quran content after basmala"
                }], raw_chunk_text)

            # A real ayah started in the same overlapped WAV after the repeated
            # basmala tail.  Search only the new Quran content.
            chunk_text = cleaned_text
            current_recognition().tracker.post_basmala_guard_remaining = 0
        else:
            # First non-basmala-tail evidence after the basmala: process it
            # normally and end the temporary guard.
            chunk_text = raw_chunk_text
            current_recognition().tracker.post_basmala_guard_remaining = 0
    else:
        chunk_text = raw_chunk_text

    if contains_basmala(chunk_text):
        basmala_text = get_basmala_display()

        # A basmala itself must never lock a surah.  It also invalidates any
        # weak pending evidence that came before it (for example from takbir).
        if current_recognition().tracker.last_surah is None:
            current_recognition().tracker.clear_pending_initial_match()
            current_recognition().tracker.post_basmala_guard_remaining = POST_BASMALA_GUARD_CHUNKS

        return [{
            "mode": "QURAN", "surah": None, "ayah": None, "text": basmala_text,
            "display_text": basmala_text, "canonical_text": basmala_text,
            "matched_start_word": 0, "matched_end_word": len(str(basmala_text).split()),
            "display_mode": "FULL_PHRASE", "decision": "BASMALA_DISPLAY", "safety": "SAFE_TO_DISPLAY",
            "score": 100.0, "overlap_count": len(normalize_arabic(basmala_text).split()),
            "safety_reason": "Exact basmala phrase detected", "tracker_reason": ""
        }]

    opening_messages = process_quran_opening(chunk_text)
    if opening_messages is not None:
        return opening_messages

    short_matches = find_exact_short_ayah_candidates(chunk_text, max_words=3)
    if len(short_matches) == 1:
        selected = short_matches[0]
        display_phrase = clean_display_text_for_recitation(selected["display_text"], chunk_text)

        previous_surah = current_recognition().tracker.last_surah
        previous_ayah = current_recognition().tracker.last_ayah

        cross_confirmed = False
        if previous_surah is not None and selected["surah"] != previous_surah:
            cross_confirmed, reason = verify_cross_surah_candidate(chunk_text, selected)
            if not cross_confirmed:
                return hold_current_surah(chunk_text, reason)
        tracker_result = current_recognition().tracker.check_transition(
            selected, "SAFE_TO_DISPLAY", display_phrase, evidence_text=chunk_text,
            cross_surah_confirmed=cross_confirmed
        )
        tracker_decision = tracker_result["tracker_decision"]

        if (
            tracker_decision == "ACCEPT_FORWARD_GAP_FOR_CATCH_UP"
            and previous_surah is not None and previous_ayah is not None
            and selected["surah"] == previous_surah and selected["ayah"] > previous_ayah + 1
            and (selected["ayah"] - previous_ayah) <= MAX_AYAH_CATCH_UP_GAP
        ):
            catch_up_messages = get_missing_ayahs_for_display(
                surah=selected["surah"], from_ayah=previous_ayah, to_ayah=selected["ayah"]
            )
            if catch_up_messages:
                current_recognition().tracker.last_surah = selected["surah"]
                current_recognition().tracker.last_ayah = selected["ayah"]
                current_recognition().tracker.last_display_text = catch_up_messages[-1]["text"]
                current_recognition().tracker.last_word_end_index = len(selected["display_text"].split())

                for message in catch_up_messages:
                    message["score"] = selected["score"]
                    message["transcription"] = chunk_text
                    message["overlap_count"] = int(selected.get("overlap_count", 0))
                    message["safety_reason"] = "Exact short ayah confirmed forward gap"
                    message["tracker_reason"] = tracker_result.get("reason", "")
                return catch_up_messages

        final_safety = "DO_NOT_DISPLAY" if tracker_decision == "KEEP_LAST_CONFIRMED" else "SAFE_TO_DISPLAY"
        message = build_quran_json(
            selected, tracker_result["display_text"], final_safety, tracker_decision,
            canonical_text=display_phrase, matched_start_word=0, matched_end_word=len(split_quran_display_words(display_phrase)),
            display_mode="FULL_AYAH"
        )
        message["score"] = selected["score"]
        message["transcription"] = chunk_text
        message["overlap_count"] = int(selected.get("overlap_count", 0))
        message["safety_reason"] = (reason if cross_confirmed else "Exact short ayah match") if final_safety == "SAFE_TO_DISPLAY" else "Short ayah transition rejected"
        message["tracker_reason"] = tracker_result.get("reason", "")
        return [message]

    if len(short_matches) > 1 and current_recognition().tracker.last_surah is not None:
        return hold_current_surah(chunk_text, "Ambiguous short Quran text while surah is locked")

    if len(short_matches) > 1:
        return ensure_message_diagnostics([{
            "mode": "QURAN", "surah": None, "ayah": None, "text": short_matches[0]["display_text"],
            "decision": "AMBIGUOUS_SHORT_AYAH_DISPLAY", "safety": "SAFE_TO_DISPLAY",
            "safety_reason": "Exact short Quran text is safe to display", "tracker_reason": "Ambiguous short text"
        }], chunk_text)

    locator_result = locate_verse_with_tracker_context(chunk_text, min_score=75)
    selected = select_current_ayah(locator_result, min_score=80, chunk_text=chunk_text)

    if selected is None:
        return ensure_message_diagnostics([{
            "mode": "QURAN", "surah": None, "ayah": None, "text": None,
            "decision": "NO_CANDIDATES_KEEP_LAST", "safety": "DO_NOT_DISPLAY",
            "last_confirmed_surah": current_recognition().tracker.last_surah, "last_confirmed_ayah": current_recognition().tracker.last_ayah,
            "last_confirmed_text": current_recognition().tracker.last_display_text, "safety_reason": "No candidate passed filters",
            "tracker_reason": "Tracker state preserved"
        }], chunk_text)

    cross_confirmed = False
    if current_recognition().tracker.last_surah is not None and selected["surah"] != current_recognition().tracker.last_surah:
        cross_confirmed, reason = verify_cross_surah_candidate(chunk_text, selected)
        if not cross_confirmed:
            return hold_current_surah(chunk_text, reason)

    # ---------------------------------------------------------
    # Initial Quran Search -> Confirm -> Lock gate (v1)
    # ---------------------------------------------------------
    # This is the only synchronization behavior intentionally changed in this
    # version.  Once a surah is locked, the existing contextual tracker below
    # continues to behave exactly as before.
    initial_lock_result = None
    if current_recognition().tracker.last_surah is None and not current_recognition().tracker.pending_candidate_surahs:
        initial_lock_result = evaluate_initial_lock_evidence(
            chunk_text,
            selected,
            pending_match=current_recognition().tracker.pending_initial_match,
            top_candidates=locator_result.get("top_candidates", []),
        )

        if initial_lock_result["status"] == "PENDING":
            current_recognition().tracker.set_pending_initial_match(selected, chunk_text)
            print(
                f"[QURAN_INITIAL_PENDING] surah={selected['surah']} ayah={selected['ayah']} "
                f"score={selected['score']:.2f} overlap={selected.get('overlap_count', 0)} | "
                f"{initial_lock_result['reason']}"
            )
            return ensure_message_diagnostics([{
                "mode": "QURAN",
                "surah": selected["surah"],
                "surah_name": selected.get("surah_name"),
                "ayah": selected["ayah"],
                "text": None,
                "display_text": None,
                "canonical_text": selected.get("display_text"),
                "decision": "INITIAL_MATCH_PENDING_CONFIRMATION",
                "safety": "DO_NOT_DISPLAY",
                "score": selected.get("score", 0.0),
                "overlap_count": int(selected.get("overlap_count", 0)),
                "safety_reason": initial_lock_result["reason"],
                "tracker_reason": "No Quran surah locked yet; waiting for confirming evidence",
            }], chunk_text)

        if initial_lock_result["status"] == "REJECT":
            # If the next useful chunk disagrees with a previous pending candidate,
            # do not keep stale evidence around indefinitely.
            current_recognition().tracker.clear_pending_initial_match()
            print(
                f"[QURAN_INITIAL_REJECT] surah={selected['surah']} ayah={selected['ayah']} "
                f"score={selected['score']:.2f} overlap={selected.get('overlap_count', 0)} | "
                f"{initial_lock_result['reason']}"
            )
            return ensure_message_diagnostics([{
                "mode": "QURAN",
                "surah": selected["surah"],
                "surah_name": selected.get("surah_name"),
                "ayah": selected["ayah"],
                "text": None,
                "display_text": None,
                "canonical_text": selected.get("display_text"),
                "decision": "INITIAL_MATCH_REJECTED",
                "safety": "DO_NOT_DISPLAY",
                "score": selected.get("score", 0.0),
                "overlap_count": int(selected.get("overlap_count", 0)),
                "safety_reason": initial_lock_result["reason"],
                "tracker_reason": "Tracker remains unlocked",
            }], chunk_text)

        # LOCK: the evidence was explicitly approved by the initial-lock gate.
        safety_result = {
            "decision": "SAFE_TO_DISPLAY",
            "reason": initial_lock_result["reason"],
            "best_score": selected.get("score", 0.0),
        }
        print(
            f"[QURAN_INITIAL_CONFIRM] surah={selected['surah']} ayah={selected['ayah']} "
            f"evidence={initial_lock_result.get('evidence')} | {initial_lock_result['reason']}"
        )
    else:
        safety_result = contextual_safety_gate(
        selected, strict_score=85, context_score=75, resync_score=95, chunk_text=chunk_text
    )

    if cross_confirmed:
        safety_result = {
            "decision": "SAFE_TO_DISPLAY",
            "reason": reason,
            "best_score": selected["score"]
        }

    # If normal post-lock matching rejected only the immediate next ayah, allow
    # one conservative character-level rescue. This does not alter the selected
    # candidate or score; it only upgrades safety when exact+fuzzy evidence and
    # locked sequential context agree.
    if safety_result["decision"] != "SAFE_TO_DISPLAY":
        fuzzy_rescue = evaluate_locked_next_ayah_fuzzy_rescue(chunk_text, selected)
        if fuzzy_rescue.get("accepted"):
            safety_result = {
                "decision": "SAFE_TO_DISPLAY",
                "reason": fuzzy_rescue["reason"],
                "best_score": fuzzy_rescue.get("best_score", selected.get("score", 0.0)),
            }
            print(
                f"[QURAN_FUZZY_FORWARD_RESCUE] surah={selected['surah']} ayah={selected['ayah']} | "
                f"{fuzzy_rescue['reason']}"
            )

    clean_display = clean_display_text_for_recitation(selected["display_text"], chunk_text)

    official_words = split_quran_display_words(clean_display)
    official_word_count = len(official_words)
    is_long_ayah = official_word_count > 10

    previous_surah = current_recognition().tracker.last_surah
    previous_ayah = current_recognition().tracker.last_ayah
    previous_word_end = current_recognition().tracker.last_word_end_index

    display_start = None
    display_end = None

    is_new_forward_ayah = (
        previous_surah is None
        or selected["surah"] != previous_surah
        or (selected["surah"] == previous_surah and previous_ayah is not None and selected["ayah"] > previous_ayah)
    )

    if is_long_ayah:
        matched_phrase, matched_start, matched_end = get_display_phrase_with_span(chunk_text, clean_display, max_words=10)
        if is_new_forward_ayah:
            display_start = 0
            display_end = min(matched_end, len(official_words)) if matched_end is not None else min(10, len(official_words))
            display_phrase = " ".join(official_words[display_start:display_end])
        else:
            display_phrase = matched_phrase
            display_start = matched_start
            display_end = matched_end
    else:
        display_phrase = get_display_phrase(chunk_text, clean_display, max_words=10)
        display_start = 0
        display_end = len(official_words)

    word_catch_up = False
    if (
        safety_result["decision"] == "SAFE_TO_DISPLAY"
        and is_long_ayah
        and previous_surah == selected["surah"]
        and previous_ayah == selected["ayah"]
        and previous_word_end is not None
        and display_start is not None
        and display_end is not None
        and display_start > previous_word_end
        and (display_start - previous_word_end) <= MAX_WORD_CATCH_UP_GAP
        and display_end > previous_word_end
    ):
        catch_up_start = min(previous_word_end, len(official_words))
        catch_up_end = min(display_end, len(official_words))
        if catch_up_end > catch_up_start:
            display_phrase = " ".join(official_words[catch_up_start:catch_up_end])
            word_catch_up = True

    tracker_result = current_recognition().tracker.check_transition(
        selected, safety_result["decision"], display_phrase, evidence_text=chunk_text,
        cross_surah_confirmed=cross_confirmed
    )

    if (
        safety_result["decision"] == "SAFE_TO_DISPLAY"
        and tracker_result["tracker_decision"] == "ACCEPT_FORWARD_GAP_FOR_CATCH_UP"
        and previous_surah is not None and previous_ayah is not None
        and selected["surah"] == previous_surah and selected["ayah"] > previous_ayah + 1
        and (selected["ayah"] - previous_ayah) <= MAX_AYAH_CATCH_UP_GAP
    ):
        catch_up_messages = get_missing_ayahs_for_display(
            surah=selected["surah"], from_ayah=previous_ayah, to_ayah=selected["ayah"]
        )
        if catch_up_messages:
            current_recognition().tracker.last_surah = selected["surah"]
            current_recognition().tracker.last_ayah = selected["ayah"]
            current_recognition().tracker.last_display_text = catch_up_messages[-1]["text"]
            current_recognition().tracker.last_word_end_index = len(selected["display_text"].split())

            for message in catch_up_messages:
                message["score"] = selected["score"]
                message["transcription"] = chunk_text
                message["overlap_count"] = int(selected.get("overlap_count", 0))
                message["safety_reason"] = safety_result.get("reason", "")
                message["tracker_reason"] = tracker_result.get("reason", "")
            return catch_up_messages

    if safety_result["decision"] == "SAFE_TO_DISPLAY" and tracker_result["tracker_decision"] != "KEEP_LAST_CONFIRMED":
        additional_ayahs = find_additional_consecutive_ayahs_in_chunk(
            chunk_text=chunk_text, surah=selected["surah"], selected_ayah=selected["ayah"], max_lookahead=4
        )
        if additional_ayahs:
            final_confirmed_ayah = additional_ayahs[-1]["ayah"]
            first_ayah_to_send = selected["ayah"]
            if previous_surah == selected["surah"] and previous_ayah is not None:
                first_ayah_to_send = max(first_ayah_to_send, previous_ayah + 1)

            multi_ayah_messages = get_missing_ayahs_for_display(
                surah=selected["surah"], from_ayah=first_ayah_to_send - 1, to_ayah=final_confirmed_ayah
            )

            if multi_ayah_messages:
                current_recognition().tracker.last_surah = selected["surah"]
                current_recognition().tracker.last_ayah = final_confirmed_ayah
                current_recognition().tracker.last_display_text = multi_ayah_messages[-1]["text"]
                current_recognition().tracker.last_word_end_index = None

                for message in multi_ayah_messages:
                    message["decision"] = "MULTI_AYAH_CHUNK_DISPLAY"
                    message["score"] = selected["score"]
                    message["transcription"] = chunk_text
                    message["overlap_count"] = int(selected.get("overlap_count", 0))
                    message["safety_reason"] = "Consecutive ayahs confirmed inside one chunk"
                    message["tracker_reason"] = f"Surah {selected['surah']} stayed locked"
                return multi_ayah_messages

    final_safety = "DO_NOT_DISPLAY" if tracker_result["tracker_decision"] == "KEEP_LAST_CONFIRMED" else safety_result["decision"]

    if final_safety == "SAFE_TO_DISPLAY" and is_long_ayah and display_end is not None:
        if previous_surah == selected["surah"] and previous_ayah == selected["ayah"]:
            current_recognition().tracker.last_word_end_index = max(previous_word_end or 0, display_end)
        else:
            current_recognition().tracker.last_word_end_index = display_end

    message = build_quran_json(
        selected, tracker_result["display_text"], final_safety, tracker_result["tracker_decision"],
        canonical_text=clean_display, matched_start_word=display_start, matched_end_word=display_end,
        display_mode="PROGRESSIVE_LONG_AYAH" if is_long_ayah else "FULL_AYAH"
    )

    if word_catch_up and final_safety == "SAFE_TO_DISPLAY":
        message["decision"] = "WORD_CATCH_UP_DISPLAY"

    message["score"] = selected["score"]
    message["transcription"] = chunk_text
    message["overlap_count"] = int(selected.get("overlap_count", 0))
    message["safety_reason"] = safety_result.get("reason", "")
    message["tracker_reason"] = tracker_result.get("reason", "")

    return [message]

def ensure_message_diagnostics(messages, transcription):
    if isinstance(messages, dict):
        messages = [messages]
    if messages is None:
        return []

    for message in messages:
        if not isinstance(message, dict):
            continue
        message.setdefault("score", 0.0)
        message.setdefault("transcription", transcription or "")
        message.setdefault("overlap_count", 0)
        message.setdefault("safety_reason", message.get("decision", ""))
        message.setdefault("tracker_reason", "")

    return messages

# =========================================================
# FastAPI Server Initialization & Endpoints
# =========================================================

app = FastAPI(title="Quran Recognition & Tracking Server", version="wordgap-v3-basmala-acoustic-recovery-v4.1-context-recovery-v2")
app.add_middleware(RequestTimingMiddleware)
model_lock = threading.Lock()

# Ayah-aware prototype: zero-overlap transport, append-only audio between
# verified recitation boundaries. The ASR is still NeMo full-context, not a
# cache-aware/streaming checkpoint. No matching score is an audio timestamp.
from audio_context import (
    AUDIO_CONTEXT_SAMPLE_RATE,
    ENABLE_ADAPTIVE_ROLLING_CONTEXT,
    ASR_COMPUTE_MAX_SECONDS,
    AUDIO_CONTEXT_WARN_SECONDS,
    ROLLING_NORMAL_SECONDS,
    ROLLING_RESCUE_1_SECONDS,
    ROLLING_RESCUE_2_SECONDS,
    ROLLING_RESCUE_3_SECONDS,
    AYAH_BOUNDARY_SILENCE_SECONDS,
    AYAH_BOUNDARY_SILENCE_RMS,
    ENABLE_BASMALA_ACOUSTIC_RECOVERY,
    BASMALA_RECOVERY_MIN_NEW_AUDIO_SECONDS,
    BASMALA_RECOVERY_MAX_ATTEMPTS_PER_EPOCH,
    BASMALA_RECOVERY_MIN_SEGMENT_SECONDS,
    BASMALA_RECOVERY_MAX_SEGMENT_SECONDS,
    BASMALA_EMPTY_MIN_ISLAND_SECONDS,
    BASMALA_EMPTY_MIN_SOURCE_SECONDS,
    BASMALA_EMPTY_MIN_FRESH_ISLAND_SECONDS,
    has_partial_basmala_cue,
    select_recent_speech_island,
    ContinuousAudioContext
)











def azure_fatiha_basmala_recovery(session, state, prayer, transcription):
    """Narrow Azure fallback; never a general Azure-to-Quran text source.

    Reuse the existing exact Fatiha occurrence/word emitter, with honest Azure
    provenance. Retained evidence cannot reopen an established occurrence.
    """
    evidence=getattr(prayer,'azure_fatiha_basmala',None)
    bridge=getattr(prayer,'bridge',None)
    progress=session.word_progress
    # Retained buffer and SDK spans use different origins; compare absolute samples.
    origin=getattr(prayer,'quran_origin',None)
    if origin is None:return []
    base=origin+prayer.evidence.total-len(state.samples)
    if (not evidence or not bridge or evidence['identity']!=bridge.identity
            or evidence['generation']!=prayer.recitation_generation
            or evidence['rakah']!=prayer.machine.rakah or evidence['group']!=prayer.machine.group_index
            or evidence['boundary']!=prayer.recitation_boundary
            or not (prayer.next_occurrence_pending or (prayer.machine.state=='PRAYER_START'
                and progress.surah is None and not progress.last_emitted_offset))
            or prayer.recitation_phase!='EXPECTING_FATIHA'
            or prayer.machine.state not in ('PRAYER_START','STANDING_RECITATION')
            or prayer.rakah_confidence!='SUPPORTED' or prayer.standing_confidence!='SUPPORTED'
            or not prayer.quran_healthy() or getattr(prayer,'transport_gap_pending',False)
            or evidence['start']<=origin+evidence['boundary']
            or not base<=evidence['start']<evidence['end']<=base+len(state.samples)
            or contains_basmala(transcription)):
        return []
    words=normalize_arabic(transcription or '').split()
    if words and progress._expected_fatiha_reference(words) is None and not has_partial_basmala_cue(transcription):
        return []  # Contradictory recitation is not a fresh Fatiha opening.
    progress._require_located_publication=True
    if not progress.begin_prayer_occurrence(evidence['text'],evidence['text'],evidence['boundary']):
        return []
    progress.set_recognition_source('AZURE_FATIHA_BASMALA',evidence['start']-base,evidence['end']-evidence['start'])
    progress._request_recognition_source.update(azure_result_id=evidence['resultId'],
        azure_recognizer_epoch=evidence['identity'][2],source_sample_start=evidence['start'],source_sample_end=evidence['end'])
    messages=progress.process(evidence['text'])
    for message in messages:
        if (message.get('surah'),message.get('ayah'))==(1,1):
            message['evidence']=dict(source='AZURE_CONTINUOUS_ASR',cue='BASMALA',
                resultId=evidence['resultId'],sourceSampleStart=evidence['start'],sourceSampleEnd=evidence['end'],
                audio_context_epoch=evidence['identity'][2],rakah=evidence['rakah'],
                authority='VERIFIED_FATIHA_OPENING_COMPLETE_AZURE_FINAL',
                independent_acoustic_verification=False)
    if any(m.get('safety')=='SAFE_TO_DISPLAY' and (m.get('surah'),m.get('ayah'))==(1,1) for m in messages):
        prayer.next_occurrence_pending=False
    return messages


def attempt_basmala_acoustic_recovery(state, first_transcription, sequence_number):
    """One conditional full-context ASR retry on a speech-isolated WAV.

    Use the same FastConformer checkpoint/decoding as the main request.  No
    prompt, no text auto-complete, no Quran DB guess, and no reset/session
    mutation. Returns (recovered_text, elapsed_seconds, start_seconds,
    duration_seconds). Never emits Quran words itself.
    """
    if not ENABLE_BASMALA_ACOUSTIC_RECOVERY:
        return None
    # The v4 text-only trigger never ran when the PRIMARY decoder returned
    # EMPTY for a clearly spoken basmala. A conservative acoustic fallback is
    # permitted before a surah lock or at a validated fresh rakah opening,
    # and only with a recent substantial speech island (never on RMS alone).
    session=current_recognition()
    progress=session.word_progress
    prayer=session.prayer
    # A validated new rakah may still retain the preceding surah cursor until
    # fresh Quran evidence establishes the new occurrence. Never reset it here.
    fresh_opening = bool(prayer is not None and not session.closed
        and state is session.continuous_audio_context
        and prayer.machine.state == 'PRAYER_START'
        and prayer.recitation_phase == 'EXPECTING_FATIHA'
        and prayer.next_occurrence_pending
        and prayer.standing_confidence == 'SUPPORTED'
        and prayer.rakah_confidence == 'SUPPORTED'
        and prayer.recitation_boundary is not None
        and prayer.quran_audio_floor == prayer.recitation_boundary)
    boundary = prayer.recitation_boundary if fresh_opening else None
    source_base = prayer.evidence.total - len(state.samples) if fresh_opening else 0
    if fresh_opening and not (0 <= source_base <= boundary < prayer.evidence.total):
        return None  # boundary must belong to this retained transport source
    opening_scope = (state.context_epoch, prayer.recitation_generation) if fresh_opening else None
    completed_fatiha=progress._completed_fatiha_opening()
    if progress.surah is not None and not completed_fatiha and not fresh_opening:
        return None
    text_cue = has_partial_basmala_cue(first_transcription)
    # A complete phrase in a widened window can still be source-ambiguous.
    # Reuse the existing bounded independent decode, never authorize it from
    # the expected prayer sequence or the overlapping PRIMARY text alone.
    overlap_cue = bool(completed_fatiha and contains_basmala(first_transcription)
                       and state.inference_window_start_sample <
                       progress._final_anchor['inference_window_end_sample'])
    empty_cue = (not normalize_arabic(first_transcription).strip() and
                 len(state.samples) >= int(BASMALA_EMPTY_MIN_SOURCE_SECONDS *
                                           AUDIO_CONTEXT_SAMPLE_RATE))
    if not text_cue and not empty_cue and not overlap_cue:
        return None
    if state.basmala_recovery_attempts >= BASMALA_RECOVERY_MAX_ATTEMPTS_PER_EPOCH:
        return None
    if (state.last_basmala_recovery_at_sample >= 0 and
            len(state.samples) - state.last_basmala_recovery_at_sample <
            int(BASMALA_RECOVERY_MIN_NEW_AUDIO_SECONDS * AUDIO_CONTEXT_SAMPLE_RATE)):
        return None
    # Do not reuse sound that has already yielded a displayed basmala.
    if (current_recognition().word_progress.last_basmala_epoch == state.context_epoch and
            state.inference_window_start_sample <
            current_recognition().word_progress.last_basmala_window_end_sample):
        return None
    candidate = select_recent_speech_island(state.samples)
    if candidate is None:
        print(f"[BASMALA_RECOVERY_SKIPPED] seq={sequence_number} no_separate_speech_island")
        return None
    segment, start_sample, end_sample = candidate
    if fresh_opening and not (source_base + start_sample > boundary
            and start_sample < end_sample <= len(state.samples)):
        return None  # padded crop must be wholly after the verified opening
    if completed_fatiha and start_sample < progress._final_anchor['inference_window_end_sample']:
        return None
    if empty_cue and not text_cue:
        # Do not retry on a tiny newly detected sound or re-run virtually the
        # same speech island at each 1.10 s transport packet.
        if len(segment) < int(BASMALA_EMPTY_MIN_ISLAND_SECONDS *
                              AUDIO_CONTEXT_SAMPLE_RATE):
            print(f"[BASMALA_RECOVERY_SKIPPED] seq={sequence_number} "
                  "empty_too_short_acoustic_island")
            return None
        prev_end = state.last_basmala_recovery_island_end_sample
        if (prev_end >= 0 and end_sample - prev_end <
                int(BASMALA_EMPTY_MIN_FRESH_ISLAND_SECONDS *
                    AUDIO_CONTEXT_SAMPLE_RATE)):
            print(f"[BASMALA_RECOVERY_SKIPPED] seq={sequence_number} "
                  "empty_old_acoustic_island")
            return None
    state.basmala_recovery_attempts += 1
    state.last_basmala_recovery_island_end_sample = end_sample
    state.last_basmala_recovery_at_sample = len(state.samples)
    start_seconds = start_sample / AUDIO_CONTEXT_SAMPLE_RATE
    duration_seconds = len(segment) / AUDIO_CONTEXT_SAMPLE_RATE
    recovery_path = AUDIO_DIR / f"basmala_rescue_{uuid.uuid4().hex}.wav"
    recovered_text = ""
    started = time.perf_counter()
    try:
        sf.write(str(recovery_path), segment, AUDIO_CONTEXT_SAMPLE_RATE,
                 subtype="PCM_16")
        with torch.inference_mode():
            hypotheses = recognizer_model.transcribe([str(recovery_path)])
        if hypotheses:
            hypothesis = hypotheses[0]
            if isinstance(hypothesis, list) and hypothesis:
                hypothesis = hypothesis[0]
            recovered_text = str(
                hypothesis.text if hasattr(hypothesis, "text") else hypothesis
            ).strip()
    except Exception as exc:
        print(f"[BASMALA_RECOVERY_ERROR] seq={sequence_number} error={exc}")
    finally:
        elapsed = time.perf_counter() - started
        try:
            recovery_path.unlink(missing_ok=True)
        except Exception:
            pass
    if fresh_opening and (session.closed or state is not session.continuous_audio_context
            or opening_scope != (state.context_epoch, prayer.recitation_generation)
            or prayer.machine.state != 'PRAYER_START'
            or not prayer.next_occurrence_pending
            or prayer.recitation_boundary != boundary):
        return None  # late inference cannot cross an occurrence/transport change
    full_phrase = contains_basmala(recovered_text)
    trigger = "PARTIAL_TEXT" if text_cue else "OVERLAPPING_COMPLETE_BASMALA" if overlap_cue else "EMPTY_ISOLATED_SPEECH"
    print(f"[BASMALA_ACOUSTIC_RECOVERY] seq={sequence_number} "
          f"trigger={trigger} "
          f"start={start_seconds:.2f}s duration={duration_seconds:.2f}s "
          f"asr={elapsed:.2f}s full_basmala={full_phrase} "
          f"text={recovered_text!r}")
    return recovered_text, elapsed, start_seconds, duration_seconds


# Optional, explicit canonical-word normalization for a verified local "اذا"
# followed by two exact verse words. Set False for strict acoustic-only output.
ENABLE_CONTEXTUAL_WAIDHA_RECOVERY = True

# Quran-aware canonical captioning: opt-in trial for one-word ASR gaps.
# A later exact anchor can establish the *reference Quran position*, NOT that
# the imam actually pronounced the skipped word. In this project the displayed
# canonical verse is intentional; metadata records the unverified word.
# This remains a trial until skip/repeat/boundary tests pass in Unity.
ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS = True
ENABLE_SINGLE_WORD_CONTEXT_BACKFILL = True

# These mappings are built once, using canonical text from the Quran DB.
# Indices are zero-based, and normalized spellings are used ONLY for matching.
AYAH_WORDS = {}
AYAH_LOOKUP = {}
for _, _ayah_row in quran_df.iterrows():
    _key = (int(_ayah_row["sora"]), int(_ayah_row["aya_no"]))
    _plain = clean_text_for_quran_word_index(_ayah_row["aya_text_emlaey"], *_key)
    _display = clean_text_for_quran_word_index(_ayah_row["aya_text_tashkil"], *_key)
    _canonical = split_quran_display_words(_display)
    _tokens = normalize_arabic(_plain).split()
    if len(_canonical) != len(_tokens):
        # Uthmani / imlaei spellings occasionally tokenize differently.
        # Keep offsets in the canonical display text rather than deleting
        # the verse from the index entirely.
        # Sajdah/pause signs attached to a canonical display word are
        # decorations, not extra lexical tokens. Preserve original display text.
        _tokens = [' '.join(normalize_arabic(part) for part in w.split()
            if any(unicodedata.category(c).startswith('L') for c in part)) for w in _canonical]
        if any(not tok or len(tok.split()) != 1 for tok in _tokens):
            continue
    AYAH_WORDS[_key] = (_tokens, _canonical)
    AYAH_LOOKUP[_key] = str(_ayah_row["sora_name_ar"])


def ayah_matching_blocks(transcription_words, target_words):
    """Exact, ordered token matches. Never infer unspoken gap words."""
    matcher = SequenceMatcher(None, transcription_words, target_words,
                              autojunk=False)
    return [(block.a, block.b, block.size)
            for block in matcher.get_matching_blocks() if block.size]


def ayah_evidence(transcription_words, key, allow_contextual_waw=False):
    """Exact Quran word evidence; narrow contextual ASR clitic recovery.

    Once a surah is locked, NeMo sometimes emits 'اذا النجوم انكدرت'
    while the canonical ayah starts 'واذا النجوم انكدرت'.  If TWO exact
    immediately-following words anchor the ayah, allow index 0 of 'واذا'
    as an explicitly labeled canonical spelling recovery.  This is NOT
    proof that the conjunction was acoustically recognized.  Never apply
    this correction when choosing the first surah or crossing surahs.
    """
    if key not in AYAH_WORDS:
        return None
    verse_words, _ = AYAH_WORDS[key]
    blocks = ayah_matching_blocks(transcription_words, verse_words)
    recovered = set()
    if (allow_contextual_waw and len(verse_words) >= 3 and
            verse_words[0] == "واذا"):
        for i in range(len(transcription_words) - 2):
            if (transcription_words[i] == "اذا" and
                    transcription_words[i + 1:i + 3] == verse_words[1:3]):
                recovered.add(0)
                break
    if not blocks and not recovered:
        return None
    longest = max((size for _, _, size in blocks), default=0)
    matched = {j for _, off, size in blocks for j in range(off, off + size)}
    matched.update(recovered)
    unique = any(len(QURAN_TOKEN_POSITION_INDEX.get(verse_words[j], ())) == 1
                 for j in matched if j not in recovered)
    last_source_index = max((i + size for i, _, size in blocks), default=0)
    return dict(blocks=blocks, longest=longest, matched=matched,
                unique=unique, last_source=last_source_index,
                count=len(matched), recovered=recovered)


class QuranWordProgress:
    """Recognized Quran words, independently of any WAV packet boundary.

    A canonical word is emitted after ordered exact ASR evidence. One missing
    word may be included from the canonical reference ONLY when neighboring
    exact anchors support the location; that word is flagged as unverified.
    Rolling/repeated views never re-emit already displayed canonical offsets.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.surah = None
        self.ayah = None
        self.confirmed = {}  # committed positions; ordinary inferred offsets are tagged separately
        self.last_full_ayah = None
        self.pending_cross_surah = None
        # Native emission is contiguous. Installed exact-resync paths can publish
        # sparse located spans; authorized context is explicitly labelled inferred.
        # Neither path silently treats an omitted prefix as recognized speech.
        self.last_emitted_offset = {}
        self.pending_observed = {}  # (surah, ayah) -> exact indices observed later
        self.contextual_waw_recovered = {}  # explanation, not acoustic certainty
        self.contextual_gap_recovered = {}  # authorized display inference, never acoustic proof
        self.last_context_gap_candidates = []  # reset for each ASR hypothesis
        # Same canonical phrase may occur in different verses (Al-Rahman).
        # Do not recycle one acoustic window as fresh evidence for another.
        self.phrase_acoustic_anchor = {}
        # Independent of the locked surah: standalone basmala is displayable,
        # but must not become evidence that Al-Fatiha has started.
        # A rolling ASR view often hears the SAME utterance in several packets.
        self.last_basmala_epoch = None
        self.last_basmala_window_end_sample = -1

    def _phrase_identity(self, key):
        return tuple(AYAH_WORDS[key][0])

    def _is_fresh_acoustic_evidence(self, key):
        """Conservative duplicate-verse guard, NOT word-level alignment.

        A verse with exactly the same words as an earlier committed verse
        cannot reuse acoustic samples overlapping that earlier confirmation.
        Distinct phrases are unaffected. When no timestamp is known, HOLD.
        """
        phrase = self._phrase_identity(key)
        previous = self.phrase_acoustic_anchor.get(phrase)
        if previous is None or previous[0] == key:
            return True
        _, prior_epoch, prior_window_end = previous
        if prior_epoch != current_recognition().continuous_audio_context.context_epoch:
            return True
        if current_recognition().continuous_audio_context.inference_window_start_sample <= prior_window_end:
            print(f"[REPEATED_PHRASE_HOLD] candidate={key} reused={previous[0]} "
                  f"window_start={current_recognition().continuous_audio_context.inference_window_start_sample} "
                  f"prior_end={prior_window_end}")
            return False
        return True

    def _candidate_keys(self, words):
        keys = set()
        for token in set(words):
            keys.update(QURAN_TOKEN_POSITION_INDEX.get(token, ()))
        return keys & set(AYAH_WORDS)

    def _credible_first(self, ev):
        # Use real exact contiguous words; a fuzzy 100 is NOT enough.
        return ev and ((ev["longest"] >= 3 and ev["unique"])
                       or ev["longest"] >= 4
                       or (ev["unique"] and ev["longest"] >= 2))

    def _find_single_word_opening_fast_path(self, words):
        """Safely lock a unique ONE-word ayah 1 before all of ayah 2 is spoken.

        Initial one-word recognition alone is too fragile (ASR hallucinations).
        Require one globally unique *canonical* opening token immediately
        followed in the SAME ordered ASR transcript by the first exact token of
        its following ayah. Never infer/display that next word here, never use
        fuzzy similarity, and never relax post-lock/cross-surah guards.
        """
        if len(words) < 2:
            return None
        matches = []
        for first_key in self._candidate_keys(words):
            surah, ayah = first_key
            if ayah != 1:
                continue
            next_key = (surah, 2)
            if next_key not in AYAH_WORDS:
                continue
            first_words, _ = AYAH_WORDS[first_key]
            next_words, _ = AYAH_WORDS[next_key]
            if len(first_words) != 1 or not next_words:
                continue
            first_token = first_words[0]
            if QURAN_TOKEN_POSITION_INDEX.get(first_token, set()) != {first_key}:
                continue
            if not any(words[i] == first_token and words[i + 1] == next_words[0]
                       for i in range(len(words) - 1)):
                continue
            matches.append(first_key)

        # Do not choose by database ordering when several positions qualify.
        if len(matches) != 1:
            return None
        selected = matches[0]
        print(f"[WORD_INITIAL_SINGLE_WORD_FAST_LOCK] verse={selected} "
              f"confirmed_by={(selected[0], 2)} "
              "evidence=unique_opening_plus_exact_next_ayah_first_token")
        return selected

    def _find_first(self, words):
        candidates = []
        for key in self._candidate_keys(words):
            ev = ayah_evidence(words, key)
            if not self._credible_first(ev):
                continue
            # Prefer a unique contiguous phrase, not many unrelated words.
            rank = (ev["longest"] * 5 + ev["count"] +
                    (2 if ev["unique"] else 0))
            candidates.append((rank, key, ev))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return self._find_single_word_opening_fast_path(words)
        if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            return None
        return candidates[0][1]

    def _recover_first_short_ayah_before_lock(self, first, words, original):
        """Recover an acoustically observed one-word opening after safe verse-2 lock.

        Never permit one word to select a surah.  We only display the previous
        verse when the secure first lock is already verse 2 and the SAME ASR
        transcript contains that unique verse-1 token directly followed by
        the first two exact verse-2 tokens, in canonical order.  Thus no
        missing Quran words are synthesized and no fuzzy score is used.
        """
        surah, ayah = first
        if ayah != 2:
            return []
        prev_key, next_key = (surah, 1), (surah, 2)
        if prev_key not in AYAH_WORDS or next_key not in AYAH_WORDS:
            return []
        prev_words = AYAH_WORDS[prev_key][0]
        next_words = AYAH_WORDS[next_key][0]
        if len(prev_words) != 1 or len(next_words) < 2:
            return []
        previous_token = prev_words[0]
        # Globally unique Quran token only: no guess from a common word.
        if QURAN_TOKEN_POSITION_INDEX.get(previous_token, set()) != {prev_key}:
            return []
        exact_boundary = [previous_token, next_words[0], next_words[1]]
        if not any(words[i:i+3] == exact_boundary for i in range(len(words) - 2)):
            return []
        ev = ayah_evidence(words, prev_key)
        if ev is None or ev["matched"] != {0}:
            return []
        print(f"[WORD_INITIAL_SHORT_AYAH_RECOVERED] verse={prev_key} "
              f"confirmed_by={next_key} exact_boundary=True")
        return self._emit(prev_key, ev, original, "WORD_INITIAL_SHORT_AYAH_RECOVERED")

    def _allow_local(self, key, ev):
        if ev is None:
            return False
        previous = self.confirmed.get(key, set())
        fresh = ev["matched"] - previous
        if not fresh:
            return False
        # Two consecutive exact words, a globally distinguishing word, or a
        # single NEXT word of a verse that has already been securely locked.
        if ev["longest"] >= 2 or ev["unique"]:
            return True
        return bool(previous and min(fresh) <= max(previous) + 1)

    def _next_ayah_unreused_words(self, words, key):
        """Exclude securely completed PRIOR-verse ASR tail from next-verse evidence.

        Rolling ASR may produce 'هو الله أحد الصمد' after 112:1 is already
        displayed. The first 'الله' belongs to 112:1, NOT fresh evidence
        that 112:2's first 'الله' was spoken. Strip only a contiguous,
        >=2-token canonical tail ENDING the committed previous ayah, and only
        if the next token begins ayah+1 at word 0 or word 1.

        The remaining word(s) still pass normal local matching and the
        one-word context-recovery safety checks; no extra audio/ASR call,
        artificial wait, timestamp guess, or changed network schema.
        """
        if (self.surah is None or key != (self.surah, self.ayah + 1)):
            return words
        old_key = (self.surah, self.ayah)
        if old_key not in AYAH_WORDS or key not in AYAH_WORDS:
            return words
        old_words, _ = AYAH_WORDS[old_key]
        new_words, _ = AYAH_WORDS[key]
        if (len(old_words) < 2 or not new_words or
                self.last_emitted_offset.get(old_key, -1) != len(old_words) - 1):
            return words
        candidate_end = None
        candidate_length = 0
        for end in range(2, len(words)):
            # The FIRST word after the old-verse tail is the proposed new
            # word: no skipping over unrelated ASR tokens.
            if words[end] not in new_words[:2]:
                continue
            for n in range(min(4, len(old_words), end), 1, -1):
                if words[end - n:end] == old_words[-n:]:
                    if candidate_end is None or end > candidate_end or (end == candidate_end and n > candidate_length):
                        candidate_end, candidate_length = end, n
                    break
        if candidate_end is None:
            return words
        # Keep the original ASR text in all messages; trim ONLY the words
        # used as evidence for the next ayah and its one-word recovery.
        print(f"[WORD_PRIOR_VERSE_ASR_TAIL_IGNORED] prior={old_key} "
              f"next={key} prefix_tokens={candidate_end} "
              f"prior_tail_tokens={candidate_length}")
        return words[candidate_end:]

    def _single_missing_word_candidate(self, key, pending, floor, transcript):
        """Recover exactly one missing canonical word using ordered ASR evidence.

        SAME_VIEW: the last observed left word immediately precedes the right
        word in the current hypothesis (existing T03-B behavior).
        PRIOR_COMMITTED_AUDIO: the left word was securely emitted in a PRIOR
        audio update; the new hypothesis begins at the exact next-right word.
        This permits T03-C's standalone 'الصمد' after confirmed 'أحد'.

        A right anchor must be globally unique OR have an exact consecutive
        second-right anchor. No first surah lock, multiword gap, ambiguous
        replay, inferred-left chain, or extra ASR/model inference is allowed.
        This is canonical Quran display, not proof of the imam's utterance.
        """
        if not ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS:
            return None
        expected = floor + 1
        next_offset = expected + 1
        canonical, display = AYAH_WORDS[key]
        if expected >= len(canonical) or next_offset >= len(canonical):
            return None
        if expected in pending or next_offset not in pending:
            return None
        future = [j for j in pending if j > floor]
        if not future or min(future) != next_offset:
            return None
        if floor >= 0:
            # A missing word INSIDE the currently tracked ayah: its preceding
            # word must have been actually matched, not previously inferred.
            if floor in self.contextual_gap_recovered.get(key, set()):
                return None
            left_verse = key
            left_token = canonical[floor]
        else:
            # Missing FIRST word of the immediate following ayah. Its previous
            # ayah must have reached the last word via acoustic evidence.
            if key[0] != self.surah or key[1] != self.ayah + 1:
                return None
            left_verse = (key[0], key[1] - 1)
            if left_verse not in AYAH_WORDS:
                return None
            previous_words, _ = AYAH_WORDS[left_verse]
            if (not previous_words or
                    self.last_emitted_offset.get(left_verse, -1) != len(previous_words) - 1 or
                    len(previous_words) - 1 in self.contextual_gap_recovered.get(left_verse, set())):
                return None
            left_token = previous_words[-1]

        right_token = canonical[next_offset]
        hypothesis_words = normalize_arabic(transcript).split()
        pair_at = next((i for i in range(len(hypothesis_words) - 1)
                        if hypothesis_words[i] == left_token and
                        hypothesis_words[i + 1] == right_token), None)
        # Exact right words in the ASR hypothesis; this is NOT word timing.
        # Single global-unique words are useful anchors; common words need
        # TWO consecutive right anchors in their canonical source order.
        globally_unique = QURAN_TOKEN_POSITION_INDEX.get(right_token, set()) == {key}
        second_at = next_offset + 1
        second_right = (second_at < len(canonical) and second_at in pending and
                        any(hypothesis_words[i:i+2] == [right_token, canonical[second_at]]
                            for i in range(len(hypothesis_words) - 1)))
        if not (globally_unique or second_right):
            return None

        if pair_at is not None:
            evidence_mode = "SAME_ASR_HYPOTHESIS"
        else:
            # There is no left anchor in the current ASR view. Only advance
            # when the right anchor LEADS this hypothesis; preceding unrelated
            # or out-of-order words must never trigger speculative completion.
            if not hypothesis_words or hypothesis_words[0] != right_token:
                return None
            if left_token in hypothesis_words:
                return None
            # No 'right-only' recovery during the SAME audio packet that first
            # committed the left anchor. At least one fresh transport packet
            # must have arrived; no forced waiting or extra model call is added.
            prior_anchor = self.phrase_acoustic_anchor.get(self._phrase_identity(left_verse))
            state = current_recognition().continuous_audio_context
            if prior_anchor is None or prior_anchor[0] != left_verse:
                return None
            # The normal ayah-boundary silence handler may safely reset the
            # audio buffer and increment context_epoch between verses. Keep
            # its verified Quran cursor, so a unique first word after that
            # pause is still fresh context (no extra ASR window needed).
            same_epoch_fresh = (state.context_epoch == prior_anchor[1] and
                                len(state.samples) > prior_anchor[2])
            post_pause_fresh = (state.context_epoch == prior_anchor[1] + 1 and
                                len(state.samples) > 0)
            if not (same_epoch_fresh or post_pause_fresh):
                return None
            evidence_mode = ("PRIOR_VERIFIED_PAUSE" if post_pause_fresh
                             else "PRIOR_COMMITTED_AUDIO")

        return {
            "surah": key[0], "ayah": key[1],
            "missing_word_index": expected,
            "missing_word": display[expected],
            "left_anchor": left_token, "left_anchor_ayah": left_verse[1],
            "right_anchor": right_token,
            "right_anchor_unique": globally_unique,
            "second_right_anchor": bool(second_right),
            "evidence_mode": evidence_mode,
            "observed_in_asr": False,
            "can_prove_spoken": False,
            "gap_kind": "WITHIN_AYAH" if floor >= 0 else "NEXT_AYAH_FIRST_WORD",
            "action": ("CANONICAL_BACKFILL" if ENABLE_SINGLE_WORD_CONTEXT_BACKFILL
                       else "HOLD_FOR_ACOUSTIC_CONFIRMATION"),
        }

    def _recover_final_word_at_boundary(self, next_key, next_ev, transcript):
        """Backfill one missing LAST word only with exact cross-ayah anchors.

        Example: last confirmed word of ayah A, ASR omits A's final word,
        then ASR hears the FIRST TWO words of ayah B consecutively. Display
        only A's one missing canonical word before progressing to B. We never
        infer a whole verse, chain inferred anchors, or reuse a lone right word.
        """
        if not (ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS and
                ENABLE_SINGLE_WORD_CONTEXT_BACKFILL):
            return []
        previous_key = (next_key[0], next_key[1] - 1)
        if previous_key != (self.surah, self.ayah):
            return []
        if previous_key not in AYAH_WORDS or next_key not in AYAH_WORDS:
            return []
        previous_words, previous_display = AYAH_WORDS[previous_key]
        next_words, _ = AYAH_WORDS[next_key]
        if len(previous_words) < 2 or len(next_words) < 2:
            return []
        gap_index = len(previous_words) - 1
        left_index = gap_index - 1
        if self.last_emitted_offset.get(previous_key, -1) != left_index:
            return []
        if (left_index in self.contextual_gap_recovered.get(previous_key, set()) or
                gap_index in self.pending_observed.get(previous_key, set())):
            return []
        if not {0, 1}.issubset(next_ev["matched"]):
            return []
        words = normalize_arabic(transcript).split()
        # No candidate from disconnected words or reused left context alone.
        boundary = [previous_words[left_index], next_words[0], next_words[1]]
        if not any(words[i:i + 3] == boundary for i in range(len(words) - 2)):
            return []
        candidate = {
            "surah": previous_key[0], "ayah": previous_key[1],
            "missing_word_index": gap_index,
            "missing_word": previous_display[gap_index],
            "left_anchor": previous_words[left_index],
            "right_anchor": next_words[0],
            "second_right_anchor": True,
            "gap_kind": "PREVIOUS_AYAH_LAST_WORD",
            "observed_in_asr": False, "can_prove_spoken": False,
            "action": "CANONICAL_BACKFILL",
        }
        self.last_context_gap_candidates.append(candidate)
        print("[QURAN_CONTEXT_GAP_CANDIDATE] " + json.dumps(
            candidate, ensure_ascii=False))
        self.contextual_gap_recovered.setdefault(previous_key, set()).add(gap_index)
        return self._emit(previous_key,
                          {"matched": {gap_index}, "recovered": set()},
                          transcript, "WORD_CONTEXT_GAP_RECOVERED_BOUNDARY")

    def _message_for(self, key, start, stop, full_transcription, decision):
        words, display = AYAH_WORDS[key]
        phrase = " ".join(display[start:stop])
        contextual_waw = 0 in self.contextual_waw_recovered.get(key, set()) and start == 0
        inferred_offsets = sorted(j for j in self.contextual_gap_recovered.get(key, set())
                                  if start <= j < stop)
        return {
            "mode": "QURAN", "surah": key[0], "ayah": key[1],
            "surah_name": AYAH_LOOKUP.get(key),
            "text": phrase, "display_text": phrase,
            "canonical_text": " ".join(display),
            "matched_start_word": start, "matched_end_word": stop,
            "display_mode": "INCREMENTAL_WORDS",
            "decision": decision, "safety": "SAFE_TO_DISPLAY",
            "context_inferred_word_indices": inferred_offsets,
            "has_unverified_context_words": bool(inferred_offsets),
            "caption_basis": ("QURAN_REFERENCE_WITH_CONTEXT_RECOVERY" if inferred_offsets
                              else "EXACT_ASR_CANONICAL_WORDS"),
            # Score is text matching evidence, NOT calibrated ASR confidence.
            "score": 100.0, "overlap_count": stop - start,
            "transcription": full_transcription,
            "safety_reason": (
                "One canonical Quran word filled from ordered ASR context; "
                "correct Quran text, but the inferred word is NOT acoustically verified"
                if inferred_offsets else
                "Contextual canonical conjunction recovery ('اذا' -> 'واذا') "
                "anchored by two following exact words; initial waw not acoustically confirmed"
                if contextual_waw else
                "Contiguous exact canonical words observed in ASR; no skipped positions"
            ),
            "tracker_reason": (
                "In-order Quran reference text; one context-inferred word included"
                if inferred_offsets else
                "In-order output; narrowly recovered initial conjunction"
                if contextual_waw else "Committed only contiguous observed word offsets"
            )
        }

    def _emit(self, key, ev, original_transcript, decision, evidence_transcript=None):
        previous = self.confirmed.setdefault(key, set())
        pending = self.pending_observed.setdefault(key, set())
        floor = self.last_emitted_offset.get(key, -1)
        # Keep evidence even when a word at an earlier position is missing.
        # Do not emit word 1 before word 0 and then permanently lose word 0.
        pending.update(j for j in ev["matched"] if j > floor)
        self.contextual_waw_recovered.setdefault(key, set()).update(
            ev.get("recovered", ()))
        candidate = self._single_missing_word_candidate(
            key, pending, floor,
            original_transcript if evidence_transcript is None else evidence_transcript)
        if candidate is not None:
            self.last_context_gap_candidates.append(candidate)
            print("[QURAN_CONTEXT_GAP_CANDIDATE] " + json.dumps(
                candidate, ensure_ascii=False))
            if ENABLE_SINGLE_WORD_CONTEXT_BACKFILL:
                # Intentional Quran-reference backfill (not evidence of speech).
                # Mark the index for audit, evaluation and receiver diagnostics.
                pending.add(candidate["missing_word_index"])
                self.contextual_gap_recovered.setdefault(key, set()).add(
                    candidate["missing_word_index"])

        new_positions = []
        cursor = floor + 1
        while cursor in pending:
            new_positions.append(cursor)
            cursor += 1
        if not new_positions:
            if pending:
                print(f"[WORD_GAP_HELD] verse={key} "
                      f"awaiting_offset={floor+1} pending_offsets={sorted(pending)}")
            return []

        output = []
        # Emitted indexes are exact ASR observations or explicitly labeled
        # one-word canonical restorations. Never silently synthesize gaps.
        previous.update(new_positions)
        pending.difference_update(new_positions)
        self.last_emitted_offset[key] = new_positions[-1]
        self.phrase_acoustic_anchor[self._phrase_identity(key)] = (
            key, current_recognition().continuous_audio_context.context_epoch,
            len(current_recognition().continuous_audio_context.samples))
        output.append(self._message_for(
            key, new_positions[0], new_positions[-1] + 1,
            original_transcript, decision))
        if len(previous) == len(AYAH_WORDS[key][0]):
            self.last_full_ayah = key
        current_recognition().tracker.last_surah = key[0]
        current_recognition().tracker.last_ayah = key[1]
        current_recognition().tracker.last_word_end_index = new_positions[-1] + 1
        current_recognition().tracker.last_display_text = " ".join(AYAH_WORDS[key][1])
        print(f"[WORD_CONTIGUOUS_EMIT] verse={key} offsets={new_positions}")
        return output

    def _emit_standalone_basmala(self, full_transcription):
        """Display a freshly heard complete basmala; never change Quran lock.

        Word-level alignment is not available. To avoid treating the same
        overlapping acoustic window as a second recitation, only re-emit after
        the NEW inference window no longer overlaps the previous display's
        audio. Genuine rapid repeats may therefore be conservatively held.
        """
        state = current_recognition().continuous_audio_context
        session = current_recognition()
        prayer = session.prayer
        if prayer is not None:
            return self._queue_opening_basmala(full_transcription)
        if (self.last_basmala_epoch == state.context_epoch and
                state.inference_window_start_sample <
                self.last_basmala_window_end_sample):
            print(f"[BASMALA_OVERLAP_HOLD] window_start="
                  f"{state.inference_window_start_sample} "
                  f"prior_end={self.last_basmala_window_end_sample}")
            return []

        self.last_basmala_epoch = state.context_epoch
        self.last_basmala_window_end_sample = len(state.samples)
        canonical = get_basmala_display()
        print("[BASMALA_DISPLAY_CONTEXT] independent phrase; Quran lock unchanged")
        message = {
            "mode": "QURAN", "surah": None, "ayah": None,
            "text": canonical, "display_text": canonical,
            "canonical_text": canonical,
            "matched_start_word": 0, "matched_end_word": 4,
            "display_mode": "FULL_PHRASE", "decision": "BASMALA_DISPLAY",
            "safety": "SAFE_TO_DISPLAY", "score": 100.0,
            "overlap_count": 4, "transcription": full_transcription,
            "safety_reason": "Exact complete basmala phrase in ASR (text match, not ASR confidence)",
            "tracker_reason": "Standalone phrase; preserved Quran surah and word cursor"
        }
        return [message]

    def _basmala_is_verse_content(self, words):
        # Do not split a literal phrase embedded in a Quran ayah. Location is
        # still selected by the unchanged locator, not by this classification.
        norm_basmala=normalize_arabic("بسم الله الرحمن الرحيم").split()
        if not words:return False
        for key in self._candidate_keys(words):
            canonical=AYAH_WORDS[key][0]
            for j in range(len(canonical)-len(words)+1):
                if canonical[j:j+len(words)]!=words:continue
                for i in range(len(canonical)-3):
                    if canonical[i:i+4]!=norm_basmala or i==0:continue
                    contextual=(j<=i-2 and j+len(words)>=i+4)
                    locked=((self.surah,self.ayah)==key and j<=i and
                        j+len(words)>=i+4 and self.last_emitted_offset.get(key,-1)>=j-1)
                    if contextual or locked:return True
        return False

    def process(self, hypothesis):
        # Diagnostic list is per ASR update and must not leak across sessions.
        self.last_context_gap_candidates = []
        original = str(hypothesis or "").strip()
        words = normalize_arabic(original).split()
        if not words:
            return []

        # Recognize the full basmala BEFORE the Quran verse current_recognition().tracker. The
        # phrase may occur alone or together with the next Quran verse.
        # Retain the order of any real Quran words before/after the phrase.
        if (contains_basmala(original) and
                not getattr(self, '_expected_fatiha_basmala', lambda words: False)(words) and
                not self._basmala_is_verse_content(words)):
            for phrase in ("بسم الله الرحمن الرحيم", "بسم الله الرحمان الرحيم"):
                phrase_tokens = normalize_arabic(phrase).split()
                n = len(phrase_tokens)
                for i in range(len(words) - n + 1):
                    if words[i:i+n] == phrase_tokens:
                        before = self.process(" ".join(words[:i])) if i else []
                        basmala = self._emit_standalone_basmala(original)
                        after = self.process(" ".join(words[i+n:])) if i+n < len(words) else []
                        return before + basmala + after

        # A partial tail of a recently displayed basmala is not enough to
        # start Al-Fatiha. The guard ends once the previous acoustic view is
        # no longer part of the current inference window.
        state = current_recognition().continuous_audio_context
        if (self.surah is None and
                self.last_basmala_epoch == state.context_epoch and
                state.inference_window_start_sample <
                self.last_basmala_window_end_sample):
            remainder, is_tail, _ = strip_post_basmala_overlap(original)
            if is_tail:
                if not remainder:
                    print("[BASMALA_TAIL_HOLD] overlapping partial tail, no Quran lock")
                    return []
                # Continue recognizing real Quran words after the old tail.
                return self.process(remainder)

        messages = []
        first_lock_is_short_opening = False
        if self.surah is None:
            first = self._find_first(words)
            if first is None:
                return []
            first_lock_is_short_opening = (first[1] == 1 and
                                           len(AYAH_WORDS[first][0]) == 1)
            self.surah, self.ayah = first
            current_recognition().tracker.last_surah, current_recognition().tracker.last_ayah = first
            print(f"[WORD_LOCK] surah={first[0]} ayah={first[1]}")
            # Initial lock may land on verse 2 when verse 1 has a single word.
            # Recover it only if the SAME decoded audio explicitly contains
            # verse 1 immediately before verse 2 (no speculative catch-up).
            messages.extend(self._recover_first_short_ayah_before_lock(
                first, words, original))

        # Consume all observed words in the current and following verses.
        # This handles an ASR result containing several ayahs together.
        for next_ayah in range(self.ayah, self.ayah + 4):
            key = (self.surah, next_ayah)
            evidence_words = self._next_ayah_unreused_words(words, key)
            ev = ayah_evidence(
                evidence_words, key,
                allow_contextual_waw=(ENABLE_CONTEXTUAL_WAIDHA_RECOVERY and
                                      next_ayah <= self.ayah + 1))
            if not self._allow_local(key, ev):
                continue
            if not self._is_fresh_acoustic_evidence(key):
                continue
            # Do not jump multiple verses unless all intervening verses have
            # independently observed words (NO generated catch-up display).
            if next_ayah > self.ayah + 1:
                if any((self.surah, missing) not in AYAH_WORDS or
                       self.last_emitted_offset.get((self.surah, missing), -1) !=
                       len(AYAH_WORDS[(self.surah, missing)][0]) - 1
                       for missing in range(self.ayah + 1, next_ayah)):
                    # Never pass over a partially displayed intervening ayah.
                    continue
            if next_ayah == self.ayah + 1 and ev["longest"] == 1 and not ev["unique"]:
                continue
            # Never present the next ayah with unfinished text in the previous
            # ayah. Recover its ONE missing last word only when the left + two
            # new right anchors occur consecutively in the very same ASR view.
            if next_ayah == self.ayah + 1:
                prior_key = (self.surah, self.ayah)
                if prior_key in AYAH_WORDS:
                    prior_end = len(AYAH_WORDS[prior_key][0]) - 1
                    if self.last_emitted_offset.get(prior_key, -1) < prior_end:
                        messages.extend(self._recover_final_word_at_boundary(
                            key, ev, original))
                    if self.last_emitted_offset.get(prior_key, -1) < prior_end:
                        print(f"[WORD_FORWARD_HOLD_PREVIOUS_AYAH_UNFINISHED] "
                              f"previous={prior_key} next={key} "
                              f"last_emitted={self.last_emitted_offset.get(prior_key, -1)}")
                        continue
            new_messages = self._emit(
                key, ev, original,
                "WORD_INITIAL_SINGLE_WORD_FAST_LOCK"
                if first_lock_is_short_opening and next_ayah == self.ayah
                else ("WORD_FORWARD" if next_ayah != self.ayah
                      else "WORD_PROGRESS"),
                evidence_transcript=" ".join(evidence_words))
            if new_messages:
                if next_ayah > self.ayah:
                    previous_key = (self.surah, self.ayah)
                    leftover = self.pending_observed.get(previous_key, set())
                    if leftover:
                        print(f"[WORD_GAP_UNRESOLVED_ON_ADVANCE] "
                              f"previous={previous_key} held={sorted(leftover)} "
                              f"(never backfill unseen words)")
                messages.extend(new_messages)
                self.ayah = next_ayah

        # Cross-surah: only a distinguishing, long contiguous exact phrase
        # near the end of the new transcript can initiate a new locked surah.
        # Avoid jumping when the local evidence already advanced this update.
        if not messages:
            options = []
            for key in self._candidate_keys(words[-12:]):
                if key[0] == self.surah:
                    continue
                ev = ayah_evidence(words, key)
                if (ev and ev["longest"] >= 3 and ev["unique"] and
                      ev["last_source"] >= len(words) - 1 and
                      self._is_fresh_acoustic_evidence(key)):
                    options.append((ev["longest"], ev["count"], key, ev))
            options.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if options and (len(options) == 1 or options[0][:2] > options[1][:2]):
                key, ev = options[0][2], options[0][3]
                # A 3-word match must not be outweighed by strong current
                # surah evidence at the same tail of the transcription.
                local_ev = ayah_evidence(words, (self.surah, self.ayah))
                if not (local_ev and local_ev["longest"] >= ev["longest"]
                        and local_ev["last_source"] >= ev["last_source"]):
                    # Starting from the middle of another surah is allowed, but
                    # needs an independent second observation; otherwise one
                    # short phrase can trigger a false cross-surah jump.
                    if key[1] != 1 or key[0] < self.surah:
                        pending = self.pending_cross_surah
                        fresh = (set(words) - pending["tokens"] if pending and
                                 pending["surah"] == key[0] and
                                 abs(key[1]-pending["ayah"]) <= 2 else set())
                        if not (fresh and fresh.intersection(set(AYAH_WORDS[key][0]))):
                            self.pending_cross_surah = {
                                "surah":key[0], "ayah":key[1],
                                "tokens":set(words), "evidence":ev,
                                "transcription":original}
                            return messages
                    previous_pending = self.pending_cross_surah
                    self.pending_cross_surah = None
                    self.surah, self.ayah = key
                    print(f"[WORD_CROSS_SURAH] surah={key[0]} ayah={key[1]}")
                    if (previous_pending and
                            previous_pending["surah"] == key[0] and
                            previous_pending["ayah"] <= key[1]):
                        old_key = (key[0], previous_pending["ayah"])
                        messages.extend(self._emit(
                            old_key, previous_pending["evidence"],
                            previous_pending["transcription"],
                            "WORD_CROSS_SURAH_DELAYED_EVIDENCE"))
                    messages.extend(self._emit(key, ev, original,
                                               "WORD_CROSS_SURAH_CONFIRMED"))
        return messages


INITIAL_LOCK_EVIDENCE_RECOVERY = True  # Enable only for an approved controlled test.
from initial_lock_recovery import install as _install_initial_lock_recovery
from integrated_tracking import install as _install_integrated_tracking
from text_first_tracking import install as _install_text_first_tracking
PRAYER_MARKERS = {(int(r.sora), int(r.aya_no)): len(AYAH_WORDS[(int(r.sora), int(r.aya_no))][0])
                 for r in quran_df.itertuples() if '\u06e9' in str(r.aya_text_tashkil)
                 and (int(r.sora), int(r.aya_no)) in AYAH_WORDS}


def _create_recognition_session():
    session = RecognitionSession(
        SequentialTracker(max_forward_jump=1, resync_score=98), ContinuousAudioContext())
    # Build the installer chain PER SESSION: IntegratedQuranTracker captures an
    # AdaptiveSingleWordRecovery instance (including a mutable cache) in a closure.
    env = {name: globals()[name] for name in (
        'AYAH_LOOKUP', 'AYAH_WORDS', 'QURAN_TOKEN_POSITION_INDEX',
        'ENABLE_SINGLE_WORD_CONTEXT_BACKFILL',
        'ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS', 'QuranWordProgress',
        'get_informative_exact_tokens',
        'ayah_evidence', 'contains_basmala', 'normalize_arabic',
        'strip_post_basmala_overlap')}
    env.update(recognition_session=session, tracker=session.tracker,
               continuous_audio_context=session.continuous_audio_context)
    session.environment = env
    with session.activate():
        cls = (_install_text_first_tracking(env, _install_integrated_tracking(env,
            _install_initial_lock_recovery(env)))
            if INITIAL_LOCK_EVIDENCE_RECOVERY else QuranWordProgress)
        session.word_progress = cls()
    env['word_progress'] = session.word_progress
    return session


recognition_sessions = RecognitionSessions(_create_recognition_session)
# Identifier-free legacy routes retain a separate compatibility context. It is
# never selected as a fallback for a missing/invalid contextual session ID.
legacy_recognition = _create_recognition_session()
# Preserve identifier-free legacy route implementations and their global names.
tracker = legacy_recognition.tracker
continuous_audio_context = legacy_recognition.continuous_audio_context
word_progress = legacy_recognition.word_progress


def current_recognition():
    try:
        return _bound_recognition()
    except RuntimeError:
        # Only identifier-free legacy helpers use this context. Contextual routes
        # validate their explicit session ID before entering any recognition code.
        return legacy_recognition



def _recognition_is_protected(session_id):
    ctx = registry.find(session_id)
    if ctx is None:
        return False
    with ctx.lock:
        registry._expire(ctx)
        return (ctx.state == 'active' or (ctx.state == 'stopped' and
                time.monotonic() < ctx.lease_until and time.time() < ctx.expires_at))


def _cleanup_recognition_sessions():
    registry.cleanup()
    return recognition_sessions.cleanup(_recognition_is_protected)


def audio_context_hold(decision, reason, transcription=""):
    return ensure_message_diagnostics([{
        "mode": "QURAN", "surah": current_recognition().tracker.last_surah,
        "ayah": current_recognition().tracker.last_ayah, "text": None, "display_text": None,
        "decision": decision, "safety": "DO_NOT_DISPLAY",
        "last_confirmed_surah": current_recognition().tracker.last_surah,
        "last_confirmed_ayah": current_recognition().tracker.last_ayah,
        "last_confirmed_text": current_recognition().tracker.last_display_text,
        "safety_reason": reason,
        "tracker_reason": "Existing Quran position preserved"
    }], transcription)

@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running in FULL-CONTEXT WAV POST low-latency mode",
        "asr_mode": "AYAH_AWARE_ADAPTIVE_ROLLING_POST" if ENABLE_ADAPTIVE_ROLLING_CONTEXT else "AYAH_AWARE_WORD_CONTEXT_POST",
        "ayahs_loaded": len(quran_df)
    }

@app.post("/reset-session")
def reset_session(authorization: str = Header(None),
                  x_quran_session: str = Header(None),
                  quran_previous_session_id: str = Form("")):
    previous = quran_previous_session_id if isinstance(quran_previous_session_id, str) else ""
    with model_lock:
        try:
            if previous:
                # Validate recognition proof before touching publication state.
                # Hold this session across retirement, excluding a registration
                # that finishes remote authorization while reset is in progress.
                recognition_sessions.require_reset_proof(previous, x_quran_session)
            with (recognition_sessions.use(previous) if previous else nullcontext()):
                if previous and getattr(recognition_sessions.get(previous), 'session_mode', None) == 'listening':
                    raise SessionError(403, 'Use listening/stop for listening sessions')
                registry.prepare_reset(previous, authorization, x_quran_session, previous or None)
                registry.cleanup()
                recognition_sessions.cleanup(
                    lambda sid: sid == previous or _recognition_is_protected(sid))
                session = recognition_sessions.create(replace_id=previous or None)
                session.capability = registry.create_audio(session.session_id)
                if not previous:
                    # Compatibility only: an identifier-free legacy reset never
                    # touches any existing identified recognition session.
                    with legacy_recognition.lock, legacy_recognition.activate():
                        legacy_recognition.tracker.reset()
                        legacy_recognition.continuous_audio_context.reset()
                        legacy_recognition.word_progress.reset()
                return {
                    "success": True,
                    "session_id": session.session_id,
                    "publishing_token": session.capability,
                    "message": "Quran tracker and audio buffer reset successfully"
                }
        except (SessionError, RecognitionSessionError) as exc:
            return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


# Listening sessions intentionally have NO publishing claim in broadcast_sessions.
# The same checkpoint, matching pipeline and prayer runtime are reused.
@app.post("/listening/start")
def listening_start():
    # Private microphone listening is not an Imam broadcast and requires NO
    # schedule, mosque, prayer name, or prayer structure. The OPEN_ENDED
    # machine tracks *observed* prayer cues, never invented rakah totals.
    if not ENABLE_PRAYER_STATE or not ENABLE_LISTENING_AZURE:
        return JSONResponse(status_code=503, content={"success": False, "error": "Listening Azure not enabled"})
    context = Context(mode='LISTENING', prayer_name='UNSPECIFIED', groups=(),
                      digest='LISTENING_UNSCHEDULED_V1', dua_policy='DISABLED',
                      tilawah_policy='DISABLED', fallback=False,
                      broadcast_intent='LOCAL', structure_mode='OPEN_ENDED')
    try:
        with model_lock:
            _cleanup_recognition_sessions()
            session = recognition_sessions.create()
            session.capability = secrets.token_hex(32)
            session.session_mode = 'listening'
            session.prayer = PrayerRuntime(context)
            try:
                azure = ListeningAzure(session.session_id, session.capability,
                                      session.continuous_audio_context.context_epoch)
                azure.start()
                session.listening_azure = azure
            except Exception:
                recognition_sessions.retire(session.session_id)
                return JSONResponse(status_code=503, content={"success": False,
                    "error": "Unable to start listening Azure; check cloud configuration"})
            return dict(success=True, session_id=session.session_id,
                        listening_token=session.capability,
                        context_digest=context.digest,
                        prayer_state=session.prayer.machine.state,
                        delivery='LISTENING_LOCAL_ONLY')
    except ContextError as exc:
        return JSONResponse(status_code=422, content={"success": False, "error": str(exc)})
    except RecognitionSessionError as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


@app.post("/listening/stop")
def listening_stop(session_id: str = Form(...), x_quran_session: str = Header(None)):
    try:
        with model_lock:
            with recognition_sessions.use(session_id) as session:
                if getattr(session, 'session_mode', None) != 'listening':
                    return JSONResponse(status_code=403, content={"success": False, "error": "Not a listening session"})
                recognition_sessions.require_reset_proof(session_id, x_quran_session)
                azure = getattr(session, 'listening_azure', None)
                if azure is not None:
                    try:
                        azure.close()
                    except Exception:
                        pass  # Session will still be retired; never re-enable callbacks.
            recognition_sessions.retire(session_id)
        return dict(success=True, session_id=session_id, stopped=True)
    except RecognitionSessionError as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


@app.post("/register-broadcast")
def register_broadcast(session_id: str = Form(...), selected_mosque_id: str = Form(...),
                       broadcast_session_id: str = Form(...), authorization: str = Header(None),
                       x_quran_session: str = Header(None)):
    """Register the exact authenticated active broadcast for an existing audio ID.
    
    Database activation alone is insufficient. Publisher authorization verifies
    the token, association, active row and reset-issued session proof; sanitized
    failures retain their HTTP status without exposing upstream response bodies."""
    try:
        session = recognition_sessions.get(session_id)
        if getattr(session, 'session_mode', None) == 'listening':
            raise SessionError(403, 'Listening sessions cannot register a broadcast')
        return publisher.register(session_id, session_id, authorization,
                                  selected_mosque_id, broadcast_session_id, x_quran_session,
                                  admission_guard=lambda: recognition_sessions.use(session_id))
    except (PublicationError, SessionError, RecognitionSessionError) as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


@app.get('/prayer-state-capabilities')
def prayer_state_capabilities():
    return dict(releaseId='unified-server-rc1-staging-20261027',
                candidateRevision='prayer-audio-context-20261029-06',
                stabilizationRevision='worshipper-display-integration-20261103-08',
                versionName='Unified Server — RC1',
                referenceRevision='a5d82009d7e462cb8d68c5e3e3fa5b0075f3e24c',
                enabled=ENABLE_PRAYER_STATE,
                contextRequiredForAdmittedAudio=ENABLE_PRAYER_STATE,
                prayerContextPolicy='REQUIRED' if ENABLE_PRAYER_STATE else PRAYER_CONTEXT_POLICY,
                configuredPrayerContextPolicy=PRAYER_CONTEXT_POLICY,
                quranTrackingPolicy='CONFIRMED_RAKAH_ONLY',
                modes=['PRAYER', 'TEST'], broadcastIntents=['LIVE', 'TEST'],
                prayerStructureRequired=True, supportedTilawahMarkers=[list(k) for k in PRAYER_MARKERS],
                movementPolicy='CONSERVATIVE_RAW_ASR_SPEECH_ISLANDS',
                realMovementAudioAcceptance='OFFLINE_REAL_AUDIO_PASSED_LIVE_PENDING',
                liveUnityEndToEndValidated=False,
                nativeQuotationFalsePositiveValidation='PENDING',
                utteranceRetryPolicy=dict(
                    policyId='C06_500_1000_EMPTY_OR_PARTIAL',
                    initialPreRollMs=80, initialPostRollMs=250,
                    retryPreRollMs=500, retryPostRollMs=1000,
                    maxRetriesPerIsland=1, maxUtteranceDecodesPerUpload=1,
                    emptyNormalizedResultRetryEligible=True,
                    fullStandalonePhraseRequired=True,
                    realPostRollRequired=True,
                    boundaryCaps=['RETAINED_PCM', 'COMMITTED_SOURCE_END',
                                  'PREVIOUS_ISLAND_END', 'NEXT_ISLAND_START']),
                duaTranscriptionSupported=False)


@app.post('/initialize-prayer-context')
def initialize_prayer_context(session_id: str = Form(...), broadcast_session_id: str = Form(...),
                             context_json: str = Form(...), authorization: str = Header(None),
                             x_quran_session: str = Header(None)):
    """Bind validated immutable prayer structure before admitting the first audio.
    
    The exact active publication owner is mandatory. Repeated identical context
    is accepted; changing structure requires a new audio lifecycle. Scheduling
    provenance is not a substitute for authentication or publication ownership."""
    try:
        if not ENABLE_PRAYER_STATE:
            raise ContextError('Prayer State feature disabled')
        lengths = {int(s): int(rows.aya_no.max()) for s, rows in quran_df.groupby('sora')}
        context = parse_context(context_json, lengths)
        with model_lock, recognition_sessions.use(session_id) as session:
            ctx = registry.access(session_id, authorization, x_quran_session, renew=False)
            if ctx is None:
                raise SessionError(409, 'Register the exact broadcast before context initialization')
            with ctx.lock:
                registry._expire(ctx)
                if ctx.state != 'active' or ctx.broadcast_id != broadcast_session_id:
                    raise SessionError(409, 'Broadcast is inactive or identity mismatched')
                if PRAYER_TEST_MOSQUE_IDS and ctx.mosque_id not in PRAYER_TEST_MOSQUE_IDS:
                    raise SessionError(403, 'Prayer State opt-in unavailable for this mosque')
                if session.prayer is not None:
                    if session.prayer.context.digest != context.digest:
                        raise SessionError(409, 'Context immutable; restart audio session to change it')
                elif session.continuous_audio_context.next_sequence != 1:
                    raise SessionError(409, 'Initialize context before first audio')
                else:
                    session.prayer = (AzurePrayerRuntime if AZURE_PRAYER_ENABLED else PrayerRuntime)(context)
                    if AZURE_PRAYER_ENABLED:
                        session.azure_owner = ctx  # Existing verified ownership; never client ASR text.
                return dict(success=True, session_id=session_id, broadcast_id=ctx.broadcast_id,
                            context_digest=context.digest, mode=context.mode,
                            broadcast_intent=context.broadcast_intent, execution_mode='PRAYER',
                            schedule_fallback=context.fallback,
                            structureMode=context.structure_mode,
                            group_count=None if context.open_ended else len(context.groups),
                            prayer_state_active=True, opening_takbir_required=True,
                            prayer_state=session.prayer.machine.state,
                            quran_tracker_active=session.prayer.machine.quran_allowed(),
                            quran_tracking_policy='CONFIRMED_RAKAH_ONLY')
    except ContextError as exc:
        return JSONResponse(status_code=422, content=dict(success=False, error=str(exc)))
    except (SessionError, RecognitionSessionError) as exc:
        return JSONResponse(status_code=exc.status, content=dict(success=False, error=str(exc)))


@app.post("/stop-broadcast-publication")
def stop_broadcast_publication(session_id: str = Form(...), authorization: str = Header(None),
                               x_quran_session: str = Header(None), broadcast_session_id: str = Form(None)):
    try:
        ctx = registry.stop(session_id, authorization, x_quran_session, broadcast_session_id)
        return {"success": True, "session_id": ctx.audio_id,
                "broadcast_id": ctx.broadcast_id, "status": ctx.state}
    except SessionError as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


@app.post("/heartbeat-broadcast-publication")
def heartbeat_broadcast_publication(session_id: str = Form(...), broadcast_session_id: str = Form(...),
                                    authorization: str = Header(None), x_quran_session: str = Header(None)):
    try:
        ctx = registry.heartbeat(session_id, broadcast_session_id, authorization, x_quran_session)
        return {"success": True, "session_id": ctx.audio_id, "broadcast_id": ctx.broadcast_id,
                "status": ctx.state, "lease_seconds": registry.LEASE_SECONDS}
    except SessionError as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})

# 🌟 1. WebSocket Real-time Streaming Endpoint 🌟
@app.websocket("/ws-stream")
async def websocket_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected to WebSocket Audio Stream!")

    try:
        while True:
            # استقبال بايتات الصوت الخام مباشرة من Unity
            data = await websocket.receive_bytes()
            if not data or len(data) == 0:
                continue

            # تحويل البيانات الخام إلى Numpy Array
            audio_signal = np.frombuffer(data, dtype=np.float32).copy()
            
            # حساب شدة الصوت لتجاوز الصمت
            rms = float(np.sqrt(np.mean(np.square(audio_signal))))
            if rms < SILENCE_RMS_THRESHOLD:
                await websocket.send_json({
                    "success": True,
                    "audio_rms": round(rms, 6),
                    "transcription": "",
                    "result": {
                        "mode": "QURAN", "decision": "SILENCE_OR_LOW_AUDIO", "safety": "DO_NOT_DISPLAY"
                    }
                })
                continue

            # معالجة الشريحة الصوتية بأمان مباشر واستخراج النص المكتوب
            with model_lock, torch.no_grad():
                try:
                    temp_chunk_file = AUDIO_DIR / f"stream_{uuid.uuid4().hex}.wav"
                    sf.write(str(temp_chunk_file), audio_signal, 16000)

                    transcriptions = recognizer_model.transcribe([str(temp_chunk_file)])
                    
                    if temp_chunk_file.exists():
                        os.remove(temp_chunk_file)

                    # تفكيك نتيجة التفريغ بدقة بغض النظر عن نوع الكائن المرجع
                    if transcriptions and len(transcriptions) > 0:
                        raw_res = transcriptions[0]
                        if isinstance(raw_res, list) and len(raw_res) > 0:
                            raw_res = raw_res[0]
                        
                        if hasattr(raw_res, 'text'):
                            transcription = str(raw_res.text).strip()
                        else:
                            transcription = str(raw_res).strip()
                    else:
                        transcription = ""

                except Exception as stream_err:
                    print(f"Error during stream step: {stream_err}")
                    transcription = ""

            # مطابقة النص الناتج مع القرآن وتطبيق قوانين الأمان والتتبع
            if not transcription:
                messages = [{
                    "mode": "QURAN", "surah": None, "ayah": None, "text": None,
                    "decision": "SILENCE_OR_LOW_AUDIO", "safety": "DO_NOT_DISPLAY"
                }]
            else:
                messages = process_chunk_text(transcription)

            messages = ensure_message_diagnostics(messages, transcription)
            result = messages[-1] if messages else None

            # إرجاع JSON النتيجة إلى Unity عبر القناة المفتوحة فوراً
            await websocket.send_json({
                "success": True,
                "audio_rms": round(rms, 6),
                "transcription": transcription,
                "result": result,
                "messages": messages
            })

    except WebSocketDisconnect:
        print("Client disconnected from WebSocket Stream.")
    except Exception as e:
        print(f"WebSocket processing error: {e}")
        await websocket.close()

# 🌟 2. HTTP POST Upload Endpoint (القديم لتأكيد الخدمة والنسخ الاحتياطي) 🌟
def transcribe_quran_audio_offline(audio_path):
    """Transcribe one complete clip without changing the checkpoint's native mode.

    Unity already sends 16 kHz mono PCM WAV. Use that file directly whenever
    possible and invoke ffmpeg only as a compatibility fallback.
    Returns: (text, rms, low_rms, preprocessing_mode, duration_seconds)
    """
    audio_path = Path(audio_path)
    transcribe_path = audio_path
    fallback_wav = Path(str(audio_path) + "_fixed.wav")
    preprocessing_mode = "DIRECT_16K_MONO_WAV"

    try:
        data, samplerate = sf.read(str(audio_path), dtype="float32", always_2d=False)
        channels = 1 if getattr(data, "ndim", 1) == 1 else int(data.shape[1])

        if samplerate != 16000 or channels != 1:
            import subprocess
            subprocess.run([
                "ffmpeg", "-y", "-i", str(audio_path),
                "-ar", "16000", "-ac", "1", "-f", "wav", str(fallback_wav)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data, samplerate = sf.read(str(fallback_wav), dtype="float32", always_2d=False)
            transcribe_path = fallback_wav
            preprocessing_mode = "FFMPEG_FALLBACK"
    except Exception as e:
        raise ValueError(f"Could not process audio format: {e}")

    if getattr(data, "ndim", 1) > 1:
        data = np.mean(data, axis=1)

    duration_seconds = float(len(data)) / float(samplerate) if samplerate else 0.0
    rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) else 0.0
    low_rms = rms < SILENCE_RMS_THRESHOLD
    if low_rms:
        return "", rms, True, preprocessing_mode, duration_seconds

    with torch.inference_mode():
        transcriptions = recognizer_model.transcribe([str(transcribe_path)])

    text = ""
    if transcriptions and len(transcriptions) > 0:
        res = transcriptions[0]
        text = res.text if hasattr(res, "text") else str(res)

    return text.strip(), rms, False, preprocessing_mode, duration_seconds



@app.post("/listening/audio")
@app.post("/upload-audio-context")
async def upload_audio_context(
    request: Request,
    audio: UploadFile = File(...),
    session_id: str = Form(...),
    sequence_number: int = Form(...),
    authorization: str = Header(None),
    selected_mosque_id: str = Form(""),
    request_server_publication: bool = Form(False),
    publish_quran: bool = Form(True),
    x_quran_session: str = Header(None),
):
    """Append each NEW audio frame once; transcribe the server-side context.

    This endpoint must receive 16kHz mono PCM WAV clips with ZERO transport
    overlap and strictly increasing sequence numbers. It leaves /upload-audio
    unchanged for controlled diagnostic uploads.
    """
    start = time.perf_counter()
    payload = await audio.read()
    if not payload:
        return JSONResponse(status_code=400, content={"success": False, "error": "Empty WAV"})

    try:
        samples, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"success": False, "error": f"Invalid WAV: {exc}"})
    if sample_rate != AUDIO_CONTEXT_SAMPLE_RATE or samples.ndim != 1:
        return JSONResponse(status_code=400, content={
            "success": False,
            "error": "Continuous endpoint expects 16kHz mono PCM WAV; no resampling or overlap"
        })
    if samples.size == 0:
        return JSONResponse(status_code=400, content={"success": False, "error": "No audio samples"})
    # The Unity queue is sequential; holding model_lock serializes matching and
    # prevents reset-session from racing with a transcription.
    listening_route = request.url.path == '/listening/audio'
    try:
        with model_lock, recognition_sessions.use(session_id):
            session = current_recognition()
            listening_session = getattr(session, 'session_mode', None) == 'listening'
            if listening_route != listening_session:
                return JSONResponse(status_code=403, content={"success": False, "error": "Wrong audio endpoint for session"})
            if listening_route:
                try:
                    recognition_sessions.require_reset_proof(session_id, x_quran_session)
                except RecognitionSessionError as exc:
                    return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})
            state = session.continuous_audio_context
            if session_id != state.session_id:
                return JSONResponse(status_code=409, content={
                    "success": False,
                    "error": "Stale audio session_id: reset and start a new broadcast"
                })
            if not listening_route:
                try:
                    registry.guard_audio(session_id, authorization, x_quran_session,
                                         mosque=selected_mosque_id or None)
                except SessionError as exc:
                    return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})
            if ENABLE_PRAYER_STATE and current_recognition().prayer is None:
                return JSONResponse(status_code=409, content={"success": False,
                    "error": "Initialize Prayer Context before admitted broadcast audio"})
            # Idempotency: a retry must not append duplicate audio or repeat Quran
            # transitions. Return the previous successful JSON for the same sequence.
            if (sequence_number == state.next_sequence - 1
                    and state.last_sequence_response is not None):
                return state.last_sequence_response
            if sequence_number != state.next_sequence:
                return JSONResponse(status_code=409, content={
                    "success": False,
                    "error": f"Expected sequence {state.next_sequence}, received {sequence_number}"
                })
            # LISTENING ADMISSION: never advance the Quran sequence or append its
            # PCM before the Azure ingress has accepted this exact packet. A failed
            # Azure stream is terminal for this listening session: the user must
            # start a fresh session rather than replaying potentially admitted PCM.
            listening_azure_events = []
            listening_azure_cues = []
            listening_azure_speech = []
            if listening_route:
                azure = getattr(session, 'listening_azure', None)
                if azure is None or azure.key.epoch != state.context_epoch:
                    return JSONResponse(status_code=503, content={"success": False,
                        "error": "Listening Azure unavailable; start a new listening session"})
                pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype('<i2').tobytes()
                try:
                    azure.feed_pcm(pcm)
                    listening_azure_cues, listening_azure_speech = azure.collect()
                except Exception:
                    # The SDK may have accepted partial PCM. Retire rather than
                    # retrying the same sequence with an ambiguous source clock.
                    try:
                        azure.close()
                    except Exception:
                        pass
                    recognition_sessions.retire(session_id)
                    return JSONResponse(status_code=503, content={"success": False,
                        "error": "Listening audio stream failed; start a new listening session"})
            azure_request_guard = (QuranRequestGuard(current_recognition(), current_recognition().prayer)
                if getattr(current_recognition().prayer, "external_azure", False) else None)
            try:
                # A failed new request must not make its retry return the PRIOR
                # sequence's cached JSON. Processing is serialized by model_lock.
                state.last_sequence_response = None
                state.next_sequence += 1
                complete_context = state.append(samples)
                new_rms = float(np.sqrt(np.mean(np.square(samples))))
                context_seconds = len(complete_context) / AUDIO_CONTEXT_SAMPLE_RATE
                # Always initialize per-request metadata. Silent requests do not call ASR.
                state.inference_window_start_sample = 0
                state.inference_window_length_samples = 0
                state.inference_window_mode = "SILENCE_SKIPPED"
                state.truncated_inference = False
                inference_seconds = 0.0
                primary_inference_seconds = 0.0
                recovery_inference_seconds = 0.0
                recovery_used = False
                recovery_trigger = None
                recovery_window_start_seconds = None
                recovery_window_seconds = None
                primary_transcription = ""
                transcription = ""
                decision = ""
                asr_error = None
    
                # Every incoming packet is already appended, including SILENCE and
                # audio for which FastConformer previously returned EMPTY.
                # We may skip a *silent-only inference*, but never drop that audio.
                azure_nonrecitation = bool(listening_route and not (
                    session.prayer.machine.quran_allowed() or
                    session.prayer.machine.state in ('OFFLINE', 'ALIGNING_ROWS', 'GROUP_COMPLETE')))
                inference_prayer = current_recognition().prayer if ENABLE_PRAYER_STATE else None
                if getattr(inference_prayer, "external_azure", False):
                    with inference_prayer.state_lock:
                        azure_nonrecitation = not inference_prayer.quran_check_allowed()
                if azure_nonrecitation:
                    # PCM was appended above. Azure keeps listening independently;
                    # the next eligible request uses the existing confirmed floor.
                    # Do not reset or overwrite Quran progress.
                    state.inference_window_mode = "PRAYER_NON_RECITATION_SKIPPED"
                    messages = audio_context_hold(
                        "PRAYER_QURAN_TRACKING_GATED", "Non-recitation PCM stored; Quran state preserved")
                    decision = "PRAYER_QURAN_TRACKING_GATED"
                elif new_rms < SILENCE_RMS_THRESHOLD:
                    messages = audio_context_hold(
                        "AUDIO_CONTEXT_SILENCE", "Silent packet stored; Quran state preserved")
                    decision = "AUDIO_CONTEXT_SILENCE"
                else:
                    temp_path = AUDIO_DIR / f"context_{uuid.uuid4().hex}.wav"
                    try:
                        inference_audio = state.inference_audio()
                        scope = current_recognition().prayer if ENABLE_PRAYER_STATE else None
                        if scope is not None and scope.quran_check_floor() is not None:
                            absolute_base = scope.evidence.total + len(samples) - len(state.samples)
                            scoped_start = max(state.inference_window_start_sample,
                                scope.quran_check_floor() - absolute_base)
                            scoped_start = min(len(state.samples), max(0, scoped_start))
                            state.inference_window_start_sample = scoped_start
                            state.inference_window_length_samples = len(state.samples)-scoped_start
                            inference_audio = state.samples[scoped_start:]
                        if state.truncated_inference:
                            print(f"[ROLLING_ASR_WINDOW] seq={sequence_number} "
                                  f"mode={state.inference_window_mode} "
                                  f"start={state.inference_window_start_sample / AUDIO_CONTEXT_SAMPLE_RATE:.2f}s "
                                  f"duration={len(inference_audio) / AUDIO_CONTEXT_SAMPLE_RATE:.2f}s "
                                  f"retained_source={context_seconds:.2f}s")
                        sf.write(str(temp_path), inference_audio, AUDIO_CONTEXT_SAMPLE_RATE,
                                 subtype="PCM_16")
                        asr_start = time.perf_counter()
                        with torch.inference_mode():
                            hypotheses = recognizer_model.transcribe([str(temp_path)])
                        inference_seconds = time.perf_counter() - asr_start
                        if hypotheses:
                            hypothesis = hypotheses[0]
                            if isinstance(hypothesis, list) and hypothesis:
                                hypothesis = hypothesis[0]
                            transcription = str(
                                hypothesis.text if hasattr(hypothesis, "text") else hypothesis
                            ).strip()
                    except Exception as exception:
                        asr_error = str(exception)
                        print(f"[AYAH_CONTEXT_ASR_ERROR] seq={sequence_number}: {asr_error}")
                    finally:
                        try:
                            temp_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                # Do not change the normal ASR window or Quran word current_recognition().tracker.
                # Only a strong *partial* basmala cue before the initial Quran lock
                # activates an optional retry on the last isolated speech island.
                primary_transcription = transcription
                primary_inference_seconds = inference_seconds
                # Authoritative prayer evidence runs BEFORE any Quran search/cursor.
                # Compute absolute window bounds BEFORE an original boundary commit.
                prayer_runtime = current_recognition().prayer if ENABLE_PRAYER_STATE else None
                prayer_events = list(listening_azure_events)
                prayer_owner_active = False
                fresh_prayer_query = None
                if prayer_runtime is not None:
                    absolute_base = prayer_runtime.evidence.total + len(samples) - len(state.samples)
                    prayer_owner = registry.find(session_id)
                    # Listening uses its own validated session capability, never
                    # a forged imam publication registration.
                    with prayer_owner.lock if prayer_owner is not None else nullcontext():
                        if prayer_owner is not None:
                            registry._expire(prayer_owner)
                        if listening_route or (prayer_owner is not None and prayer_owner.state == 'active'):
                            prayer_owner_active = True
                            fresh_prayer_query = prayer_runtime.fresh_rakah_query(primary_transcription,
                                samples,max(0,absolute_base+state.inference_window_start_sample))
                            if getattr(prayer_runtime,'external_azure',False):
                                with prayer_runtime.state_lock:
                                    recovered_query=prayer_runtime.try_recover_standing(current_recognition(),primary_transcription,
                                        prayer_runtime.quran_origin+max(0,absolute_base+state.inference_window_start_sample),
                                        prayer_runtime.quran_origin+prayer_runtime.evidence.total+len(samples)) if prayer_runtime.quran_origin is not None else None
                                    if recovered_query:fresh_prayer_query=recovered_query
                            isolated = None
                            request = None if listening_route or getattr(prayer_runtime, 'external_azure', False) else prayer_runtime.utterance.request(prayer_runtime.evidence,
                                primary_transcription, samples,
                                max(0, absolute_base + state.inference_window_start_sample), proactive=True,
                                state=prayer_runtime.machine.state)
                            if request is not None:
                                clip, provenance = request
                                isolated_path = AUDIO_DIR / f"prayer_island_{uuid.uuid4().hex}.wav"
                                isolated_started = time.perf_counter()
                                try:
                                    if provenance.get('primaryReuse'):
                                        text = primary_transcription
                                    else:
                                        sf.write(str(isolated_path), clip, AUDIO_CONTEXT_SAMPLE_RATE,
                                                 subtype='PCM_16')
                                        with torch.inference_mode():
                                            output = recognizer_model.transcribe([str(isolated_path)])
                                        value = output[0] if output else ''
                                        if isinstance(value, list):
                                            value = value[0] if value else ''
                                        text = str(value.text if hasattr(value, 'text') else value).strip()
                                    isolated = dict(text=text, evidence=provenance)
                                    prayer_runtime.utterance.last['text'] = text
                                except Exception as exception:
                                    prayer_runtime.utterance.last.update(decision='ISOLATED_ASR_ERROR',
                                        error=type(exception).__name__)
                                finally:
                                    prayer_runtime.utterance.last['inferenceSeconds'] = time.perf_counter()-isolated_started
                                    isolated_path.unlink(missing_ok=True)
                            prayer_events += prayer_runtime.observe(current_recognition(), primary_transcription,
                                samples, max(0, absolute_base + state.inference_window_start_sample),
                                prayer_runtime.evidence.total + len(samples),
                                isolated=isolated)
                        else:
                            prayer_runtime.last_diagnostic = 'BROADCAST_NOT_ACTIVE'
                            prayer_runtime.last_evidence = []
    
                if listening_route and prayer_runtime is not None:
                    # PrayerRuntime.observe() has now admitted the PCM source.
                    # Apply trusted, source-bounded Azure finals once, after that.
                    if listening_azure_cues:
                        prayer_events.extend(prayer_runtime.apply_cues(
                            session, listening_azure_cues,
                            max(0, prayer_runtime.evidence.total - len(samples))))
                    for evidence in listening_azure_speech:
                        packet = prayer_runtime.general_speech_segment(session, evidence)
                        if packet is not None:
                            prayer_events.append(packet)

                azure_selection_revision = getattr(prayer_runtime, "revision", None)
                azure_transaction = (QuranTransaction(current_recognition(), prayer_runtime)
                    if getattr(prayer_runtime, "external_azure", False) else None)
                # An unscheduled listener can recite outside prayer; inside prayer,
                # retain the established post-Takbir evidence and floor checks.
                standalone_listening_quran = (listening_route and prayer_runtime is not None
                    and prayer_runtime.machine.state in ('OFFLINE', 'ALIGNING_ROWS', 'GROUP_COMPLETE'))
                quran_tracking_allowed = (standalone_listening_quran or prayer_runtime is None or (
                    prayer_owner_active and prayer_runtime.machine.quran_allowed()
                    and (not getattr(prayer_runtime, "external_azure", False) or prayer_runtime.quran_healthy())
                    and prayer_runtime.quran_audio_floor is not None
                    and absolute_base + state.inference_window_start_sample >= prayer_runtime.quran_audio_floor))
    
                azure_basmala_messages = []
                if asr_error is None and quran_tracking_allowed and new_rms >= SILENCE_RMS_THRESHOLD:
                    rescue = attempt_basmala_acoustic_recovery(
                        state, primary_transcription, sequence_number)
                    if rescue is not None:
                        recovery_trigger = ("PARTIAL_TEXT" if has_partial_basmala_cue(primary_transcription)
                                            else "OVERLAPPING_COMPLETE_BASMALA" if contains_basmala(primary_transcription)
                                            else "EMPTY_ISOLATED_SPEECH")
                        recovered, recovery_inference_seconds, recovery_start, recovery_duration = rescue
                        inference_seconds += recovery_inference_seconds
                        recovery_window_start_seconds = round(recovery_start, 3)
                        recovery_window_seconds = round(recovery_duration, 3)
                        if contains_basmala(recovered):
                            # The secondary ASR itself must contain ALL four words.
                            # Actual display still passes the existing v3 current_recognition().tracker.
                            transcription = recovered
                            recovery_used = True
                            if prayer_runtime is not None and prayer_runtime.next_occurrence_pending:
                                # observe() already admitted this packet. Revalidate the
                                # isolated result without appending the audio a second time.
                                fresh_prayer_query = prayer_runtime.fresh_rakah_query(
                                    recovered, samples[:0],
                                    absolute_base + int(round(recovery_start * AUDIO_CONTEXT_SAMPLE_RATE)))
                if asr_error is None and quran_tracking_allowed and new_rms >= SILENCE_RMS_THRESHOLD:
                    azure_basmala_messages = azure_fatiha_basmala_recovery(
                        current_recognition(), state, prayer_runtime, transcription) if prayer_runtime is not None else []
                norm = normalize_arabic(transcription) if transcription else ""
                if not quran_tracking_allowed:
                    messages = audio_context_hold('PRAYER_QURAN_TRACKING_GATED',
                        'Quran search/cursor requires confirmed active rakah and post-Takbir source',primary_transcription)
                    decision = 'PRAYER_QURAN_TRACKING_GATED'
                elif new_rms < SILENCE_RMS_THRESHOLD:
                    messages = audio_context_hold('AUDIO_CONTEXT_SILENCE', 'Silent packet stored; Quran state preserved')
                    decision = 'AUDIO_CONTEXT_SILENCE'
                elif asr_error is not None:
                    messages = audio_context_hold(
                        "ASR_PROCESSING_ERROR", asr_error, transcription)
                    decision = "ASR_PROCESSING_ERROR"
                elif not norm:
                    messages = audio_context_hold(
                        "ASR_EMPTY_HYPOTHESIS",
                        "Buffered audio preserved for re-recognition", transcription)
                    decision = "ASR_EMPTY_HYPOTHESIS"
                else:
                    # Process the FULL re-decoded transcript against the Quran.
                    # The old incremental string diff was not word/ayah aware and
                    # could mistake repeated ASR context for backward recitation.
                    if INITIAL_LOCK_EVIDENCE_RECOVERY:
                        current_recognition().word_progress.set_recognition_source(
                            "BASMALA_ACOUSTIC_RECOVERY" if recovery_used else "PRIMARY_ASR",
                            int(round(recovery_start * AUDIO_CONTEXT_SAMPLE_RATE)) if recovery_used
                            else state.inference_window_start_sample,
                            int(round(recovery_duration * AUDIO_CONTEXT_SAMPLE_RATE)) if recovery_used
                            else state.inference_window_length_samples)
                    matching_transcription = transcription
                    # The admitted prayer sender requires verse coordinates.
                    # Do not count an unlocated preview as already delivered.
                    current_recognition().word_progress._require_located_publication = prayer_runtime is not None
                    if prayer_runtime is not None and prayer_runtime.next_occurrence_pending:
                        recovery_authorization = None
                        with getattr(prayer_runtime,'state_lock',nullcontext()):
                            if (getattr(prayer_runtime,'external_azure',False) and not recovery_used
                                    and prayer_runtime.machine.state == 'STANDING_RECITATION'
                                    and prayer_runtime.standing_confidence == 'RECOVERED_FROM_RECITATION'
                                    and prayer_runtime.quran_origin is not None
                                    and prayer_runtime.recitation_boundary is not None):
                                # Bind display-only prefix authority to this already
                                # recovered occurrence and current primary source.
                                # Admission/matching are unchanged; no ASR permission,
                                # movement, count or missing ayah is established here.
                                recovery_authorization = dict(session_id=session_id,
                                    generation=prayer_runtime.recitation_generation,
                                    revision=prayer_runtime.revision,
                                    stream_identity=prayer_runtime.bridge.identity,
                                    buffer_epoch=state.context_epoch,
                                    boundary=prayer_runtime.recitation_boundary,
                                    capture_start=prayer_runtime.quran_origin+max(0,absolute_base+state.inference_window_start_sample),
                                    capture_end=prayer_runtime.quran_origin+prayer_runtime.evidence.total)
                        if fresh_prayer_query and current_recognition().word_progress.begin_prayer_occurrence(
                                fresh_prayer_query,transcription if recovery_used else primary_transcription,
                                prayer_runtime.recitation_boundary,recovery_authorization=recovery_authorization):
                            matching_transcription = fresh_prayer_query
                            prayer_runtime.next_occurrence_pending = False
                        else:
                            matching_transcription = None
                    messages = (current_recognition().word_progress.process(matching_transcription)
                        if matching_transcription is not None else [])
                    state.last_transcription = transcription
                    state.last_normalized_hypothesis = norm
                    if not messages:
                        messages = audio_context_hold(
                            "AUDIO_CONTEXT_NO_CONFIRMED_WORDS",
                            "No NEW canonical words confirmed; keeping audio and cursor",
                            transcription)
                    decision = messages[-1].get("decision", "") if messages else ""
    
                messages = azure_basmala_messages + messages

                # The NEXT window becomes wider when there are no new ASR-backed
                # word observations. Canonical backfill is NOT acoustic evidence;
                # subtract context-inferred indices before counting model progress.
                new_confirmed_words = sum(
                    max(0, int(m.get("matched_end_word", 0)) -
                        int(m.get("matched_start_word", 0)) -
                        len(m.get("context_inferred_word_indices", ())))
                    for m in (current_recognition().word_progress.recognition_progress_messages(messages)
                              if INITIAL_LOCK_EVIDENCE_RECOVERY else messages)
                    if (m.get("safety") == "SAFE_TO_DISPLAY" and
                        (m.get("display_mode") == "INCREMENTAL_WORDS" or
                         m.get("decision") == "BASMALA_DISPLAY"))
                )
                # Only actual voiced decoding can stall recognition. Silence and
                # prayer-gated requests must not expand the next inference view.
                state.record_recognition_outcome(new_confirmed_words,
                    attempted=not azure_nonrecitation and new_rms >= SILENCE_RMS_THRESHOLD)
    
                with (azure_transaction.finish() if azure_transaction is not None else nullcontext(True)) as azure_valid:
                    if not azure_valid:
                        quran_tracking_allowed = False
                        messages = audio_context_hold("AZURE_MOVEMENT_SUPERSEDED", "Quran transaction rolled back after newer movement", primary_transcription)
                    if prayer_runtime is not None:
                        if getattr(prayer_runtime, "revision", None) == azure_selection_revision:
                            prayer_runtime.note_quran_result(current_recognition(),primary_transcription,messages)
                            prayer_events += prayer_runtime.confirm_recitation(current_recognition(),messages,PRAYER_MARKERS)
                        else:
                            quran_tracking_allowed = False  # A newer cue superseded this Quran transaction.
        
                    # Reset at an actual acoustic pause after all canonical verse words
                    # have been displayed (some may be context-inferred). Do not infer
                    # sound boundaries or acoustic certainty from score=100.
                    boundary_committed = False
                    key = (current_recognition().word_progress.surah, current_recognition().word_progress.ayah)
                    if (new_rms < SILENCE_RMS_THRESHOLD and
                            current_recognition().word_progress.last_full_ayah == key and key[0] is not None and
                            current_recognition().word_progress.confirmed.get(key) and
                            len(current_recognition().word_progress.confirmed[key]) == len(AYAH_WORDS[key][0])):
                        boundary_committed = state.commit_after_verified_pause()
                        if boundary_committed:
                            current_recognition().word_progress.last_full_ayah = None  # Prevent repeated resets in silence.
                            print(f"[AYAH_CONTEXT_BOUNDARY] confirmed={key} silent-end=yes "
                                  f"epoch={state.context_epoch}")
        
                    messages = ensure_message_diagnostics(messages, transcription)
                    result = messages[-1] if messages else None
                    print(f"[AYAH_CONTEXT_ASR] seq={sequence_number} new={len(samples)/16000:.2f}s "
                          f"context={context_seconds:.2f}s "
                          f"window={state.inference_window_length_samples / AUDIO_CONTEXT_SAMPLE_RATE:.2f}s "
                          f"mode={state.inference_window_mode} "
                          f"next_stall={state.no_new_word_updates} rms={new_rms:.5f} "
                          f"asr={inference_seconds:.2f}s decision={decision} text={transcription!r}")
                    response_payload = {
                        "success": True,
                        "filename": audio.filename,
                        "size_bytes": len(payload),
                        "audio_rms": round(new_rms, 6),
                        "audio_duration_seconds": round(len(samples)/16000.0, 3),
                        "context_duration_seconds": round(context_seconds, 3),
                        "inference_window_seconds": round(
                            state.inference_window_length_samples / AUDIO_CONTEXT_SAMPLE_RATE, 3),
                        "inference_window_start_seconds": round(
                            state.inference_window_start_sample / AUDIO_CONTEXT_SAMPLE_RATE, 3),
                        "inference_window_mode": state.inference_window_mode,
                        "no_new_word_updates": state.no_new_word_updates,
                        "preprocessing_mode": "AYAH_AWARE_ADAPTIVE_ROLLING_16K_PCM"
                            if ENABLE_ADAPTIVE_ROLLING_CONTEXT else "AYAH_AWARE_WORD_CONTEXT_16K_PCM",
                        "buffer_epoch": state.context_epoch,
                        "ayah_buffer_committed": boundary_committed,
                        "inference_context_truncated": state.truncated_inference,
                        "word_cursor_surah": current_recognition().word_progress.surah,
                        "word_cursor_ayah": current_recognition().word_progress.ayah,
                        "confirmed_word_count": len(current_recognition().word_progress.confirmed.get((current_recognition().word_progress.surah, current_recognition().word_progress.ayah), ())),
                        "context_inferred_word_count": len(current_recognition().word_progress.contextual_gap_recovered.get(
                            (current_recognition().word_progress.surah, current_recognition().word_progress.ayah), ())),
                        "emitted_word_cursor": current_recognition().word_progress.last_emitted_offset.get(
                            (current_recognition().word_progress.surah, current_recognition().word_progress.ayah), -1),
                        "contextual_gap_candidates": list(current_recognition().word_progress.last_context_gap_candidates),
                        "contextual_gap_backfill_enabled": ENABLE_SINGLE_WORD_CONTEXT_BACKFILL,
                        "transcription": transcription,
                        "primary_transcription": primary_transcription,
                        "basmala_recovery_used": recovery_used,
                        "basmala_recovery_trigger": recovery_trigger,
                        "basmala_recovery_attempted": recovery_window_start_seconds is not None,
                        "basmala_recovery_window_start_seconds": recovery_window_start_seconds,
                        "basmala_recovery_window_seconds": recovery_window_seconds,
                        "basmala_recovery_inference_seconds": round(recovery_inference_seconds, 3),
                        "primary_inference_seconds": round(primary_inference_seconds, 3),
                        "inference_seconds": round(inference_seconds, 2),
                        "total_seconds": round(time.perf_counter() - start, 2),
                        "result": result,
                        "messages": messages
                    }
                    if INITIAL_LOCK_EVIDENCE_RECOVERY:
                        response_payload["historical_recovered_word_count"] = sum(
                            m["matched_end_word"] - m["matched_start_word"] for m in messages
                            if m.get("decision") == "INITIAL_RECORDED_EVIDENCE_RECOVERY")
                    # Presentation metadata after ORIGINAL recognition; no tracking mutations.
                    from display_contract import annotate_messages
                    publication_context = registry.find(session_id)
                    annotate_messages(messages, current_recognition(), sequence_number, AYAH_WORDS,
                                      publication_context.broadcast_id if publication_context else None)
                    # Keep response messages/result and matching diagnostics intact. Only
                    # presentation/publication is gated. Legacy no-context diagnostics
                    # retain their original contract; admitted audio requires context.
                    publication_response = response_payload
                    if prayer_runtime is not None:
                        presentation = []
                        ameen_presentation=[]
                        for index, event in enumerate(prayer_events):
                            if not event.get('visible') or not event.get('text'):
                                continue
                            current_recognition().display_sequence += 1
                            event.update(sessionId=session_id,
                                broadcastSessionId=publication_context.broadcast_id if publication_context else None,
                                sequenceNumber=sequence_number, fragmentIndex=index,
                                messageId=f'{session_id}:{sequence_number}:prayer:{index}',
                                displaySequence=current_recognition().display_sequence)
                            event['clearTargetMessageId'] = event['messageId']
                            if event.get('evidence',{}).get('cue')=='AMEEN':
                                if prayer_runtime.ameen.can_publish(current_recognition(),event,batch_sequence=sequence_number):
                                    ameen_presentation.append(event)
                            else:presentation.append(event)
                        if ((standalone_listening_quran or prayer_runtime.machine.quran_allowed())
                                and (not getattr(prayer_runtime, "external_azure", False)
                                     or (quran_tracking_allowed and prayer_runtime.quran_healthy()
                                         and prayer_runtime.revision == azure_selection_revision))):
                            # Reassign presentation ordinals after state events so wire
                            # order is monotonic. Original matching messages stay intact.
                            for message in messages:
                                if message.get('safety') == 'SAFE_TO_DISPLAY' and message.get('text'):
                                    if message.get('surah') not in (None,1) and ameen_presentation:
                                        for phrase in ameen_presentation:
                                            current_recognition().display_sequence+=1;phrase['displaySequence']=current_recognition().display_sequence
                                            presentation.append(phrase)
                                        ameen_presentation=[]
                                    shown = dict(message)
                                    shown['text'] = current_recognition().word_progress.publication_text(message)
                                    shown['display_text'] = shown['text']
                                    shown.update(action='SHOW_QURAN', currentState=prayer_runtime.machine.state)
                                    current_recognition().display_sequence += 1
                                    shown['displaySequence'] = current_recognition().display_sequence
                                    presentation.append(shown)
                        for phrase in ameen_presentation:
                            current_recognition().display_sequence+=1;phrase['displaySequence']=current_recognition().display_sequence
                            presentation.append(phrase)
                        response_payload.update(prayer_events=prayer_events, presentation_messages=presentation,
                            quran_tracking_allowed=quran_tracking_allowed,
                            quran_source_floor_sample=prayer_runtime.quran_audio_floor,
                            presentation_contract_version=2,
                            prayer_state=prayer_runtime.machine.state,
                            prayer_evidence=prayer_runtime.last_evidence,
                            prayer_utterance_diagnostic=prayer_runtime.utterance.last,
                            prayer_diagnostic=prayer_runtime.last_diagnostic)
                        publication_response = dict(response_payload, messages=presentation)
                    # A listening session must never enter the publishing adapter.
                    if listening_route:
                        response_payload['delivery'] = 'LISTENING_LOCAL_ONLY'
                        response_payload['publication'] = {'status': 'not_requested'}
                    else:
                        if azure_request_guard is not None: azure_request_guard.publication_started = True
                        publisher.finish(publication_response, session_id, sequence_number, authorization,
                                         selected_mosque_id, request_server_publication, publish_quran, x_quran_session)
                    if publication_response is not response_payload and 'publication' in publication_response:
                        response_payload['publication'] = publication_response['publication']
                        published = {m.get('messageId'):m for m in publication_response['messages']}
                        for original in response_payload['messages']:
                            shown = published.get(original.get('messageId'))
                            original['publication_owner'] = shown.get('publication_owner','skip') if shown else 'skip'
                            if shown and shown.get('publication_error'):
                                original['publication_error'] = shown['publication_error']
                            elif not shown:
                                original['publication_error'] = 'Not authorized for presentation in current prayer state'
        
                    state.last_sequence_response = response_payload
                    return response_payload
            except Exception:
                if azure_request_guard is not None: azure_request_guard.rollback()
                raise

    except RecognitionSessionError as exc:
        return JSONResponse(status_code=exc.status, content={"success": False, "error": str(exc)})


@app.post("/upload-audio")
async def upload_audio(audio: UploadFile = File(...)):
    request_start = time.perf_counter()
    unique_filename = f"chunk_{uuid.uuid4().hex}.wav"
    temp_audio_path = AUDIO_DIR / unique_filename

    try:
        audio_bytes = await audio.read()
        if not audio_bytes:
            return JSONResponse(status_code=400, content={"success": False, "error": "Empty audio file"})

        with open(temp_audio_path, "wb") as f:
            f.write(audio_bytes)

        with model_lock:
            inference_start = time.perf_counter()
            transcription, rms, low_rms, preprocessing_mode, duration_seconds = transcribe_quran_audio_offline(temp_audio_path)
            inference_seconds = time.perf_counter() - inference_start

            print(
                f"[POST_ASR] file={audio.filename} duration={duration_seconds:.3f}s "
                f"rms={rms:.6f} preprocess={preprocessing_mode} "
                f"asr={inference_seconds:.3f}s text={transcription!r}"
            )

            if not transcription:
                empty_decision = "SILENCE_OR_LOW_AUDIO" if low_rms else "ASR_EMPTY_HYPOTHESIS"
                empty_reason = "Audio below RMS threshold" if low_rms else "Non-silent audio produced an empty ASR hypothesis"
                messages = [{
                    "mode": "QURAN", "surah": None, "ayah": None, "text": None,
                    "decision": empty_decision, "safety": "DO_NOT_DISPLAY",
                    "last_confirmed_surah": tracker.last_surah, "last_confirmed_ayah": tracker.last_ayah,
                    "last_confirmed_text": tracker.last_display_text, "safety_reason": empty_reason,
                    "tracker_reason": "Tracker state preserved"
                }]
            else:
                messages = process_chunk_text(transcription)

            messages = ensure_message_diagnostics(messages, transcription)
            result = messages[-1] if messages else None

        total_seconds = time.perf_counter() - request_start

        return {
            "success": True,
            "filename": audio.filename,
            "size_bytes": len(audio_bytes),
            "audio_rms": round(rms, 6),
            "audio_duration_seconds": round(duration_seconds, 3),
            "preprocessing_mode": preprocessing_mode,
            "transcription": transcription,
            "inference_seconds": round(inference_seconds, 2),
            "total_seconds": round(total_seconds, 2),
            "result": result,
            "messages": messages
        }

    except Exception as error:
        print(f"Audio processing error: {error}")
        return JSONResponse(status_code=500, content={"success": False, "error": str(error)})
    finally:
        if temp_audio_path.exists():
            try:
                os.remove(temp_audio_path)
            except Exception:
                pass
        fixed_wav = str(temp_audio_path) + "_fixed.wav"
        if os.path.exists(fixed_wav):
            try:
                os.remove(fixed_wav)
            except Exception:
                pass
