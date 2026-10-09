# POST LOW-LATENCY v2 - FULL-CONTEXT TRANSCRIBE | BACKWARD GUARD + LOCKED NEXT-AYAH FUZZY v1
from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata
import os
import io
import json
import uuid
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from rapidfuzz import fuzz
from difflib import SequenceMatcher

import nemo.collections.asr as nemo_asr
from nemo.core.classes import typecheck
from huggingface_hub import hf_hub_download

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
print("Loading FastConformer Quran model in FULL-CONTEXT POST baseline mode...")

try:
    model_path = hf_hub_download(
        repo_id="mohammed/fastconformer-quran-ar",
        filename="phase3_full/phase3_full_wer0.0014.nemo"
    )

    # IMPORTANT: do not convert the checkpoint to causal/cache-aware streaming.
    # The old working architecture sends complete WAV clips to /upload-audio and
    # lets the checkpoint run through its normal full-context transcribe() path.
    recognizer_model = nemo_asr.models.ASRModel.restore_from(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recognizer_model = recognizer_model.to(device)
    recognizer_model.eval()

    print(
        "NeMo FastConformer loaded in FULL-CONTEXT POST baseline mode | "
        f"device={device}"
    )
except Exception as e:
    print(f"Error loading FastConformer model file: {e}")
    raise

# Warm the exact same native full-context transcribe() path once at boot.
# This moves NeMo/Lhotse first-call initialization out of the Imam's first clip.
def _warmup_full_context_model_once():
    warmup_path = AUDIO_DIR / "_warmup_full_context.wav"
    try:
        warmup_audio = np.zeros(int(1.2 * 16000), dtype=np.float32)
        sf.write(str(warmup_path), warmup_audio, 16000, subtype="PCM_16")
        started = time.perf_counter()
        with torch.inference_mode():
            recognizer_model.transcribe([str(warmup_path)])
        print(f"[POST_WARMUP_DONE] {(time.perf_counter() - started) * 1000.0:.1f} ms")
    except Exception as warmup_error:
        print(f"[POST_WARMUP_WARNING] {warmup_error}")
    finally:
        try:
            if warmup_path.exists():
                warmup_path.unlink()
        except Exception:
            pass

_warmup_full_context_model_once()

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
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.replace("ـ", "")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا").replace("ى", "ي").replace("ة", "ه")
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
    return "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"

# After a confirmed basmala, the next overlapped WAV may contain only the
# trailing words of the same basmala.  Those words must never be allowed to
# lock the tracker onto Al-Fatiha (for example: "الرحمن الرحيم").
POST_BASMALA_GUARD_CHUNKS = 2

def strip_post_basmala_overlap(text):
    normalized = normalize_arabic(text)
    if not normalized:
        return "", False, None

    # Longest / most specific prefixes first.  The short "بس" variant is
    # included because FastConformer has produced "بس الرحمن الرحيم" from an
    # overlapped tail of the basmala in real tests.
    raw_prefixes = [
        "بسم الله الرحمن الرحيم",
        "بسم الرحمن الرحيم",
        "بس الرحمن الرحيم",
        "الله الرحمن الرحيم",
        "الرحمن الرحيم",
        "الرحيم",
    ]

    prefixes = sorted(
        (normalize_arabic(prefix) for prefix in raw_prefixes),
        key=lambda value: len(value.split()),
        reverse=True,
    )

    for prefix in prefixes:
        if normalized == prefix:
            return "", True, prefix
        if normalized.startswith(prefix + " "):
            remainder = normalized[len(prefix):].strip()
            return remainder, True, prefix

    return str(text).strip(), False, None

def split_quran_display_words(text):
    display_words = []
    leading_marks = []

    for token in str(text).strip().split():
        normalized_token = normalize_arabic(token)
        has_letter = any(
            unicodedata.category(character).startswith("L")
            for character in normalized_token
        )

        if has_letter:
            if leading_marks:
                token = " ".join(leading_marks + [token])
                leading_marks = []
            display_words.append(token)
        elif display_words:
            display_words[-1] = f"{display_words[-1]} {token}"
        else:
            leading_marks.append(token)

    return display_words

def clean_text_for_quran_word_index(text, surah, ayah):
    original_text = str(text).strip()
    if surah == 1 and ayah == 1:
        return original_text
    if ayah != 1:
        return original_text

    normalized_text = normalize_arabic(original_text)
    normalized_basmala = normalize_arabic("بسم الله الرحمن الرحيم")

    if normalized_text.startswith(normalized_basmala):
        original_words = original_text.split()
        return " ".join(original_words[4:]).strip()

    return original_text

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
    if selected_match is None or tracker.last_surah is None or tracker.last_ayah is None:
        return {"accepted": False, "reason": "Fuzzy rescue unavailable without an existing surah lock"}

    selected_surah = int(selected_match["surah"])
    selected_ayah = int(selected_match["ayah"])
    base_score = float(selected_match.get("score", 0.0))

    if selected_surah != int(tracker.last_surah) or selected_ayah != int(tracker.last_ayah) + 1:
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
    if tracker.last_surah is None or tracker.last_ayah is None:
        return None
    if candidate_result is None:
        candidate_result = locate_verse_from_db(
            chunk_text, min_score=75,
            allowed_surahs=[tracker.last_surah],
            min_ayah=max(1, tracker.last_ayah - 5),
            max_ayah=tracker.last_ayah + MAX_AYAH_CATCH_UP_GAP
        )
    for candidate in candidate_result.get("top_candidates", []):
        if int(candidate["surah"]) != int(tracker.last_surah):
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
    if tracker.pending_candidate_surahs and tracker.last_surah is None:
        pending_result = locate_verse_from_db(
            transcribed_text, min_score=min_score,
            allowed_surahs=tracker.pending_candidate_surahs, min_ayah=2, max_ayah=4
        )
        if pending_result["best_match"] is not None:
            return pending_result

    if tracker.last_surah is not None and tracker.last_ayah is not None:
        contextual_result = locate_verse_from_db(
            transcribed_text, min_score=min_score,
            allowed_surahs=[tracker.last_surah],
            min_ayah=max(1, tracker.last_ayah - 5),
            max_ayah=tracker.last_ayah + MAX_AYAH_CATCH_UP_GAP
        )
        # Requiring a SAFE, multi-word (or unique-token) local match avoids
        # trapping the reader in the old surah on one ubiquitous word.
        if find_reliable_locked_match(transcribed_text, contextual_result) is not None:
            tracker.pending_surah_transition = None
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
        tracker.pending_surah_transition = None
        return False, ("Reliable locked-surah match takes priority: "
                       f"{local_match['surah']}:{local_match['ayah']} "
                       f"score={local_match['score']:.2f}")

    unique_tokens = get_unique_token_evidence(chunk_text, selected_match)
    consecutive = longest_consecutive_ayah_words(chunk_text, selected_match)
    if (score >= CROSS_SURAH_FAST_MIN_SCORE
            and overlap >= CROSS_SURAH_FAST_MIN_CONSECUTIVE_WORDS
            and consecutive >= CROSS_SURAH_FAST_MIN_CONSECUTIVE_WORDS
            and unique_tokens):
        tracker.pending_surah_transition = None
        return True, ("FAST_CROSS_SURAH_CONFIRM | unique=" + ",".join(unique_tokens)
                      + f" | consecutive={consecutive} | score={score:.2f}")

    # No unique three-word consecutive proof: preserve the existing delayed
    # path to avoid a transition on generic expressions or ASR hallucinations.
    distinctive = bool(unique_tokens)
    strong = score >= 92 and (overlap >= 3 or (overlap >= 2 and distinctive))
    if not strong:
        tracker.pending_surah_transition = None
        return False, "New-surah evidence insufficient (needs strong distinctive multi-word match)"

    pending = tracker.pending_surah_transition
    if pending and pending["surah"] == target_surah and abs(pending["ayah"] - target_ayah) <= 2:
        fresh_words = words - pending["tokens"]
        candidate_words = set(normalize_arabic(selected_match.get("plain_text", "")).split())
        fresh_evidence = fresh_words & candidate_words
        if fresh_evidence:
            tracker.pending_surah_transition = None
            return True, "DELAYED_CROSS_SURAH_CONFIRM | new non-overlap Quran words"
    tracker.pending_surah_transition = {
        "surah": target_surah, "ayah": target_ayah, "tokens": words
    }
    return False, "New-surah candidate pending independent word evidence"


def hold_current_surah(chunk_text, reason):
    return ensure_message_diagnostics([{
        "mode": "QURAN", "surah": tracker.last_surah, "ayah": tracker.last_ayah,
        "text": None, "display_text": None,
        "decision": "CROSS_SURAH_PENDING_OR_REJECTED", "safety": "DO_NOT_DISPLAY",
        "last_confirmed_surah": tracker.last_surah,
        "last_confirmed_ayah": tracker.last_ayah,
        "last_confirmed_text": tracker.last_display_text,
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

tracker = SequentialTracker(max_forward_jump=1, resync_score=98)

def process_quran_opening(chunk_text):
    if tracker.last_surah is not None:
        return None  # Opening letters must not bypass a locked surah.
    canonical_opening = detect_quran_opening(chunk_text)
    if canonical_opening is None:
        return None

    if canonical_opening == "حم عسق":
        tracker.last_surah = 42
        tracker.last_ayah = 2
        tracker.last_display_text = "عٓسٓقٓ"
        tracker.last_word_end_index = None
        tracker.clear_pending_opening()
        tracker.clear_pending_initial_match()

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
        if tracker.pending_opening != "حم" or 42 not in tracker.pending_candidate_surahs:
            return None

        tracker.last_surah = 42
        tracker.last_ayah = 2
        tracker.last_display_text = "عٓسٓقٓ"
        tracker.last_word_end_index = None
        tracker.clear_pending_opening()
        tracker.clear_pending_initial_match()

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
        tracker.set_pending_opening(canonical_opening, candidate_surahs)
        return [{
            "mode": "QURAN", "surah": None, "ayah": 1,
            "text": display_text, "display_text": display_text, "canonical_text": display_text,
            "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
            "decision": "OPENING_LETTERS_PENDING_SURAH", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
        }]

    confirmed_surah = candidate_surahs[0]
    tracker.last_surah = confirmed_surah
    tracker.last_ayah = 1
    tracker.last_display_text = display_text
    tracker.last_word_end_index = None
    tracker.clear_pending_opening()
    tracker.clear_pending_initial_match()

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

    if tracker.pending_candidate_surahs:
        pending_candidates = [
            c for c in candidates if c["surah"] in tracker.pending_candidate_surahs
        ]
        if pending_candidates:
            pending_candidates = sorted(pending_candidates, key=lambda item: (item["score"], item["overlap_count"]), reverse=True)
            best_pending = pending_candidates[0]
            if best_pending["score"] >= 75:
                return best_pending

    if tracker.last_surah is not None:
        locked_candidates = [c for c in candidates if c["surah"] == tracker.last_surah]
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

    if tracker.pending_candidate_surahs and surah in tracker.pending_candidate_surahs:
        if score >= context_score and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"Match confirmed by pending Quran opening, score={score}", "best_score": score}
        return {"decision": "DO_NOT_DISPLAY", "reason": f"Pending opening needs stronger evidence, score={score}", "best_score": score}

    if tracker.last_surah is None:
        if score >= 80 and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"First match accepted with evidence, score={score}", "best_score": score}
        return {"decision": "DO_NOT_DISPLAY", "reason": f"First match rejected: score={score}, overlap={overlap_count}", "best_score": score}

    if surah == tracker.last_surah:
        ayah_diff = ayah - tracker.last_ayah
        if 0 <= ayah_diff <= tracker.max_forward_jump and score >= context_score and overlap_count >= 1:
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
    if tracker.last_surah is None and tracker.post_basmala_guard_remaining > 0:
        cleaned_text, stripped_tail, stripped_prefix = strip_post_basmala_overlap(raw_chunk_text)
        tracker.post_basmala_guard_remaining = max(0, tracker.post_basmala_guard_remaining - 1)

        if stripped_tail:
            print(
                f"[POST_BASMALA_GUARD] stripped={stripped_prefix!r} "
                f"remaining={cleaned_text!r} guard_left={tracker.post_basmala_guard_remaining}"
            )

            if not cleaned_text:
                return ensure_message_diagnostics([{
                    "mode": "QURAN", "surah": None, "ayah": None, "text": None,
                    "decision": "POST_BASMALA_TAIL_HOLD", "safety": "DO_NOT_DISPLAY",
                    "last_confirmed_surah": tracker.last_surah,
                    "last_confirmed_ayah": tracker.last_ayah,
                    "last_confirmed_text": tracker.last_display_text,
                    "safety_reason": "Repeated basmala tail removed from overlapped chunk",
                    "tracker_reason": "Tracker remains unlocked; waiting for Quran content after basmala"
                }], raw_chunk_text)

            # A real ayah started in the same overlapped WAV after the repeated
            # basmala tail.  Search only the new Quran content.
            chunk_text = cleaned_text
            tracker.post_basmala_guard_remaining = 0
        else:
            # First non-basmala-tail evidence after the basmala: process it
            # normally and end the temporary guard.
            chunk_text = raw_chunk_text
            tracker.post_basmala_guard_remaining = 0
    else:
        chunk_text = raw_chunk_text

    if contains_basmala(chunk_text):
        basmala_text = get_basmala_display()

        # A basmala itself must never lock a surah.  It also invalidates any
        # weak pending evidence that came before it (for example from takbir).
        if tracker.last_surah is None:
            tracker.clear_pending_initial_match()
            tracker.post_basmala_guard_remaining = POST_BASMALA_GUARD_CHUNKS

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

        previous_surah = tracker.last_surah
        previous_ayah = tracker.last_ayah

        cross_confirmed = False
        if previous_surah is not None and selected["surah"] != previous_surah:
            cross_confirmed, reason = verify_cross_surah_candidate(chunk_text, selected)
            if not cross_confirmed:
                return hold_current_surah(chunk_text, reason)
        tracker_result = tracker.check_transition(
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
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = selected["ayah"]
                tracker.last_display_text = catch_up_messages[-1]["text"]
                tracker.last_word_end_index = len(selected["display_text"].split())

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

    if len(short_matches) > 1 and tracker.last_surah is not None:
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
            "last_confirmed_surah": tracker.last_surah, "last_confirmed_ayah": tracker.last_ayah,
            "last_confirmed_text": tracker.last_display_text, "safety_reason": "No candidate passed filters",
            "tracker_reason": "Tracker state preserved"
        }], chunk_text)

    cross_confirmed = False
    if tracker.last_surah is not None and selected["surah"] != tracker.last_surah:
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
    if tracker.last_surah is None and not tracker.pending_candidate_surahs:
        initial_lock_result = evaluate_initial_lock_evidence(
            chunk_text,
            selected,
            pending_match=tracker.pending_initial_match,
            top_candidates=locator_result.get("top_candidates", []),
        )

        if initial_lock_result["status"] == "PENDING":
            tracker.set_pending_initial_match(selected, chunk_text)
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
            tracker.clear_pending_initial_match()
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

    previous_surah = tracker.last_surah
    previous_ayah = tracker.last_ayah
    previous_word_end = tracker.last_word_end_index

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

    tracker_result = tracker.check_transition(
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
            tracker.last_surah = selected["surah"]
            tracker.last_ayah = selected["ayah"]
            tracker.last_display_text = catch_up_messages[-1]["text"]
            tracker.last_word_end_index = len(selected["display_text"].split())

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
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = final_confirmed_ayah
                tracker.last_display_text = multi_ayah_messages[-1]["text"]
                tracker.last_word_end_index = None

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
            tracker.last_word_end_index = max(previous_word_end or 0, display_end)
        else:
            tracker.last_word_end_index = display_end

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

app = FastAPI(title="Quran Recognition & Tracking Server", version="continuous-context-post-v1")
model_lock = threading.Lock()

# The transport slices are non-overlapping. We keep a bounded piece of the
# ORIGINAL continuous waveform on the server and decode it with the native
# full-context NeMo checkpoint. A size cap is still required for long ayahs.
AUDIO_CONTEXT_SAMPLE_RATE = 16000
AUDIO_CONTEXT_MAX_SECONDS = 6.6   # Upper bound, NOT an ayah boundary.


class ContinuousAudioContext:
    def __init__(self):
        self.reset()

    def reset(self):
        self.session_id = uuid.uuid4().hex
        self.next_sequence = 1
        self.samples = np.empty(0, dtype=np.float32)
        self.last_normalized_hypothesis = ""
        self.last_transcription = ""
        self.identical_hypothesis_count = 0
        self.last_sequence_response = None

    def append(self, samples):
        self.samples = np.concatenate((self.samples, samples))
        max_samples = int(AUDIO_CONTEXT_MAX_SECONDS * AUDIO_CONTEXT_SAMPLE_RATE)
        if len(self.samples) > max_samples:
            self.samples = self.samples[-max_samples:].copy()
        return self.samples


continuous_audio_context = ContinuousAudioContext()


def incremental_tracker_text(previous_text, current_text):
    """Select newly decoded words from two overlapping ASR hypotheses.

    This only changes what is fed to the Quran matcher, NOT the audio sent to
    FastConformer. The transcript is still logged in full for diagnostics.
    A few words of lookback help correct words that change when more acoustic
    context arrives (e.g. فضل -> فلق). This is a conservative text heuristic;
    it cannot fully distinguish true repetition without word timestamps.
    """
    old = str(previous_text or "").split()
    new = str(current_text or "").split()
    if not old or not new:
        return current_text.strip()
    a = [normalize_arabic(w) for w in old]
    b = [normalize_arabic(w) for w in new]
    if a == b:
        return ""

    # Reanalysis of the same utterance, with revised/more recent words.
    common_prefix = 0
    while common_prefix < min(len(a), len(b)) and a[common_prefix] == b[common_prefix]:
        common_prefix += 1
    if common_prefix >= 2:
        if common_prefix == len(b):
            return ""  # New ASR text contains no words not already heard.
        tail = new[common_prefix:]
        # A single new/revised word may need preceding words for Quran evidence.
        if len(tail) <= 1:
            return " ".join(new[max(0, common_prefix - 3):])
        return " ".join(tail)

    # The bounded context window advanced and removed older words.
    overlap = 0
    for n in range(min(len(a), len(b)), 0, -1):
        if a[-n:] == b[:n]:
            overlap = n
            break
    if overlap:
        if overlap == len(b):
            return ""
        tail = new[overlap:]
        if len(tail) <= 1:
            return " ".join(new[max(0, overlap - 3):])
        return " ".join(tail)
    return current_text.strip()


def audio_context_hold(decision, reason, transcription=""):
    return ensure_message_diagnostics([{
        "mode": "QURAN", "surah": tracker.last_surah,
        "ayah": tracker.last_ayah, "text": None, "display_text": None,
        "decision": decision, "safety": "DO_NOT_DISPLAY",
        "last_confirmed_surah": tracker.last_surah,
        "last_confirmed_ayah": tracker.last_ayah,
        "last_confirmed_text": tracker.last_display_text,
        "safety_reason": reason,
        "tracker_reason": "Existing Quran position preserved"
    }], transcription)

@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running in FULL-CONTEXT WAV POST low-latency mode",
        "asr_mode": "SERVER_CONTINUOUS_CONTEXT_POST",
        "ayahs_loaded": len(quran_df)
    }

@app.post("/reset-session")
def reset_session():
    with model_lock:
        tracker.reset()
        continuous_audio_context.reset()
        return {
            "success": True,
            "session_id": continuous_audio_context.session_id,
            "message": "Quran tracker and audio buffer reset successfully"
        }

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



@app.post("/upload-audio-context")
async def upload_audio_context(
    audio: UploadFile = File(...),
    session_id: str = Form(...),
    sequence_number: int = Form(...),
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
    with model_lock:
        state = continuous_audio_context
        if session_id != state.session_id:
            return JSONResponse(status_code=409, content={
                "success": False,
                "error": "Stale audio session_id: reset and start a new broadcast"
            })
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
        state.next_sequence += 1
        complete_context = state.append(samples)
        new_rms = float(np.sqrt(np.mean(np.square(samples))))
        context_seconds = len(complete_context) / AUDIO_CONTEXT_SAMPLE_RATE
        inference_seconds = 0.0
        transcription = ""
        decision = ""
        asr_error = None

        # Preserve short silence in the buffer but skip model inference if the
        # newly received packet contains no useful speech energy.
        if new_rms < SILENCE_RMS_THRESHOLD:
            messages = audio_context_hold(
                "AUDIO_CONTEXT_SILENCE", "New audio is silent; continuity preserved")
            decision = "AUDIO_CONTEXT_SILENCE"
        else:
            temp_path = AUDIO_DIR / f"context_{uuid.uuid4().hex}.wav"
            try:
                sf.write(str(temp_path), complete_context, AUDIO_CONTEXT_SAMPLE_RATE,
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
                # Keep the buffered audio even if one inference fails: the next
                # request can re-evaluate this speech with more context.
                asr_error = str(exception)
                print(f"[CONTEXT_ASR_ERROR] seq={sequence_number}: {asr_error}")
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass

            norm = normalize_arabic(transcription).strip() if transcription else ""
            if asr_error is not None:
                messages = audio_context_hold(
                    "ASR_PROCESSING_ERROR", asr_error, transcription)
                decision = "ASR_PROCESSING_ERROR"
            elif not norm:
                messages = audio_context_hold(
                    "ASR_EMPTY_HYPOTHESIS",
                    "Full-context audio produced an empty hypothesis", transcription)
                decision = "ASR_EMPTY_HYPOTHESIS"
            elif norm == state.last_normalized_hypothesis:
                # The same words may remain in several overlapping ASR windows.
                # Repeating them as new input can mistakenly move the tracker
                # backward. True deliberate repetition must be separately
                # detected/confirmed with word timestamps in the next phase.
                state.identical_hypothesis_count += 1
                messages = audio_context_hold(
                    "AUDIO_CONTEXT_UNCHANGED",
                    "No newly recognized words in overlapping ASR context", transcription)
                decision = "AUDIO_CONTEXT_UNCHANGED"
            else:
                tracker_input = incremental_tracker_text(
                    state.last_transcription, transcription)
                state.last_normalized_hypothesis = norm
                state.last_transcription = transcription
                state.identical_hypothesis_count = 0
                if not tracker_input:
                    messages = audio_context_hold(
                        "AUDIO_CONTEXT_NO_NEW_WORDS",
                        "Context redecoded without new recitation words", transcription)
                    decision = "AUDIO_CONTEXT_NO_NEW_WORDS"
                else:
                    messages = ensure_message_diagnostics(
                        process_chunk_text(tracker_input), tracker_input)
                    # The legacy catch-up helper can synthesize unobserved
                    # intermediate verses. In a live incremental display,
                    # publish ONLY the last directly matched target verse.
                    if len(messages) > 1 and all(
                        m.get("decision") == "CATCH_UP_DISPLAY"
                        for m in messages if isinstance(m, dict)
                    ):
                        messages = [messages[-1]]
                        messages[0]["tracker_reason"] = (
                            str(messages[0].get("tracker_reason", "")) +
                            " | Suppressed unobserved catch-up verses in continuous mode"
                        )
                    decision = (messages[-1].get("decision", "") if messages else "")

        messages = ensure_message_diagnostics(messages, transcription)
        result = messages[-1] if messages else None
        print(f"[CONTEXT_ASR] seq={sequence_number} new={len(samples)/16000:.2f}s "
              f"context={context_seconds:.2f}s rms={new_rms:.5f} "
              f"asr={inference_seconds:.2f}s decision={decision} text={transcription!r}")
        response_payload = {
            "success": True,
            "filename": audio.filename,
            "size_bytes": len(payload),
            "audio_rms": round(new_rms, 6),
            "audio_duration_seconds": round(len(samples)/16000.0, 3),
            "context_duration_seconds": round(context_seconds, 3),
            "preprocessing_mode": "SERVER_CONTINUOUS_CONTEXT_16K_PCM",
            "transcription": transcription,
            "inference_seconds": round(inference_seconds, 2),
            "total_seconds": round(time.perf_counter() - start, 2),
            "result": result,
            "messages": messages
        }
        state.last_sequence_response = response_payload
        return response_payload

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