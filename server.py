from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from rapidfuzz import fuzz

# المكتبات الجديدة الخاصة بالنموذج الجديد
import sherpa_onnx
import soundfile as sf
from huggingface_hub import hf_hub_download

# =========================================================
# Paths and settings
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "quran.db"
AUDIO_DIR = BASE_DIR / "received_audio"
AUDIO_DIR.mkdir(exist_ok=True)

LATEST_AUDIO_PATH = AUDIO_DIR / "latest_imam_chunk.wav"

SILENCE_RMS_THRESHOLD = 0.003

# Safety limit for word-level Catch-up inside one long ayah.
MAX_WORD_CATCH_UP_GAP = 8

# Safety limit for ayah-to-ayah Catch-up.
MAX_AYAH_CATCH_UP_GAP = 3

FIRST_MATCH_MIN_SCORE = 92
FIRST_MATCH_MIN_OVERLAP = 2


# =========================================================
# Load FastConformer Model (Sherpa-ONNX)
# =========================================================

print("Downloading and Loading FastConformer ONNX model...")

repo_id = "mohammed/fastconformer-quran-ar-onnx-int8"

encoder_path = hf_hub_download(repo_id=repo_id, filename="encoder.int8.onnx")
decoder_path = hf_hub_download(repo_id=repo_id, filename="decoder.int8.onnx")
joiner_path = hf_hub_download(repo_id=repo_id, filename="joiner.int8.onnx")
tokens_path = hf_hub_download(repo_id=repo_id, filename="tokens.txt")

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    encoder=encoder_path,
    decoder=decoder_path,
    joiner=joiner_path,
    tokens=tokens_path,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="greedy_search"
)

print("FastConformer model loaded successfully.")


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

    text = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Mn"
    )

    text = text.replace("ـ", "")

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ٱ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")

    text = re.sub(
        r"[^\u0600-\u06FF\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


quran_df["normalized_text"] = quran_df["aya_text_emlaey"].apply(normalize_arabic)


def contains_basmala(text):
    normalized = normalize_arabic(text)

    basmala_full = normalize_arabic("بسم الله الرحمن الرحيم")
    basmala_alt = normalize_arabic("بسم الله الرحمان الرحيم")

    return basmala_full in normalized or basmala_alt in normalized


def get_basmala_display():
    return "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"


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
                token = " ".join(
                    leading_marks + [token]
                )
                leading_marks = []

            display_words.append(token)

        elif display_words:
            display_words[-1] = (
                f"{display_words[-1]} {token}"
            )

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
    normalized_basmala = normalize_arabic(
        "بسم الله الرحمن الرحيم"
    )

    if normalized_text.startswith(normalized_basmala):
        original_words = original_text.split()

        return " ".join(
            original_words[4:]
        ).strip()

    return original_text


# =========================================================
# Continuous Quran Span Locator (EXPERIMENTAL)
# =========================================================

def _build_quran_word_sequence():
    word_sequence = []

    for _, row in quran_df.iterrows():
        surah = int(row["sora"])
        ayah = int(row["aya_no"])

        index_text = clean_text_for_quran_word_index(
            row["aya_text_emlaey"],
            surah,
            ayah
        )

        ayah_words = split_quran_display_words(
            index_text
        )

        for word_index, word in enumerate(ayah_words):
            word_sequence.append({
                "word": word,
                "normalized_word": normalize_arabic(word),
                "surah": surah,
                "ayah": ayah,
                "word_index": word_index
            })

    return word_sequence


def _build_quran_word_position_index(word_sequence):
    position_index = {}

    for position, entry in enumerate(word_sequence):
        normalized_word = entry["normalized_word"]

        if not normalized_word:
            continue

        position_index.setdefault(normalized_word, []).append(position)

    return position_index


print("Building continuous Quran word sequence...")

QURAN_WORD_SEQUENCE = _build_quran_word_sequence()
QURAN_WORD_POSITION_INDEX = _build_quran_word_position_index(
    QURAN_WORD_SEQUENCE
)

print(
    "Continuous Quran word sequence built: "
    f"{len(QURAN_WORD_SEQUENCE)} words, "
    f"{len(QURAN_WORD_POSITION_INDEX)} unique word forms"
)


def locate_continuous_quran_span(
    transcribed_text,
    min_match_words=2,
    max_input_start_shift=2
):
    normalized_input = normalize_arabic(
        transcribed_text
    )
    input_words = normalized_input.split()

    if not input_words:
        return None

    best_match = None

    maximum_shift = min(
        max_input_start_shift,
        len(input_words) - 1
    )

    for input_start_index in range(
        maximum_shift + 1
    ):
        anchor_word = input_words[
            input_start_index
        ]

        candidate_start_positions = (
            QURAN_WORD_POSITION_INDEX.get(
                anchor_word,
                []
            )
        )

        for start_position in candidate_start_positions:
            matched_length = 0
            current_position = start_position

            start_surah = QURAN_WORD_SEQUENCE[
                start_position
            ]["surah"]

            for input_word in input_words[
                input_start_index:
            ]:
                if current_position >= len(
                    QURAN_WORD_SEQUENCE
                ):
                    break

                candidate_entry = QURAN_WORD_SEQUENCE[
                    current_position
                ]

                if (
                    candidate_entry["surah"]
                    != start_surah
                ):
                    break

                candidate_word = candidate_entry[
                    "normalized_word"
                ]

                if candidate_word != input_word:
                    break

                matched_length += 1
                current_position += 1

            if matched_length < min_match_words:
                continue

            is_better_match = (
                best_match is None
                or matched_length
                > best_match["matched_length"]
                or (
                    matched_length
                    == best_match["matched_length"]
                    and input_start_index
                    < best_match["input_start_index"]
                )
            )

            if is_better_match:
                best_match = {
                    "start_position": start_position,
                    "matched_length": matched_length,
                    "input_start_index":
                        input_start_index
                }

    if best_match is None:
        return None

    start_entry = QURAN_WORD_SEQUENCE[
        best_match["start_position"]
    ]

    end_entry = QURAN_WORD_SEQUENCE[
        best_match["start_position"]
        + best_match["matched_length"]
        - 1
    ]

    return {
        "start_surah": start_entry["surah"],
        "start_ayah": start_entry["ayah"],
        "start_word": start_entry["word_index"],

        "end_surah": end_entry["surah"],
        "end_ayah": end_entry["ayah"],
        "end_word": end_entry["word_index"],

        "matched_word_count":
            best_match["matched_length"],

        "total_input_words": len(input_words),

        "input_start_word":
            best_match["input_start_index"],

        "skipped_input_words":
            best_match["input_start_index"]
    }


# =========================================================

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
        OPENING_ALIAS_MAP[
            normalize_arabic(alias)
        ] = canonical_opening


def detect_quran_opening(text):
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


def clean_display_text_for_recitation(
    display_text,
    transcribed_text
):
    original_display_text = str(display_text).strip()

    if contains_basmala(transcribed_text):
        return get_basmala_display()

    normalized_original = normalize_arabic(
        original_display_text
    )
    normalized_basmala = normalize_arabic(
        "بسم الله الرحمن الرحيم"
    )

    if normalized_original.startswith(normalized_basmala):
        original_words = original_display_text.split()
        basmala_word_count = len(
            "بسم الله الرحمن الرحيم".split()
        )

        cleaned_text = " ".join(
            original_words[basmala_word_count:]
        ).strip()

        if not cleaned_text:
            return get_basmala_display()

        return cleaned_text

    return original_display_text


# =========================================================
# Quran matching
# =========================================================

def locate_verse_from_db(
    transcribed_text,
    min_score=85,
    allowed_surahs=None,
    min_ayah=None,
    max_ayah=None
):
    normalized_input = normalize_arabic(transcribed_text)
    input_words = normalized_input.split()
    input_word_set = set(input_words)

    candidate_rows = quran_df

    if allowed_surahs:
        candidate_rows = candidate_rows[
            candidate_rows["sora"].isin(list(allowed_surahs))
        ]

    if min_ayah is not None:
        candidate_rows = candidate_rows[
            candidate_rows["aya_no"] >= int(min_ayah)
        ]

    if max_ayah is not None:
        candidate_rows = candidate_rows[
            candidate_rows["aya_no"] <= int(max_ayah)
        ]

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
        return {
            "status": "NO_CANDIDATES",
            "best_match": None,
            "top_candidates": []
        }

    candidates = sorted(
        candidates,
        key=lambda item: (
            item["score"],
            item["overlap_count"]
        ),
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


def locate_verse_with_tracker_context(transcribed_text, min_score=85):
    if tracker.pending_candidate_surahs:
        pending_result = locate_verse_from_db(
            transcribed_text,
            min_score=min_score,
            allowed_surahs=tracker.pending_candidate_surahs,
            min_ayah=2,
            max_ayah=4
        )

        if pending_result["best_match"] is not None:
            return pending_result

    if tracker.last_surah is not None and tracker.last_ayah is not None:
        contextual_result = locate_verse_from_db(
            transcribed_text,
            min_score=min_score,
            allowed_surahs=[tracker.last_surah],
            min_ayah=max(1, tracker.last_ayah - 1),
            max_ayah=(
                tracker.last_ayah
                + MAX_AYAH_CATCH_UP_GAP
            )
        )

        may_start_new_surah = (
            tracker.is_current_surah_finished()
            or (
                tracker.last_surah == 1
                and tracker.last_ayah >= 6
            )
        )

        if contextual_result["status"] == "MATCH_FOUND":
            return contextual_result

        if not may_start_new_surah:
            return contextual_result

    return locate_verse_from_db(
        transcribed_text,
        min_score=min_score
    )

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


def get_display_phrase(
    chunk_text,
    official_display_text,
    max_words=10,
    min_words=4,
    min_match_words=2
):
    official_words = split_quran_display_words(
        official_display_text
    )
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
    official_words = split_quran_display_words(
        official_display_text
    )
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
    rows = quran_df[
        (quran_df["sora"] == surah)
        & (quran_df["aya_no"] > from_ayah)
        & (quran_df["aya_no"] <= to_ayah)
    ].sort_values("aya_no")

    messages = []

    for _, row in rows.iterrows():
        official_text = row["aya_text_tashkil"]
        word_count = len(
            split_quran_display_words(official_text)
        )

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


def find_additional_consecutive_ayahs_in_chunk(
    chunk_text,
    surah,
    selected_ayah,
    max_lookahead=4
):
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

        overlap_count = len(
            input_word_set.intersection(set(ayah_words))
        )

        exact_phrase_found = ayah_normalized in normalized_chunk

        partial_score = fuzz.partial_ratio(
            normalized_chunk,
            ayah_normalized
        )

        token_score = fuzz.token_set_ratio(
            normalized_chunk,
            ayah_normalized
        )

        required_overlap = (
            len(ayah_words)
            if len(ayah_words) <= 3
            else max(2, round(len(ayah_words) * 0.6))
        )

        strong_fuzzy_match = (
            partial_score >= 92
            and token_score >= 85
            and overlap_count >= required_overlap
        )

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
# Sequential tracker
# =========================================================

class SequentialTracker:
    def __init__(self, max_forward_jump=1, resync_score=98):
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None
        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.max_forward_jump = max_forward_jump
        self.resync_score = resync_score

    def reset(self):
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None
        self.pending_opening = None
        self.pending_candidate_surahs = []

    def set_pending_opening(self, opening, candidate_surahs):
        self.pending_opening = opening
        self.pending_candidate_surahs = list(candidate_surahs)

    def clear_pending_opening(self):
        self.pending_opening = None
        self.pending_candidate_surahs = []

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
                "tracker_decision":
                    "ACCEPT_PENDING_OPENING_SURAH",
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
            self.clear_pending_opening()

            return {
                "tracker_decision": "ACCEPT_FIRST_MATCH",
                "reason": "First confirmed ayah, surah locked",
                "display_text": display_text
            }

        if current_surah != self.last_surah:
            if (
                self.last_surah == 1
                and self.last_ayah is not None
                and self.last_ayah >= 6
                and current_score >= 95
            ):
                previous_surah = self.last_surah

                self.last_surah = current_surah
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                self.clear_pending_opening()

                return {
                    "tracker_decision":
                        "ACCEPT_NEW_SURAH_AFTER_FATIHA_RECOVERY",
                    "reason": (
                        "High-confidence new surah accepted after "
                        f"near-complete Fatiha. Previous surah "
                        f"{previous_surah}, starting from ayah "
                        f"{current_ayah}"
                    ),
                    "display_text": display_text
                }

            if (
                self.is_current_surah_finished()
                and current_score >= 90
            ):
                previous_surah = self.last_surah

                self.last_surah = current_surah
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                self.clear_pending_opening()

                return {
                    "tracker_decision":
                        "ACCEPT_NEW_SURAH_FROM_ANY_AYAH",
                    "reason": (
                        "New surah accepted after finishing "
                        f"surah {previous_surah}, starting from "
                        f"ayah {current_ayah}"
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Unexpected surah change rejected: "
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
                "tracker_decision":
                    "ACCEPT_FORWARD_GAP_FOR_CATCH_UP",
                "reason": (
                    "Small forward gap accepted for ordered Catch-up. "
                    f"Moved forward by {ayah_diff} ayah(s)"
                ),
                "display_text": display_text
            }

        if ayah_diff < 0:
            backward_distance = abs(ayah_diff)

            if (
                (
                    backward_distance <= 5
                    and current_score >= 90
                )
                or current_score >= 98
            ):
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None

                return {
                    "tracker_decision":
                        "ACCEPT_BACKWARD_REPEAT",
                    "reason": (
                        "Imam repeated a previous ayah. "
                        f"Moved backward by "
                        f"{backward_distance} ayah(s)"
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision":
                    "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Backward jump rejected because "
                    f"confidence was too low. "
                    f"Distance={backward_distance}, "
                    f"score={current_score}"
                ),
                "display_text": self.last_display_text
            }

        if ayah_diff > self.max_forward_jump:
            return {
                "tracker_decision":
                    "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Forward jump rejected. Expected ayah "
                    f"{self.last_ayah + 1}, "
                    f"but got ayah {current_ayah}"
                ),
                "display_text": self.last_display_text
            }

        return {
            "tracker_decision":
                "KEEP_LAST_CONFIRMED",
            "reason":
                "Transition rejected; not updating yet",
            "display_text": self.last_display_text
        }


tracker = SequentialTracker(max_forward_jump=1, resync_score=98)


def process_quran_opening(chunk_text):
    canonical_opening = detect_quran_opening(chunk_text)

    if canonical_opening is None:
        return None

    if canonical_opening == "حم عسق":
        tracker.last_surah = 42
        tracker.last_ayah = 2
        tracker.last_display_text = "عٓسٓقٓ"
        tracker.last_word_end_index = None
        tracker.clear_pending_opening()

        return [
            {
                "mode": "QURAN",
                "surah": 42,
                "surah_name": "الشورى",
                "ayah": 1,
                "text": "حمٓ",
                "display_text": "حمٓ",
                "canonical_text": "حمٓ",
                "matched_start_word": 0,
                "matched_end_word": len("حمٓ".split()),
                "display_mode": "FULL_AYAH",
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
                "display_text": "عٓسٓقٓ",
                "canonical_text": "عٓسٓقٓ",
                "matched_start_word": 0,
                "matched_end_word": len("عٓسٓقٓ".split()),
                "display_mode": "FULL_AYAH",
                "decision": "OPENING_LETTERS_CONFIRMED",
                "safety": "SAFE_TO_DISPLAY",
                "score": 100.0,
                "transcription": chunk_text
            }
        ]

    if canonical_opening == "عسق":
        if (
            tracker.pending_opening != "حم"
            or 42 not in tracker.pending_candidate_surahs
        ):
            return None

        tracker.last_surah = 42
        tracker.last_ayah = 2
        tracker.last_display_text = "عٓسٓقٓ"
        tracker.last_word_end_index = None
        tracker.clear_pending_opening()

        return [{
            "mode": "QURAN",
            "surah": 42,
            "surah_name": "الشورى",
            "ayah": 2,
            "text": "عٓسٓقٓ",
            "display_text": "عٓسٓقٓ",
            "canonical_text": "عٓسٓقٓ",
            "matched_start_word": 0,
            "matched_end_word": len("عٓسٓقٓ".split()),
            "display_mode": "FULL_AYAH",
            "decision": "OPENING_LETTERS_CONFIRMED",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    opening_info = QURAN_OPENINGS.get(canonical_opening)

    if opening_info is None:
        return None

    candidate_surahs = opening_info["surahs"]
    display_text = opening_info["display"]

    if len(candidate_surahs) > 1:
        tracker.set_pending_opening(
            canonical_opening,
            candidate_surahs
        )

        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": 1,
            "text": display_text,
            "display_text": display_text,
            "canonical_text": display_text,
            "matched_start_word": 0,
            "matched_end_word": len(str(display_text).split()),
            "display_mode": "FULL_AYAH",
            "decision": "OPENING_LETTERS_PENDING_SURAH",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    confirmed_surah = candidate_surahs[0]

    tracker.last_surah = confirmed_surah
    tracker.last_ayah = 1
    tracker.last_display_text = display_text
    tracker.last_word_end_index = None
    tracker.clear_pending_opening()

    surah_rows = quran_df[
        quran_df["sora"] == confirmed_surah
    ]

    surah_name = (
        surah_rows.iloc[0]["sora_name_ar"]
        if not surah_rows.empty
        else None
    )

    return [{
        "mode": "QURAN",
        "surah": confirmed_surah,
        "surah_name": surah_name,
        "ayah": 1,
        "text": display_text,
        "display_text": display_text,
        "canonical_text": display_text,
        "matched_start_word": 0,
        "matched_end_word": len(str(display_text).split()),
        "display_mode": "FULL_AYAH",
        "decision": "OPENING_LETTERS_CONFIRMED",
        "safety": "SAFE_TO_DISPLAY",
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

    if tracker.pending_candidate_surahs:
        pending_candidates = [
            candidate
            for candidate in candidates
            if candidate["surah"]
            in tracker.pending_candidate_surahs
        ]

        if pending_candidates:
            pending_candidates = sorted(
                pending_candidates,
                key=lambda item: (
                    item["score"],
                    item["overlap_count"]
                ),
                reverse=True
            )

            best_pending = pending_candidates[0]

            if best_pending["score"] >= 85:
                return best_pending

    if tracker.last_surah is not None:
        locked_candidates = [
            candidate
            for candidate in candidates
            if candidate["surah"] == tracker.last_surah
        ]

        if locked_candidates:
            locked_candidates = sorted(
                locked_candidates,
                key=lambda item: (
                    item["score"],
                    item["overlap_count"]
                ),
                reverse=True
            )

            best_locked = locked_candidates[0]

            if best_locked["score"] >= locked_surah_min_score:
                return best_locked

    best_candidate = candidates[0]

    if best_candidate["score"] >= min_score:
        return best_candidate

    return best_candidate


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

    if (
        tracker.pending_candidate_surahs
        and surah in tracker.pending_candidate_surahs
    ):
        if score >= context_score and overlap_count >= 1:
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Match confirmed by pending Quran opening "
                    f"letters, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": (
                "Pending opening candidate needs stronger evidence, "
                f"score={score}, overlap={overlap_count}"
            ),
            "best_score": score
        }

    if tracker.last_surah is None:
        if (
            score >= FIRST_MATCH_MIN_SCORE
            and overlap_count >= FIRST_MATCH_MIN_OVERLAP
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "First match accepted with strong evidence, "
                    f"score={score}, overlap={overlap_count}"
                ),
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": (
                "First match rejected: needs score >= "
                f"{FIRST_MATCH_MIN_SCORE} and overlap >= "
                f"{FIRST_MATCH_MIN_OVERLAP}; got "
                f"score={score}, overlap={overlap_count}"
            ),
            "best_score": score
        }

    if surah == tracker.last_surah:
        ayah_diff = ayah - tracker.last_ayah

        if (
            0 <= ayah_diff <= tracker.max_forward_jump
            and score >= context_score
            and overlap_count >= 1
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Contextual safe match: same surah and "
                    f"logical movement, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            2 <= ayah_diff <= MAX_AYAH_CATCH_UP_GAP
            and score >= strict_score
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Small forward gap accepted for ordered Catch-up, "
                    f"gap={ayah_diff}, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            ayah_diff < 0
            and score >= strict_score
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Possible imam repetition with strong evidence, "
                    f"score={score}, overlap={overlap_count}"
                ),
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": (
                "Unsafe movement inside locked surah, "
                f"ayah_diff={ayah_diff}, score={score}, "
                f"overlap={overlap_count}"
            ),
            "best_score": score
        }

    if score >= strict_score and overlap_count >= 2:
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": (
                "Strong possible new-surah match sent to tracker, "
                f"score={score}, overlap={overlap_count}"
            ),
            "best_score": score
        }

    return {
        "decision": "DO_NOT_DISPLAY",
        "reason": (
            "Low confidence or unsafe surah transition, "
            f"score={score}, overlap={overlap_count}"
        ),
        "best_score": score
    }


def build_quran_json(
    selected_match,
    final_display,
    safety_decision,
    tracker_decision,
    canonical_text=None,
    matched_start_word=None,
    matched_end_word=None,
    display_mode="FULL_AYAH"
):
    resolved_canonical = (
        canonical_text
        if canonical_text is not None
        else final_display
    )

    if selected_match is None:
        return {
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": final_display,
            "display_text": final_display,
            "canonical_text": resolved_canonical,
            "matched_start_word": matched_start_word,
            "matched_end_word": matched_end_word,
            "display_mode": display_mode,
            "decision": tracker_decision,
            "safety": safety_decision
        }

    return {
        "mode": "QURAN",
        "surah": selected_match["surah"],
        "surah_name": selected_match["surah_name"],
        "ayah": selected_match["ayah"],
        "text": final_display,
        "display_text": final_display,
        "canonical_text": resolved_canonical,
        "matched_start_word": matched_start_word,
        "matched_end_word": matched_end_word,
        "display_mode": display_mode,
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

    rows = quran_df[
        quran_df["sora"] == 1
    ].sort_values("aya_no")

    return rows["aya_text_emlaey"].tolist()


# =========================================================
# FastConformer transcription logic (Replaced Whisper)
# =========================================================

import subprocess

def transcribe_quran_audio(audio_path):
    """
    قراءة الصوت واستخراج النص بأمان تام مع التحويل التلقائي عبر ffmpeg.
    """
    data = None
    samplerate = 16000

    try:
        # محاولة القراءة المباشرة أولاً
        data, samplerate = sf.read(audio_path, dtype='float32')
    except Exception:
        # إذا فشلت، نقوم بتحويل الملف بـ ffmpeg إلى WAV صريح 16kHz Mono
        output_wav = str(audio_path) + "_fixed.wav"
        try:
            subprocess.run([
                'ffmpeg', '-y', '-i', str(audio_path),
                '-ar', '16000', '-ac', '1', '-f', 'wav', output_wav
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            data, samplerate = sf.read(output_wav, dtype='float32')
        except Exception as e:
            print(f"FFmpeg conversion failed: {e}")
            raise ValueError(f"Could not decode audio format: {e}")

    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = np.ascontiguousarray(data, dtype=np.float32)

    if len(data) == 0:
        raise ValueError("Audio file is empty.")

    rms = float(np.sqrt(np.mean(np.square(data))))

    if rms < SILENCE_RMS_THRESHOLD:
        return "", rms

    stream = recognizer.create_stream()
    stream.accept_waveform(16000, data)
    stream.input_finished()

    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    result = recognizer.get_result(stream)
    
    return result.text.strip(), rms

# =========================================================
# Process one live chunk
# =========================================================

def process_chunk_text(chunk_text):
    if contains_basmala(chunk_text):
        basmala_text = get_basmala_display()

        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": basmala_text,
            "display_text": basmala_text,
            "canonical_text": basmala_text,
            "matched_start_word": 0,
            "matched_end_word": len(str(basmala_text).split()),
            "display_mode": "FULL_PHRASE",
            "decision": "BASMALA_DISPLAY",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "overlap_count": len(
                normalize_arabic(basmala_text).split()
            ),
            "safety_reason": "Exact basmala phrase detected",
            "tracker_reason": ""
        }]

    opening_messages = process_quran_opening(
        chunk_text
    )

    if opening_messages is not None:
        return opening_messages

    short_matches = find_exact_short_ayah_candidates(
        chunk_text,
        max_words=3
    )

    if len(short_matches) == 1:
        selected = short_matches[0]

        display_phrase = clean_display_text_for_recitation(
            selected["display_text"],
            chunk_text
        )

        previous_surah = tracker.last_surah
        previous_ayah = tracker.last_ayah

        tracker_result = tracker.check_transition(
            selected,
            "SAFE_TO_DISPLAY",
            display_phrase
        )

        tracker_decision = tracker_result["tracker_decision"]

        if (
            tracker_decision ==
                "ACCEPT_FORWARD_GAP_FOR_CATCH_UP"
            and previous_surah is not None
            and previous_ayah is not None
            and selected["surah"] == previous_surah
            and selected["ayah"] > previous_ayah + 1
            and (
                selected["ayah"] - previous_ayah
            ) <= MAX_AYAH_CATCH_UP_GAP
        ):
            catch_up_messages = get_missing_ayahs_for_display(
                surah=selected["surah"],
                from_ayah=previous_ayah,
                to_ayah=selected["ayah"]
            )

            if catch_up_messages:
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = selected["ayah"]
                tracker.last_display_text = catch_up_messages[-1]["text"]
                tracker.last_word_end_index = len(
                    selected["display_text"].split()
                )

                for message in catch_up_messages:
                    message["score"] = selected["score"]
                    message["transcription"] = chunk_text
                    message["overlap_count"] = int(
                        selected.get("overlap_count", 0)
                    )
                    message["safety_reason"] = (
                        "Exact short ayah confirmed a small "
                        "ordered forward gap"
                    )
                    message["tracker_reason"] = (
                        tracker_result.get("reason", "")
                    )

                return catch_up_messages

        final_safety = (
            "DO_NOT_DISPLAY"
            if tracker_decision == "KEEP_LAST_CONFIRMED"
            else "SAFE_TO_DISPLAY"
        )

        message = build_quran_json(
            selected,
            tracker_result["display_text"],
            final_safety,
            tracker_decision,
            canonical_text=display_phrase,
            matched_start_word=0,
            matched_end_word=len(
                split_quran_display_words(display_phrase)
            ),
            display_mode="FULL_AYAH"
        )

        message["score"] = selected["score"]
        message["transcription"] = chunk_text

        message["overlap_count"] = int(
            selected.get("overlap_count", 0)
        )

        message["safety_reason"] = (
            "Exact short ayah match"
            if final_safety == "SAFE_TO_DISPLAY"
            else "Short ayah transition rejected"
        )

        message["tracker_reason"] = tracker_result.get(
            "reason",
            ""
        )

        return [message]
    if len(short_matches) > 1:
        return ensure_message_diagnostics([{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": short_matches[0]["display_text"],
            "decision": "AMBIGUOUS_SHORT_AYAH_DISPLAY",
            "safety": "SAFE_TO_DISPLAY",
            "safety_reason": (
                "Exact short Quran text is safe to display, but "
                "the surah remains unresolved"
            ),
            "tracker_reason": (
                "Tracker was not locked by ambiguous short text"
            )
        }], chunk_text)

    if not is_reliable_chunk_text(chunk_text, min_words=2):
        return ensure_message_diagnostics([{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": None,
            "decision": "SKIPPED_UNRELIABLE_TEXT",
            "safety": "DO_NOT_DISPLAY",
            "last_confirmed_surah": tracker.last_surah,
            "last_confirmed_ayah": tracker.last_ayah,
            "last_confirmed_text": tracker.last_display_text,
            "safety_reason": (
                "Transcription was too short or unreliable"
            ),
            "tracker_reason": (
                "Tracker state was preserved without a new match"
            )
        }], chunk_text)

    locator_result = locate_verse_with_tracker_context(
        chunk_text,
        min_score=85
    )

    selected = select_current_ayah(
        locator_result,
        min_score=90,
        locked_surah_min_score=80
    )

    if selected is None:
        return ensure_message_diagnostics([{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": None,
            "decision": "NO_CANDIDATES_KEEP_LAST",
            "safety": "DO_NOT_DISPLAY",
            "last_confirmed_surah": tracker.last_surah,
            "last_confirmed_ayah": tracker.last_ayah,
            "last_confirmed_text": tracker.last_display_text,
            "safety_reason": "No Quran candidate passed search filters",
            "tracker_reason": (
                "Tracker state was preserved without a new match"
            )
        }], chunk_text)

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

    official_words = split_quran_display_words(
        clean_display
    )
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
        or (
            selected["surah"] == previous_surah
            and previous_ayah is not None
            and selected["ayah"] > previous_ayah
        )
    )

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
            display_start = 0

            if matched_end is not None:
                display_end = min(
                    matched_end,
                    len(official_words)
                )
            else:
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
            display_phrase = matched_phrase
            display_start = matched_start
            display_end = matched_end

    else:
        display_phrase = get_display_phrase(
            chunk_text,
            clean_display,
            max_words=10
        )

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
        safety_result["decision"] == "SAFE_TO_DISPLAY"
        and tracker_result["tracker_decision"] ==
            "ACCEPT_FORWARD_GAP_FOR_CATCH_UP"
        and previous_surah is not None
        and previous_ayah is not None
        and selected["surah"] == previous_surah
        and selected["ayah"] > previous_ayah + 1
        and (
            selected["ayah"] - previous_ayah
        ) <= MAX_AYAH_CATCH_UP_GAP
    ):
        catch_up_messages = get_missing_ayahs_for_display(
            surah=selected["surah"],
            from_ayah=previous_ayah,
            to_ayah=selected["ayah"]
        )

        if catch_up_messages:
            tracker.last_surah = selected["surah"]
            tracker.last_ayah = selected["ayah"]
            tracker.last_display_text = catch_up_messages[-1]["text"]
            tracker.last_word_end_index = len(
                selected["display_text"].split()
            )

            for message in catch_up_messages:
                message["score"] = selected["score"]
                message["transcription"] = chunk_text
                message["overlap_count"] = int(
                    selected.get("overlap_count", 0)
                )
                message["safety_reason"] = (
                    safety_result.get("reason", "")
                )
                message["tracker_reason"] = (
                    tracker_result.get("reason", "")
                )

            return catch_up_messages

    if (
        safety_result["decision"] == "SAFE_TO_DISPLAY"
        and tracker_result["tracker_decision"] !=
            "KEEP_LAST_CONFIRMED"
    ):
        additional_ayahs = find_additional_consecutive_ayahs_in_chunk(
            chunk_text=chunk_text,
            surah=selected["surah"],
            selected_ayah=selected["ayah"],
            max_lookahead=4
        )

        if additional_ayahs:
            final_confirmed_ayah = additional_ayahs[-1]["ayah"]

            first_ayah_to_send = selected["ayah"]

            if (
                previous_surah == selected["surah"]
                and previous_ayah is not None
            ):
                first_ayah_to_send = max(
                    first_ayah_to_send,
                    previous_ayah + 1
                )

            multi_ayah_messages = get_missing_ayahs_for_display(
                surah=selected["surah"],
                from_ayah=first_ayah_to_send - 1,
                to_ayah=final_confirmed_ayah
            )

            if multi_ayah_messages:
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = final_confirmed_ayah
                tracker.last_display_text = (
                    multi_ayah_messages[-1]["text"]
                )
                tracker.last_word_end_index = None

                for message in multi_ayah_messages:
                    message["decision"] = (
                        "MULTI_AYAH_CHUNK_DISPLAY"
                    )
                    message["score"] = selected["score"]
                    message["transcription"] = chunk_text
                    message["overlap_count"] = int(
                        selected.get("overlap_count", 0)
                    )
                    message["safety_reason"] = (
                        "Consecutive ayahs confirmed inside one chunk "
                        "after the surah was safely locked"
                    )
                    message["tracker_reason"] = (
                        f"Surah {selected['surah']} stayed locked; "
                        f"advanced in order through ayah "
                        f"{final_confirmed_ayah}"
                    )

                return multi_ayah_messages

    final_safety = (
        "DO_NOT_DISPLAY"
        if tracker_result["tracker_decision"] == "KEEP_LAST_CONFIRMED"
        else safety_result["decision"]
    )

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
        tracker_result["tracker_decision"],
        canonical_text=clean_display,
        matched_start_word=display_start,
        matched_end_word=display_end,
        display_mode=(
            "PROGRESSIVE_LONG_AYAH"
            if is_long_ayah
            else "FULL_AYAH"
        )
    )

    if word_catch_up and final_safety == "SAFE_TO_DISPLAY":
        message["decision"] = "WORD_CATCH_UP_DISPLAY"
    message["score"] = selected["score"]
    message["transcription"] = chunk_text
    message["overlap_count"] = int(
        selected.get("overlap_count", 0)
    )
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
        message.setdefault(
            "safety_reason",
            message.get("decision", "")
        )
        message.setdefault("tracker_reason", "")

    return messages


# =========================================================
# FastAPI server
# =========================================================

app = FastAPI(
    title="Quran Recognition Server",
    version="2.0.0"
) 

@app.get("/live")
def live_test_page():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())
model_lock = threading.Lock()


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running (FastConformer)",
        "ayahs_loaded": len(quran_df)
    }


@app.post("/reset-session")
def reset_session():
    tracker.reset()

    return {
        "success": True,
        "message": "Quran tracker session reset"
    }


class ContinuousLocatorTestRequest(BaseModel):
    text: str
    min_match_words: int = 2


@app.post("/test-continuous-locator")
def test_continuous_locator(request: ContinuousLocatorTestRequest):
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

        span_result = locate_continuous_quran_span(
            received_text,
            min_match_words=request.min_match_words
        )

        return {
            "success": True,
            "received_text": received_text,
            "span": span_result
        }

    except Exception as error:
        print("Continuous locator test error:", error)

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(error)
            }
        )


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

        messages = ensure_message_diagnostics(
            messages,
            received_text
        )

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


@app.post("/upload-audio")
def upload_audio(audio: UploadFile = File(...)): # إزالة async
    request_start = time.perf_counter()

    try:
        audio_bytes = audio.file.read() # تعديل طريقة القراءة بدون await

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

            experimental_span = None
            experimental_span_error = None

            if transcription:
                try:
                    experimental_span = locate_continuous_quran_span(
                        transcription,
                        min_match_words=2,
                        max_input_start_shift=2
                    )
                except Exception as locator_error:
                    experimental_span_error = str(locator_error)

                    print(
                        "Continuous locator shadow-mode error:",
                        locator_error
                    )

            if not transcription:
                messages = [{
                    "mode": "QURAN",
                    "surah": None,
                    "ayah": None,
                    "text": None,
                    "decision": "SILENCE_OR_LOW_AUDIO",
                    "safety": "DO_NOT_DISPLAY",
                    "last_confirmed_surah": tracker.last_surah,
                    "last_confirmed_ayah": tracker.last_ayah,
                    "last_confirmed_text": tracker.last_display_text,
                    "safety_reason": "Audio was silent or below RMS threshold",
                    "tracker_reason": (
                        "Tracker state was preserved without a new match"
                    )
                }]
            else:
                messages = process_chunk_text(transcription)

            messages = ensure_message_diagnostics(
                messages,
                transcription
            )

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
            "messages": messages,

            "experimental_span": experimental_span,
            "experimental_span_error": experimental_span_error
        }

        print("\n" + "-" * 60)
        print(f"Received: {audio.filename}")
        print(f"Size: {len(audio_bytes)} bytes")
        print(f"Audio RMS: {rms:.6f}")
        print(f"Transcription: {transcription}")
        print(f"Experimental span: {experimental_span}")

        if experimental_span_error:
            print(
                f"Experimental span error: "
                f"{experimental_span_error}"
            )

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