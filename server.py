from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid
from difflib import SequenceMatcher

import librosa
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from rapidfuzz import fuzz
from transformers import WhisperProcessor, WhisperForConditionalGeneration


# =========================================================
# Paths and settings
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "quran.db"
AUDIO_DIR = BASE_DIR / "received_audio"
AUDIO_DIR.mkdir(exist_ok=True)

LATEST_AUDIO_PATH = AUDIO_DIR / "latest_imam_chunk.wav"

MODEL_ID = "basharalrfooh/whisper-small-quran"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SILENCE_RMS_THRESHOLD = 0.003
MAX_NEW_TOKENS = 35

# Safety limit for word-level Catch-up inside one long ayah.
# Small gaps are filled from the official Quran text; large jumps keep the
# original behavior to avoid displaying a long section based on a bad match.
MAX_WORD_CATCH_UP_GAP = 8

# Build marker returned in every response so Unity logs prove which server is live.
SERVER_BUILD = "live-sync-v4.2-20260707"


# =========================================================
# Lazy-load the audio model
# =========================================================

# Unity uses /match-text for live synchronization. Loading Whisper during
# server startup wastes memory and can slow or restart a small HF Space even
# though text matching does not use the model. The audio endpoint still works;
# it loads the model only on its first /upload-audio request.
processor = None
model = None
model_load_lock = threading.Lock()


def ensure_quran_audio_model_loaded():
    global processor, model

    if processor is not None and model is not None:
        return

    with model_load_lock:
        if processor is not None and model is not None:
            return

        print(f"Loading Quran Whisper model lazily on: {DEVICE}")

        processor = WhisperProcessor.from_pretrained(MODEL_ID)
        model = WhisperForConditionalGeneration.from_pretrained(
            MODEL_ID
        ).to(DEVICE)
        model.eval()

        print("Quran Whisper model loaded successfully.")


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


def is_amin_only(text):
    """
    Returns True only when the whole recognized phrase is one or more
    repetitions of "آمين". This must never be sent through Quran matching.
    """
    normalized = normalize_arabic(text)
    words = normalized.split()

    return bool(words) and all(word == "امين" for word in words)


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

    return cleaned_text


# =========================================================
# Quran matching
# =========================================================

def locate_verse_from_db(transcribed_text, min_score=85):
    normalized_input = normalize_arabic(transcribed_text)
    input_words = normalized_input.split()
    input_word_set = set(input_words)

    candidates = []

    for _, row in quran_df.iterrows():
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


def get_preview_display_phrase(
    chunk_text,
    official_display_text,
    max_words=6,
    min_match_words=2
):
    """
    Returns only the Quran words that Azure has already recognized.
    Unlike get_display_phrase, this preview helper never extends into
    future words that the imam has not recited yet.
    """
    official_words = official_display_text.split()
    official_norm_words = [
        normalize_arabic(word)
        for word in official_words
    ]
    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words or not chunk_norm_words:
        return None

    if normalize_arabic(chunk_text) == normalize_arabic(official_display_text):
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
        return None

    start = match.a
    end = min(
        match.a + match.size,
        start + max_words
    )

    return " ".join(official_words[start:end])



def get_confirmed_display_phrase_with_span(
    chunk_text,
    official_display_text,
    max_words=12,
    min_match_words=2
):
    """
    Returns the official Quran span that has been confirmed by the Final
    Azure text. The span may include words skipped by Azure between two
    matched blocks, but it never extends beyond the last matched Quran word.
    """
    official_words = str(official_display_text).split()
    official_norm_words = [
        normalize_arabic(word)
        for word in official_words
    ]
    chunk_norm_words = normalize_arabic(chunk_text).split()

    if not official_words or not chunk_norm_words:
        return None, None, None

    matcher = SequenceMatcher(
        None,
        official_norm_words,
        chunk_norm_words
    )

    blocks = [
        block
        for block in matcher.get_matching_blocks()
        if block.size > 0
    ]

    matched_word_count = sum(
        block.size
        for block in blocks
    )

    if matched_word_count < min_match_words:
        return None, None, None

    start = min(block.a for block in blocks)
    end = max(block.a + block.size for block in blocks)

    if max_words is not None and (end - start) > max_words:
        start = max(start, end - max_words)

    phrase = " ".join(official_words[start:end])

    return phrase, start, end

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

def get_missing_ayahs_for_display(
    surah,
    from_ayah,
    to_ayah,
    current_display_text=None
):
    """
    Returns all missing ayahs in order. Earlier missing ayahs use their full
    official text. The newly detected current ayah may use only the confirmed
    span, preventing future words from appearing before the imam says them.
    """
    rows = quran_df[
        (quran_df["sora"] == surah)
        & (quran_df["aya_no"] > from_ayah)
        & (quran_df["aya_no"] <= to_ayah)
    ].sort_values("aya_no")

    messages = []

    for _, row in rows.iterrows():
        ayah_number = int(row["aya_no"])
        display_text = row["aya_text_tashkil"]

        if (
            ayah_number == to_ayah
            and current_display_text
        ):
            display_text = current_display_text

        messages.append({
            "mode": "QURAN",
            "surah": int(row["sora"]),
            "surah_name": row["sora_name_ar"],
            "ayah": ayah_number,
            "text": display_text,
            "decision": "CATCH_UP_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        })

    return messages


def combine_catch_up_messages(
    messages,
    transcription,
    score,
    decision="CATCH_UP_COMBINED_DISPLAY"
):
    """
    Combines ordered missing/current ayahs into one display message.
    This preserves Quran order without making Unity show several old screens
    one after another and fall behind the imam.
    """
    safe_messages = [
        message
        for message in messages
        if message and message.get("text")
    ]

    if not safe_messages:
        return []

    last_message = safe_messages[-1]

    combined_text = "\n".join(
        str(message["text"]).strip()
        for message in safe_messages
        if str(message["text"]).strip()
    )

    if not combined_text:
        return []

    return [{
        "mode": "QURAN",
        "surah": last_message.get("surah"),
        "surah_name": last_message.get("surah_name"),
        "ayah": last_message.get("ayah"),
        "text": combined_text,
        "decision": decision,
        "safety": "SAFE_TO_DISPLAY",
        "score": score,
        "transcription": transcription
    }]


# =========================================================
# Sequential tracker
# =========================================================

class SequentialTracker:
    def __init__(self, max_forward_jump=1, resync_score=98):
        # Every prayer recitation starts with Al-Fatiha. Locking the server
        # to ayah 1 prevents the first Final result from starting at ayah 4
        # or later when Azure misses an earlier phrase.
        self.last_surah = 1
        self.last_ayah = 1
        self.last_display_text = None

        # Tracks the end of the last displayed word range inside a long ayah.
        # It is not used for short ayahs or for ayah-to-ayah Catch-up.
        self.last_word_end_index = None
        self.last_confirmed_at = 0.0

        # Shared opening letters such as الم, الر, طسم, and حم do not
        # identify one surah by themselves. Keep their candidate surahs
        # until the next confirmed ayah resolves the correct one.
        self.pending_opening = None
        self.pending_candidate_surahs = []

        # Live cursor follows strong Partial results without replacing the
        # confirmed Final cursor. This keeps continuous recitation moving even
        # when Azure does not emit a Final between every ayah.
        self.live_surah = 1
        self.live_ayah = 1
        self.live_display_text = None
        self.live_updated_at = 0.0

        self.max_forward_jump = max_forward_jump
        self.resync_score = resync_score

    def reset(self):
        # A new prayer session is locked to the beginning of Al-Fatiha.
        self.last_surah = 1
        self.last_ayah = 1
        self.last_display_text = None
        self.last_word_end_index = None
        self.last_confirmed_at = 0.0
        self.pending_opening = None
        self.pending_candidate_surahs = []
        self.live_surah = 1
        self.live_ayah = 1
        self.live_display_text = None
        self.live_updated_at = 0.0

    def get_preview_context(self):
        live_is_recent = (
            self.live_surah is not None
            and self.live_ayah is not None
            and (time.monotonic() - self.live_updated_at) <= 5.0
        )

        live_is_not_behind = (
            self.last_surah is None
            or self.last_ayah is None
            or self.live_surah != self.last_surah
            or self.live_ayah >= self.last_ayah
        )

        if live_is_recent and live_is_not_behind:
            return self.live_surah, self.live_ayah

        return self.last_surah, self.last_ayah

    def set_live_preview(self, surah, ayah, display_text):
        if surah is None or ayah is None:
            return

        # Never move the live cursor backwards from the confirmed position.
        if (
            self.last_surah == surah
            and self.last_ayah is not None
            and ayah < self.last_ayah
        ):
            return

        self.live_surah = int(surah)
        self.live_ayah = int(ayah)
        self.live_display_text = display_text
        self.live_updated_at = time.monotonic()

    def sync_live_to_confirmed(self):
        self.live_surah = self.last_surah
        self.live_ayah = self.last_ayah
        self.live_display_text = self.last_display_text
        self.live_updated_at = time.monotonic()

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

        # A previously displayed shared opening (for example الم or حم)
        # is resolved only when a safe ayah from one of its candidate
        # surahs is confirmed. This avoids guessing the surah too early.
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
            # Recovery مخصوص للصلاة بعد الفاتحة:
            # أحيانًا Azure يضيّع آخر آية من الفاتحة، فيبقى المتتبع
            # عند الآية 6 رغم أن الإمام بدأ السورة التالية فعلًا.
            # إذا كنا وصلنا قرب نهاية الفاتحة وجاءت مطابقة شديدة القوة
            # من سورة أخرى، نقبل الانتقال مباشرة بدون انتظار إضافي.
            overlap_count = int(
                best_match.get("overlap_count", 0)
            )

            strong_new_surah_evidence = (
                current_score >= 97
                and (
                    overlap_count >= 3
                    or (
                        current_score >= 99
                        and overlap_count >= 2
                    )
                )
            )

            if (
                self.last_surah == 1
                and self.last_ayah is not None
                and self.last_ayah >= 6
                and strong_new_surah_evidence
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

            # بعد انتهاء السورة السابقة، نسمح للإمام أن يبدأ
            # من أي آية مؤكدة في السورة الجديدة، وليس فقط الآية الأولى.
            #
            # لا نعوض الآيات التي تسبق أول آية مؤكدة؛ لأن الإمام
            # قد يكون بدأ فعلًا من منتصف السورة.
            if (
                self.is_current_surah_finished()
                and strong_new_surah_evidence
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

        # إذا رجع الإمام لآية سابقة لتصحيح القراءة،
        # نقبل الرجوع إذا كانت المطابقة قوية.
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
            overlap_count = int(
                best_match.get("overlap_count", 0)
            )

            fatiha_start_catch_up = (
                self.last_surah == 1
                and self.last_ayah == 1
                and current_ayah <= 4
                and current_score >= 98
                and overlap_count >= 2
            )

            small_safe_catch_up = (
                ayah_diff <= 2
                and current_score >= 90
                and overlap_count >= 3
            )

            large_safe_catch_up = (
                current_score >= self.resync_score
                and overlap_count >= 4
            )

            if (
                fatiha_start_catch_up
                or small_safe_catch_up
                or large_safe_catch_up
            ):
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None

                return {
                    "tracker_decision":
                        "ACCEPT_FORWARD_CATCH_UP",
                    "reason": (
                        "Strong same-surah evidence accepted for "
                        f"Catch-up. Jump={ayah_diff}, "
                        f"score={current_score}, "
                        f"overlap={overlap_count}"
                    ),
                    "display_text": display_text
                }

            return {
                "tracker_decision":
                    "KEEP_LAST_CONFIRMED",
                "reason": (
                    "Forward jump rejected. Expected ayah "
                    f"{self.last_ayah + 1}, "
                    f"but got ayah {current_ayah}. "
                    f"Score={current_score}, "
                    f"overlap={overlap_count}"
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
    """
    Handles all Quran opening-letter forms before the normal short-text gate.

    Returns None when the text is not an exact opening-letter alias. Otherwise
    it returns one or more SAFE_TO_DISPLAY messages.
    """
    canonical_opening = detect_quran_opening(chunk_text)

    if canonical_opening is None:
        return None

    # Surah Ash-Shura can arrive as one Azure result: "حم عسق".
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

    # Azure may split Ash-Shura into two results: "حم" then "عسق".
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

    # Shared opening letters are safe to display, but the server does not
    # guess which surah is being recited. The next confirmed ayah resolves it.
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
            "decision": "OPENING_LETTERS_PENDING_SURAH",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    # A unique opening identifies its surah immediately.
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

        pending_candidates.sort(
            key=lambda item: (
                item["score"],
                item["overlap_count"]
            ),
            reverse=True
        )

        if pending_candidates:
            best_pending = pending_candidates[0]

            if (
                best_pending["score"] >= 85
                and best_pending["overlap_count"] >= 2
            ):
                return best_pending

    best_candidate = candidates[0]

    can_leave_current_surah = (
        tracker.last_surah is not None
        and tracker.last_ayah is not None
        and (
            tracker.is_current_surah_finished()
            or (
                tracker.last_surah == 1
                and tracker.last_ayah >= 6
            )
        )
    )

    # Prefer a genuinely strong new-surah result before a weak coincidental
    # match inside the old surah.
    if (
        can_leave_current_surah
        and best_candidate["surah"] != tracker.last_surah
        and best_candidate["score"] >= 97
        and best_candidate["overlap_count"] >= 3
    ):
        return best_candidate

    if tracker.last_surah is not None:
        locked_candidates = [
            candidate
            for candidate in candidates
            if candidate["surah"] == tracker.last_surah
        ]

        locked_candidates.sort(
            key=lambda item: (
                item["score"],
                item["overlap_count"]
            ),
            reverse=True
        )

        if locked_candidates:
            best_locked = locked_candidates[0]

            if best_locked["score"] >= locked_surah_min_score:
                return best_locked

    if best_candidate["score"] >= min_score:
        return best_candidate

    return None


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

    # Shared opening letters restrict matching to their candidate surahs.
    if tracker.pending_candidate_surahs:
        if (
            surah in tracker.pending_candidate_surahs
            and score >= context_score
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Match confirmed by pending Quran "
                    "opening letters"
                ),
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": "Match is outside pending opening context",
            "best_score": score
        }

    # First confirmed normal ayah needs both confidence and Quran-word overlap.
    if tracker.last_surah is None or tracker.last_ayah is None:
        if score >= strict_score and overlap_count >= 2:
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": "Strong first match with Quran-word overlap",
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": "First match needs stronger evidence",
            "best_score": score
        }

    # Same-surah movement is evaluated before confidence can approve it.
    if surah == tracker.last_surah:
        ayah_diff = ayah - tracker.last_ayah

        if (
            ayah_diff == 0
            and score >= context_score
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Safe continuation or repeat inside current ayah, "
                    f"score={score}, overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            ayah_diff == 1
            and score >= context_score
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Expected next ayah accepted, "
                    f"score={score}, overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            tracker.last_surah == 1
            and tracker.last_ayah == 1
            and 1 < ayah_diff <= 3
            and ayah <= 4
            and score >= 98
            and overlap_count >= 2
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Initial Al-Fatiha Catch-up accepted with exact "
                    f"evidence, jump={ayah_diff}, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            1 < ayah_diff <= 2
            and score >= strict_score
            and overlap_count >= 3
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Small same-surah Catch-up accepted, "
                    f"jump={ayah_diff}, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            ayah_diff > 2
            and score >= resync_score
            and overlap_count >= 4
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Large same-surah resync accepted with very "
                    f"strong evidence, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        if (
            ayah_diff < 0
            and (
                (
                    abs(ayah_diff) <= 5
                    and score >= strict_score
                    and overlap_count >= 2
                )
                or (
                    score >= resync_score
                    and overlap_count >= 3
                )
            )
        ):
            return {
                "decision": "SAFE_TO_DISPLAY",
                "reason": (
                    "Strong backward repeat accepted, "
                    f"jump={ayah_diff}, score={score}, "
                    f"overlap={overlap_count}"
                ),
                "best_score": score
            }

        return {
            "decision": "DO_NOT_DISPLAY",
            "reason": (
                "Unsafe same-surah movement, "
                f"jump={ayah_diff}, score={score}, "
                f"overlap={overlap_count}"
            ),
            "best_score": score
        }

    # New-surah transitions require the same strong evidence used by tracker.
    strong_new_surah_evidence = (
        score >= 97
        and overlap_count >= 3
    )

    after_fatiha_context = (
        tracker.last_surah == 1
        and tracker.last_ayah >= 6
    )

    if (
        strong_new_surah_evidence
        and (
            tracker.is_current_surah_finished()
            or after_fatiha_context
        )
    ):
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": (
                "Strong new-surah evidence accepted after "
                "the current recitation context"
            ),
            "best_score": score
        }

    return {
        "decision": "DO_NOT_DISPLAY",
        "reason": (
            "Unexpected or weak surah change rejected, "
            f"score={score}, overlap={overlap_count}"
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


def _get_preview_phrase_from_row(
    chunk_text,
    row,
    max_words=8,
    min_match_words=2
):
    """
    Extracts the confirmed span using the database's already-normalized plain
    text, then maps the same indexes to the tashkeel display words.
    """
    official_norm_words = str(row["normalized_text"]).split()
    display_words = str(row["aya_text_tashkil"]).split()
    chunk_words = normalize_arabic(chunk_text).split()

    if not official_norm_words or not display_words or not chunk_words:
        return None

    matcher = SequenceMatcher(
        None,
        official_norm_words,
        chunk_words
    )

    match = matcher.find_longest_match(
        0,
        len(official_norm_words),
        0,
        len(chunk_words)
    )

    if match.size < min_match_words:
        return None

    start = match.a
    end = min(
        match.a + match.size,
        start + max_words,
        len(display_words)
    )

    if start >= end:
        return None

    return " ".join(display_words[start:end])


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


def _score_preview_window(
    normalized_input,
    input_words,
    first_row,
    second_row
):
    combined_plain = (
        str(first_row["aya_text_emlaey"]).strip()
        + " "
        + str(second_row["aya_text_emlaey"]).strip()
    ).strip()

    combined_display = (
        str(first_row["aya_text_tashkil"]).strip()
        + " "
        + str(second_row["aya_text_tashkil"]).strip()
    ).strip()

    combined_normalized = normalize_arabic(combined_plain)
    combined_words = combined_normalized.split()

    overlap_count = len(
        set(input_words).intersection(set(combined_words))
    )

    partial_score = fuzz.partial_ratio(
        normalized_input,
        combined_normalized
    )
    token_score = fuzz.token_set_ratio(
        normalized_input,
        combined_normalized
    )
    ratio_score = fuzz.ratio(
        normalized_input,
        combined_normalized
    )

    final_score = (
        partial_score * 0.68
        + token_score * 0.22
        + ratio_score * 0.10
    )

    return {
        "surah": int(second_row["sora"]),
        "surah_name": second_row["sora_name_ar"],
        "start_ayah": int(first_row["aya_no"]),
        "ayah": int(second_row["aya_no"]),
        "score": round(final_score, 2),
        "overlap_count": overlap_count,
        "display_text": combined_display
    }


def _find_cross_ayah_preview(
    chunk_text,
    normalized_input,
    input_words,
    context_surah,
    context_ayah
):
    """
    Detects a live Azure partial that crosses an ayah boundary.

    Each ayah is scored independently, then the two confirmed official Quran
    spans are joined in order. This avoids treating two ayahs as one long ayah
    and never invents words beyond the last recognized span.
    """
    if (
        context_surah is None
        or context_ayah is None
        or len(input_words) < 3
    ):
        return None

    rows = quran_df[
        (quran_df["sora"] == context_surah)
        & (quran_df["aya_no"] >= context_ayah)
        & (quran_df["aya_no"] <= context_ayah + 2)
    ].sort_values("aya_no")

    row_records = [row for _, row in rows.iterrows()]
    candidates = []

    for index in range(len(row_records) - 1):
        first_row = row_records[index]
        second_row = row_records[index + 1]

        first_ayah = int(first_row["aya_no"])
        second_ayah = int(second_row["aya_no"])

        if second_ayah != first_ayah + 1:
            continue

        first_score = _score_preview_candidate(
            normalized_input,
            input_words,
            first_row
        )
        second_score = _score_preview_candidate(
            normalized_input,
            input_words,
            second_row
        )

        first_phrase = _get_preview_phrase_from_row(
            chunk_text,
            first_row,
            max_words=8,
            min_match_words=2
        )
        second_phrase = _get_preview_phrase_from_row(
            chunk_text,
            second_row,
            max_words=8,
            min_match_words=2
        )

        if not first_phrase or not second_phrase:
            continue

        first_min_overlap = min(
            3,
            len(normalize_arabic(first_row["aya_text_emlaey"]).split())
        )
        second_min_overlap = min(
            3,
            len(normalize_arabic(second_row["aya_text_emlaey"]).split())
        )

        if (
            first_score["score"] < 72
            or second_score["score"] < 72
            or first_score["overlap_count"] < first_min_overlap
            or second_score["overlap_count"] < second_min_overlap
        ):
            continue

        combined_score = round(
            (
                float(first_score["score"])
                + float(second_score["score"])
            ) / 2.0,
            2
        )

        candidates.append({
            "surah": int(second_row["sora"]),
            "surah_name": second_row["sora_name_ar"],
            "start_ayah": first_ayah,
            "ayah": second_ayah,
            "score": combined_score,
            "overlap_count": (
                int(first_score["overlap_count"])
                + int(second_score["overlap_count"])
            ),
            "text": (
                str(first_phrase).strip()
                + "\n"
                + str(second_phrase).strip()
            )
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item["ayah"],
            item["score"],
            item["overlap_count"]
        ),
        reverse=True
    )

    return candidates[0]

def process_preview_text(chunk_text):
    """
    Fast live preview. It never changes the confirmed sequential tracker.

    The search window is deliberately small: current ayah through +2. A +2
    result is displayed only with strong multi-word evidence and includes the
    missing ayah first, so order is never reversed. Text spanning the end of
    one ayah and the start of the next is also supported.
    """
    if is_amin_only(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "PARTIAL_PRAYER_RESPONSE_BLOCKED",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    if contains_basmala(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": 1,
            "ayah": 1,
            "text": get_basmala_display(),
            "decision": "PARTIAL_BASMALA_PREVIEW",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    opening_messages = _preview_opening_message(chunk_text)

    if opening_messages is not None:
        return opening_messages

    normalized_full_input = normalize_arabic(chunk_text)
    full_input_words = normalized_full_input.split()

    # Azure Partials grow while the imam keeps reciting. Match only the newest
    # words so an old ayah at the beginning of the Partial cannot hold the
    # server back. The original full transcription is still returned in logs.
    if len(full_input_words) > 14:
        input_words = full_input_words[-14:]
        matching_text = " ".join(input_words)
        normalized_input = matching_text
    else:
        input_words = full_input_words
        matching_text = chunk_text
        normalized_input = normalized_full_input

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
    context_surah, context_ayah = tracker.get_preview_context()

    if tracker.pending_candidate_surahs:
        candidate_rows = quran_df[
            quran_df["sora"].isin(
                tracker.pending_candidate_surahs
            )
            & (quran_df["aya_no"] <= 4)
        ]
    elif (
        context_surah is not None
        and context_ayah is not None
    ):
        from_ayah = max(1, context_ayah)
        to_ayah = context_ayah + 2

        candidate_rows = quran_df[
            (quran_df["sora"] == context_surah)
            & (quran_df["aya_no"] >= from_ayah)
            & (quran_df["aya_no"] <= to_ayah)
        ]
    else:
        candidate_rows = quran_df[
            (quran_df["sora"] == 1)
            & (quran_df["aya_no"] == 2)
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
    selected_diff = None

    for candidate in contextual_candidates:
        overlap = int(candidate["overlap_count"])
        score = float(candidate["score"])
        candidate_normalized = normalize_arabic(
            candidate["plain_text"]
        )
        is_exact_ayah = normalized_input == candidate_normalized

        if context_ayah is None:
            ayah_diff = 0
        else:
            ayah_diff = candidate["ayah"] - context_ayah

        if tracker.pending_candidate_surahs:
            if score >= 88 and overlap >= 2:
                selected = candidate
                selected_diff = ayah_diff
                break
            continue

        if (
            ayah_diff == 0
            and score >= 82
            and overlap >= 2
        ):
            selected = candidate
            selected_diff = ayah_diff
            break

        if (
            tracker.last_surah == 1
            and tracker.last_ayah == 1
            and candidate["surah"] == 1
            and candidate["ayah"] == 2
            and len(input_words) >= 2
            and score >= 94
            and overlap >= 2
        ):
            selected = candidate
            selected_diff = ayah_diff
            break

        if (
            ayah_diff == 1
            and is_exact_ayah
            and score >= 97
        ):
            selected = candidate
            selected_diff = ayah_diff
            break

        # Sequence context is strong: tolerate Azure word corruption in the
        # immediately expected ayah instead of waiting for Final.
        if (
            ayah_diff == 1
            and len(input_words) >= 3
            and score >= 84
            and overlap >= 2
        ):
            selected = candidate
            selected_diff = ayah_diff
            break

        # Strong +2 recovery. It will return the missing ayah first.
        if (
            ayah_diff == 2
            and len(input_words) >= 4
            and score >= 82
            and overlap >= 4
        ):
            selected = candidate
            selected_diff = ayah_diff
            break

    # Handle speech that crosses an ayah boundary, e.g. the tail of ayah 6
    # followed by the start of ayah 7 in one Azure partial.
    cross_preview = None

    if (
        context_surah is not None
        and context_ayah is not None
    ):
        cross_preview = _find_cross_ayah_preview(
            matching_text,
            normalized_input,
            input_words,
            context_surah,
            context_ayah
        )

    if (
        cross_preview is not None
        and (
            selected is None
            or cross_preview["ayah"] > selected["ayah"]
            or cross_preview["score"]
                > selected["score"] + 1.5
        )
    ):
        tracker.set_live_preview(
            cross_preview["surah"],
            cross_preview["ayah"],
            cross_preview["text"].split("\n")[-1]
        )

        return [{
            "mode": "QURAN",
            "surah": cross_preview["surah"],
            "surah_name": cross_preview["surah_name"],
            "ayah": cross_preview["ayah"],
            "text": cross_preview["text"],
            "decision": "PARTIAL_CROSS_AYAH_PREVIEW",
            "safety": "SAFE_TO_DISPLAY",
            "score": cross_preview["score"],
            "transcription": chunk_text
        }]

    # After Al-Fatiha, a new-surah preview remains strict.
    if (
        selected is None
        and tracker.last_surah == 1
        and tracker.last_ayah is not None
        and tracker.last_ayah >= 7
        and len(input_words) >= 3
    ):
        global_result = locate_verse_from_db(
            chunk_text,
            min_score=96
        )
        global_candidate = global_result.get("best_match")

        if (
            global_candidate is not None
            and global_candidate["score"] >= 96
            and global_candidate["overlap_count"] >= 3
        ):
            selected = global_candidate
            selected_diff = None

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

    official_display = clean_display_text_for_recitation(
        selected["display_text"],
        chunk_text
    )

    selected_rows = quran_df[
        (quran_df["sora"] == selected["surah"])
        & (quran_df["aya_no"] == selected["ayah"])
    ]

    selected_row = (
        selected_rows.iloc[0]
        if not selected_rows.empty
        else None
    )

    display_text = (
        _get_preview_phrase_from_row(
            matching_text,
            selected_row,
            max_words=8,
            min_match_words=2
        )
        if selected_row is not None
        else get_preview_display_phrase(
            matching_text,
            official_display,
            max_words=8,
            min_match_words=2
        )
    )

    # For a forward ayah, show from its beginning only through the last Quran
    # word that the partial has reached. This repairs errors such as Azure
    # hearing "اعبدوا" instead of "إياك نعبد" without showing future words.
    if (
        selected_diff is not None
        and selected_diff > 0
    ):
        (
            confirmed_phrase,
            confirmed_start,
            confirmed_end
        ) = get_confirmed_display_phrase_with_span(
            matching_text,
            official_display,
            max_words=12,
            min_match_words=2
        )

        if confirmed_end is not None:
            official_words = official_display.split()
            display_text = " ".join(
                official_words[:confirmed_end]
            )

    if not display_text:
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "PARTIAL_MATCH_WITHOUT_SAFE_SPAN",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    # A strong +2 preview preserves order by displaying each missing ayah
    # before the current partial. The confirmed tracker still waits for Final.
    if (
        selected_diff == 2
        and context_surah == selected["surah"]
        and context_ayah is not None
    ):
        messages = get_missing_ayahs_for_display(
            surah=selected["surah"],
            from_ayah=context_ayah,
            to_ayah=selected["ayah"],
            current_display_text=display_text
        )

        tracker.set_live_preview(
            selected["surah"],
            selected["ayah"],
            display_text
        )

        return combine_catch_up_messages(
            messages,
            chunk_text,
            selected["score"],
            decision="PARTIAL_CATCH_UP_COMBINED"
        )

    tracker.set_live_preview(
        selected["surah"],
        selected["ayah"],
        display_text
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
# Whisper transcription
# =========================================================

def transcribe_quran_audio(audio_path):
    ensure_quran_audio_model_loaded()

    audio, _ = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    original_rms = float(
        np.sqrt(np.mean(np.square(audio)))
    )

    if original_rms < SILENCE_RMS_THRESHOLD:
        return "", original_rms

    # Raise quiet recitation audio by a bounded amount before Whisper.
    # This avoids amplifying background noise without limit.
    target_rms = 0.05
    max_gain = 8.0
    gain = min(
        max_gain,
        target_rms / max(original_rms, 1e-8)
    )

    audio = np.clip(
        audio * gain,
        -0.98,
        0.98
    )

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True
    )

    input_features = inputs.input_features.to(DEVICE)
    attention_mask = inputs.attention_mask.to(DEVICE)

    with torch.inference_mode():
        predicted_ids = model.generate(
            input_features,
            attention_mask=attention_mask,
            language="ar",
            task="transcribe",
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=1,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3
        )

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0].strip()

    return transcription, original_rms


# =========================================================
# Process one live chunk using the Colab pipeline
# =========================================================

def confirm_recent_live_preview_from_final(chunk_text):
    """Advance the confirmed cursor when a recent safe Partial already showed
    the correct ayah but Azure's Final contains a small word corruption.
    Nothing is displayed again; this only prevents the tracker from sticking.
    """
    if (
        tracker.live_surah is None
        or tracker.live_ayah is None
        or tracker.live_updated_at <= 0
        or (time.monotonic() - tracker.live_updated_at) > 5.0
    ):
        return None

    if (
        tracker.last_surah == tracker.live_surah
        and tracker.last_ayah is not None
        and tracker.live_ayah <= tracker.last_ayah
    ):
        return None

    rows = quran_df[
        (quran_df["sora"] == tracker.live_surah)
        & (quran_df["aya_no"] == tracker.live_ayah)
    ]

    if rows.empty:
        return None

    normalized_input = normalize_arabic(chunk_text)
    input_words = normalized_input.split()

    if len(input_words) < 3:
        return None

    candidate = _score_preview_candidate(
        normalized_input,
        input_words,
        rows.iloc[0]
    )

    forward_distance = (
        tracker.live_ayah - tracker.last_ayah
        if tracker.last_surah == tracker.live_surah
        and tracker.last_ayah is not None
        else 0
    )

    if (
        candidate["score"] < 78
        or candidate["overlap_count"] < 3
        or forward_distance > 3
    ):
        return None

    tracker.last_surah = tracker.live_surah
    tracker.last_ayah = tracker.live_ayah
    tracker.last_display_text = tracker.live_display_text
    tracker.last_word_end_index = len(
        (tracker.live_display_text or "").split()
    ) or None
    tracker.last_confirmed_at = time.monotonic()
    tracker.sync_live_to_confirmed()

    return {
        "mode": "QURAN",
        "surah": tracker.last_surah,
        "ayah": tracker.last_ayah,
        "text": None,
        "decision": "FINAL_CONFIRMED_FROM_LIVE_PARTIAL",
        "safety": "DO_NOT_DISPLAY",
        "score": candidate["score"],
        "transcription": chunk_text
    }


def process_chunk_text(chunk_text):
    """
    Processes one Final Azure result and returns ordered display messages.
    It preserves Catch-up and repeat behavior while never extending the
    current ayah beyond the last Quran word confirmed by Azure.
    """

    if is_amin_only(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "PRAYER_RESPONSE_BLOCKED",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    if contains_basmala(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": 1,
            "ayah": 1,
            "text": get_basmala_display(),
            "decision": "BASMALA_DISPLAY",
            "safety": "SAFE_TO_DISPLAY",
            "score": 100.0,
            "transcription": chunk_text
        }]

    opening_messages = process_quran_opening(chunk_text)

    if opening_messages is not None:
        tracker.last_confirmed_at = time.monotonic()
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
        previous_confirmed_at = tracker.last_confirmed_at

        tracker_result = tracker.check_transition(
            selected,
            "SAFE_TO_DISPLAY",
            display_phrase
        )
        tracker_decision = tracker_result["tracker_decision"]

        # An exact same short ayah is a real repeat only when it is not an
        # immediate duplicate response.
        if (
            previous_surah == selected["surah"]
            and previous_ayah == selected["ayah"]
        ):
            elapsed = time.monotonic() - previous_confirmed_at

            if elapsed < 1.2:
                tracker_decision = "FINAL_CONFIRM_NO_DISPLAY"
                tracker_result["tracker_decision"] = tracker_decision
                tracker_result["display_text"] = None
            else:
                tracker_decision = "ACCEPT_REPEAT"
                tracker_result["tracker_decision"] = tracker_decision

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
                to_ayah=selected["ayah"],
                current_display_text=display_phrase
            )

            if catch_up_messages:
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = selected["ayah"]
                tracker.last_display_text = display_phrase
                tracker.last_word_end_index = len(
                    display_phrase.split()
                )
                tracker.last_confirmed_at = time.monotonic()
                tracker.sync_live_to_confirmed()

                return combine_catch_up_messages(
                    catch_up_messages,
                    chunk_text,
                    selected["score"],
                    decision="CATCH_UP_COMBINED_DISPLAY"
                )

        if tracker_decision == "KEEP_LAST_CONFIRMED":
            final_safety = "DO_NOT_DISPLAY"
        elif tracker_decision == "FINAL_CONFIRM_NO_DISPLAY":
            final_safety = "DO_NOT_DISPLAY"
        else:
            final_safety = "SAFE_TO_DISPLAY"

        if final_safety == "SAFE_TO_DISPLAY":
            tracker.last_word_end_index = len(
                display_phrase.split()
            )
            tracker.last_confirmed_at = time.monotonic()
            tracker.sync_live_to_confirmed()

        message = build_quran_json(
            selected,
            tracker_result["display_text"],
            final_safety,
            tracker_decision
        )
        message["score"] = selected["score"]
        message["transcription"] = chunk_text

        return [message]

    if len(short_matches) > 1:
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "AMBIGUOUS_SHORT_AYAH_BLOCKED",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    if not is_reliable_chunk_text(chunk_text, min_words=2):
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "SKIPPED_UNRELIABLE_TEXT",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

    locator_result = locate_verse_from_db(
        chunk_text,
        min_score=85
    )
    selected = select_current_ayah(
        locator_result,
        min_score=90,
        locked_surah_min_score=80
    )

    if selected is None:
        live_confirmation = confirm_recent_live_preview_from_final(
            chunk_text
        )

        if live_confirmation is not None:
            return [live_confirmation]

        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "NO_CANDIDATES_KEEP_LAST",
            "safety": "DO_NOT_DISPLAY",
            "transcription": chunk_text
        }]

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

    (
        matched_phrase,
        matched_start,
        matched_end
    ) = get_confirmed_display_phrase_with_span(
        chunk_text,
        clean_display,
        max_words=12,
        min_match_words=2
    )

    if (
        safety_result["decision"] != "SAFE_TO_DISPLAY"
        or matched_phrase is None
        or matched_start is None
        or matched_end is None
    ):
        live_confirmation = confirm_recent_live_preview_from_final(
            chunk_text
        )

        if live_confirmation is not None:
            return [live_confirmation]

        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": None,
            "decision": "MATCH_WITHOUT_SAFE_WORD_SPAN",
            "safety": "DO_NOT_DISPLAY",
            "score": selected["score"],
            "transcription": chunk_text
        }]

    previous_surah = tracker.last_surah
    previous_ayah = tracker.last_ayah
    previous_word_end = tracker.last_word_end_index
    previous_confirmed_at = tracker.last_confirmed_at

    same_ayah = (
        previous_surah == selected["surah"]
        and previous_ayah == selected["ayah"]
    )
    forward_same_surah = (
        previous_surah == selected["surah"]
        and previous_ayah is not None
        and selected["ayah"] > previous_ayah
    )

    # For a newly detected later ayah in the same surah, include missed words
    # from its beginning only through the last confirmed word. For a new
    # surah, keep the actual matched location because the imam may begin from
    # the middle of an ayah.
    if forward_same_surah:
        display_start = 0
        display_end = matched_end
        display_phrase = " ".join(
            official_words[display_start:display_end]
        )
    else:
        display_start = matched_start
        display_end = matched_end
        display_phrase = matched_phrase

    tracker_result = tracker.check_transition(
        selected,
        safety_result["decision"],
        display_phrase
    )
    tracker_decision = tracker_result["tracker_decision"]

    if same_ayah:
        elapsed = time.monotonic() - previous_confirmed_at
        full_word_count = len(official_words)

        if previous_word_end is None:
            tracker_decision = "CONTINUE_SAME_AYAH"

        # A second Final arriving immediately without any new word progress
        # is a confirmation/overlap, not a real repeat.
        elif (
            matched_end <= previous_word_end
            and elapsed < 1.2
        ):
            tracker_decision = "FINAL_CONFIRM_NO_DISPLAY"
            display_phrase = None

        elif (
            matched_start == 0
            and matched_end >= full_word_count
            and previous_word_end >= full_word_count
        ):
            tracker_decision = "ACCEPT_REPEAT"

        elif matched_start < max(0, previous_word_end - 2):
            tracker_decision = "ACCEPT_INTRA_AYAH_REPEAT"
            # Follow the repeated location so continuation after the repeat
            # advances naturally from that point.
            display_phrase = matched_phrase

        elif matched_end > previous_word_end:
            tracker_decision = "CONTINUE_SAME_AYAH"
            continuation_start = min(
                previous_word_end,
                matched_end
            )
            display_phrase = " ".join(
                official_words[
                    continuation_start:matched_end
                ]
            )

            if not display_phrase:
                tracker_decision = "FINAL_CONFIRM_NO_DISPLAY"
                display_phrase = None

        else:
            tracker_decision = "ACCEPT_INTRA_AYAH_REPEAT"
            display_phrase = matched_phrase

        tracker_result["tracker_decision"] = tracker_decision
        tracker_result["display_text"] = display_phrase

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
            to_ayah=selected["ayah"],
            current_display_text=display_phrase
        )

        if catch_up_messages:
            tracker.last_surah = selected["surah"]
            tracker.last_ayah = selected["ayah"]
            tracker.last_display_text = display_phrase
            tracker.last_word_end_index = display_end
            tracker.last_confirmed_at = time.monotonic()
            tracker.sync_live_to_confirmed()

            return combine_catch_up_messages(
                catch_up_messages,
                chunk_text,
                selected["score"],
                decision="CATCH_UP_COMBINED_DISPLAY"
            )

    if tracker_decision in {
        "KEEP_LAST_CONFIRMED",
        "FINAL_CONFIRM_NO_DISPLAY"
    }:
        final_safety = "DO_NOT_DISPLAY"
    else:
        final_safety = "SAFE_TO_DISPLAY"

    if final_safety == "SAFE_TO_DISPLAY":
        if tracker_decision == "ACCEPT_INTRA_AYAH_REPEAT":
            tracker.last_word_end_index = display_end
        elif same_ayah:
            tracker.last_word_end_index = max(
                previous_word_end or 0,
                display_end
            )
        else:
            tracker.last_word_end_index = display_end

        tracker.last_display_text = display_phrase
        tracker.last_confirmed_at = time.monotonic()
        tracker.sync_live_to_confirmed()

    message = build_quran_json(
        selected,
        display_phrase,
        final_safety,
        tracker_decision
    )
    message["score"] = selected["score"]
    message["transcription"] = chunk_text

    return [message]


# =========================================================
# FastAPI server
# =========================================================

app = FastAPI(
    title="Quran Recognition Server",
    version="2.0.0"
)

model_lock = threading.Lock()


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running",
        "server_build": SERVER_BUILD,
        "audio_model_loaded": model is not None,
        "device": DEVICE,
        "ayahs_loaded": len(quran_df)
    }


@app.post("/reset-session")
def reset_session():
    tracker.reset()

    return {
        "success": True,
        "message": "Quran tracker session reset"
    }
class TextMatchRequest(BaseModel):
    text: str
    is_final: bool = True


@app.post("/match-text")
def match_text(request: TextMatchRequest):
    request_started_at = time.perf_counter()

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
                limit=6
            )

        # احتياط لو الدالة رجعت رسالة واحدة بدل قائمة
        if isinstance(messages, dict):
            messages = [messages]

        result = messages[-1] if messages else None

        server_processing_ms = round(
            (time.perf_counter() - request_started_at) * 1000,
            2
        )

        response = {
            "success": True,
            "server_build": SERVER_BUILD,
            "server_processing_ms": server_processing_ms,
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
async def upload_audio(audio: UploadFile = File(...)):
    request_start = time.perf_counter()
    temp_audio_path = (
        AUDIO_DIR /
        f"imam_chunk_{uuid.uuid4().hex}.wav"
    )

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

        with open(temp_audio_path, "wb") as audio_file:
            audio_file.write(audio_bytes)

        with model_lock:
            inference_start = time.perf_counter()

            transcription, rms = transcribe_quran_audio(
                temp_audio_path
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
                messages = process_chunk_text(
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
            "messages": messages
        }

        print("\n" + "-" * 60)
        print(f"Received: {audio.filename}")
        print(f"Size: {len(audio_bytes)} bytes")
        print(f"Audio RMS: {rms:.6f}")
        print(f"Transcription: {transcription}")
        print(f"Result: {result}")
        print(f"Messages count: {len(messages)}")
        print(f"Inference time: {inference_seconds:.2f} seconds")
        print(f"Total time: {total_seconds:.2f} seconds")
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

    finally:
        try:
            if temp_audio_path.exists():
                temp_audio_path.unlink()
        except Exception as cleanup_error:
            print(
                "Temporary audio cleanup error:",
                cleanup_error
            )

