from pathlib import Path
import re
import sqlite3
import threading
import time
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


# =========================================================
# Load model once
# =========================================================

print(f"Loading Quran Whisper model on: {DEVICE}")

processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE)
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
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None

        # Tracks the end of the last displayed word range inside a long ayah.
        # It is not used for short ayahs or for ayah-to-ayah Catch-up.
        self.last_word_end_index = None

        self.max_forward_jump = max_forward_jump
        self.resync_score = resync_score

    def reset(self):
        self.last_surah = None
        self.last_ayah = None
        self.last_display_text = None
        self.last_word_end_index = None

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

        if self.last_surah is None:
            self.last_surah = current_surah
            self.last_ayah = current_ayah
            self.last_display_text = display_text
            self.last_word_end_index = None

            return {
                "tracker_decision": "ACCEPT_FIRST_MATCH",
                "reason": "First confirmed ayah, surah locked",
                "display_text": display_text
            }

        if current_surah != self.last_surah:
            # بعد انتهاء السورة السابقة، نسمح للإمام أن يبدأ
            # من أي آية مؤكدة في السورة الجديدة، وليس فقط الآية الأولى.
            #
            # لا نعوض الآيات التي تسبق أول آية مؤكدة؛ لأن الإمام
            # قد يكون بدأ فعلًا من منتصف السورة.
            if (
                self.is_current_surah_finished()
                and current_score >= 90
            ):
                previous_surah = self.last_surah

                self.last_surah = current_surah
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None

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

    if score >= strict_score:
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": "High confidence match",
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
# Whisper transcription
# =========================================================

def transcribe_quran_audio(audio_path):
    audio, _ = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    rms = float(np.sqrt(np.mean(np.square(audio))))

    if rms < SILENCE_RMS_THRESHOLD:
        return "", rms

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

    return transcription, rms


# =========================================================
# Process one live chunk using the Colab pipeline
# =========================================================

def process_chunk_text(chunk_text):
    """
    Processes one transcription and always returns a list of display messages.

    Usually the list contains one message. During Catch-up, it contains every
    missing ayah in order, ending with the newly detected ayah.
    """

    # 1. Basmala
    if contains_basmala(chunk_text):
        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": get_basmala_display(),
            "decision": "BASMALA_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        }]

    # 2. Very short ayahs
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

        # إذا قفزنا أكثر من آية داخل السورة نفسها،
        # نرسل الآيات الفائتة بالترتيب.
        if (
            previous_surah is not None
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
                tracker.last_surah = selected["surah"]
                tracker.last_ayah = selected["ayah"]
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

        return [message]

    if len(short_matches) > 1:
        return [{
            "mode": "QURAN",
            "surah": None,
            "ayah": None,
            "text": short_matches[0]["display_text"],
            "decision": "AMBIGUOUS_SHORT_AYAH_DISPLAY",
            "safety": "SAFE_TO_DISPLAY"
        }]

    # 3. Unreliable text
    if not is_reliable_chunk_text(chunk_text, min_words=2):
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": tracker.last_display_text,
            "decision": "SKIPPED_UNRELIABLE_TEXT",
            "safety": "DO_NOT_DISPLAY"
        }]

    # 4. Database matching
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
        return [{
            "mode": "QURAN",
            "surah": tracker.last_surah,
            "ayah": tracker.last_ayah,
            "text": tracker.last_display_text,
            "decision": "NO_CANDIDATES_KEEP_LAST",
            "safety": "DO_NOT_DISPLAY"
        }]

    # 5. Safety gate and display phrase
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

    # 6. Catch-up:
    # When a safe result jumps forward within the same surah, return every
    # missing ayah in order, including the newly detected ayah.
    if (
        safety_result["decision"] == "SAFE_TO_DISPLAY"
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
            tracker.last_surah = selected["surah"]
            tracker.last_ayah = selected["ayah"]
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

        messages = process_chunk_text(
            received_text
        )

        # احتياط لو الدالة رجعت رسالة واحدة بدل قائمة
        if isinstance(messages, dict):
            messages = [messages]

        result = messages[-1] if messages else None

        response = {
            "success": True,
            "received_text": received_text,
            "result": result,
            "messages": messages
        }

        print("\n" + "-" * 60)
        print("Received Azure text:", received_text)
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
        print(f"Transcription: {transcription}")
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
