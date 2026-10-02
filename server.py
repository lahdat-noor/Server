# VERSION 3.8.0 - CACHE-AWARE ENCODER + RNNT STARTUP HISTORY BOOTSTRAP + RNNT PARTIAL STREAMING
# Goal: recover the first utterance/ayah without changing Unity transport, WebSocket, Quran matcher, or broadcast code.
from pathlib import Path
import asyncio
import copy
import re
import sqlite3
import threading
import time
import unicodedata
import os
import io
import json
import uuid
import struct
import traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from rapidfuzz import fuzz
from difflib import SequenceMatcher

import nemo.collections.asr as nemo_asr
from nemo.core.classes import typecheck
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf, open_dict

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
FIRST_MATCH_MIN_SCORE = 92
FIRST_MATCH_MIN_OVERLAP = 2

# =========================================================
# Load & Configure FastConformer Quran Model for model-card encoder cache streaming
# =========================================================
print("Loading FastConformer Quran model for cache-aware encoder + RNNT startup-history bootstrap...")

MODEL_REPO_ID = "mohammed/fastconformer-quran-ar"
MODEL_FILENAME = "phase3_full/phase3_full_wer0.0014.nemo"
SAMPLE_RATE = 16000
STREAM_CHUNK_SECONDS = 1.6
STREAM_CHUNK_SAMPLES = int(SAMPLE_RATE * STREAM_CHUNK_SECONDS)

# Unity now sends small transport frames. The server buffers them into the model's
# required 1.6 s cache-aware ASR steps. A short pre-roll keeps the first phonemes.
TRANSPORT_FRAME_SECONDS = 0.08
TRANSPORT_FRAME_SAMPLES = int(SAMPLE_RATE * TRANSPORT_FRAME_SECONDS)
PRE_ROLL_SECONDS = 0.08
PRE_ROLL_SAMPLES = int(SAMPLE_RATE * PRE_ROLL_SECONDS)
SPEECH_ONSET_MIN_RMS = 0.008
SPEECH_ONSET_NOISE_MULTIPLIER = 2.5
SPEECH_ONSET_MAX_THRESHOLD = 0.04

# v3.8 startup-only recovery. The model card documents a 1.6 s minimum encoder chunk.
# The first live RNNT steps were blank in v3.7, while later RNNT updates were clean.
# To recover the beginning without re-encoding audio, v3.8 temporarily re-decodes the
# accumulated *encoded* history for the first few model steps. The regular RNNT partial
# stream keeps running in parallel and becomes the efficient long-running path.
STARTUP_HISTORY_RNNT_STEPS = max(1, int(os.getenv("STARTUP_HISTORY_RNNT_STEPS", "6")))
ENABLE_STARTUP_HISTORY_RNNT = os.getenv("ENABLE_STARTUP_HISTORY_RNNT", "1").strip().lower() not in {"0", "false", "off", "no"}
ENABLE_MODEL_WARMUP = os.getenv("ENABLE_MODEL_WARMUP", "1").strip().lower() not in {"0", "false", "off", "no"}

# =========================================================
# Streaming diagnostics / transport protocol
# =========================================================

STREAM_DIAGNOSTICS = os.getenv("STREAM_DIAGNOSTICS", "1").strip().lower() not in {"0", "false", "off", "no"}
DIAG_EVERY_TRANSPORT_FRAME = os.getenv("DIAG_EVERY_TRANSPORT_FRAME", "1").strip().lower() not in {"0", "false", "off", "no"}
TRANSPORT_MAGIC = b"LN01"
TRANSPORT_HEADER_STRUCT = struct.Struct("<4siq")  # magic, sequence(int32), client enqueue unix-ms(int64)
AUDIO_QUEUE_MAX_FRAMES = int(os.getenv("AUDIO_QUEUE_MAX_FRAMES", "500"))
MATCH_QUEUE_MAX_ITEMS = int(os.getenv("MATCH_QUEUE_MAX_ITEMS", "64"))
NEW_SURAH_MIN_SCORE = 95
NEW_SURAH_MIN_OVERLAP = 2


def _diag_value(value):
    if isinstance(value, float):
        if not np.isfinite(value):
            return "nan"
        return f"{value:.1f}"
    if isinstance(value, str):
        value = value.replace("\n", " ").strip()
        return value if len(value) <= 180 else value[:177] + "..."
    return str(value)


def diag(event, session_id="-", **fields):
    """Structured one-line diagnostics for Hugging Face Space logs."""
    if not STREAM_DIAGNOSTICS:
        return
    stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    parts = [f"{key}={_diag_value(value)}" for key, value in fields.items() if value is not None]
    suffix = " | " + " ".join(parts) if parts else ""
    print(f"{stamp} [LN:{event}] session={session_id}{suffix}", flush=True)


def parse_transport_packet(data, fallback_sequence):
    """Accept v3.3 framed packets and remain backward compatible with raw float32 PCM."""
    sequence = fallback_sequence
    client_unix_ms = None
    payload = data
    protocol = "raw-f32"

    if len(data) >= TRANSPORT_HEADER_STRUCT.size and data[:4] == TRANSPORT_MAGIC:
        magic, sequence, client_unix_ms = TRANSPORT_HEADER_STRUCT.unpack_from(data, 0)
        payload = data[TRANSPORT_HEADER_STRUCT.size:]
        protocol = "LN01"

    if len(payload) % 4 != 0:
        raise ValueError(f"Malformed float32 PCM payload: {len(payload)} bytes")

    audio = np.frombuffer(payload, dtype=np.float32).copy()
    return int(sequence), client_unix_ms, audio, protocol

try:
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME
    )

    # The model card identifies this checkpoint as EncDecHybridRNNTCTCBPE.
    # Restore through that concrete class so the RNNT streaming helpers are available.
    recognizer_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recognizer_model = recognizer_model.to(device)

    # Official model-card loading order for cache-aware streaming.
    # Step 1: reset convolution padding to symmetric before switching modes.
    for layer in recognizer_model.encoder.layers:
        if hasattr(layer, "conv") and hasattr(layer.conv, "conv"):
            conv = layer.conv.conv
            kernel_size = conv.kernel_size[0] if isinstance(conv.kernel_size, tuple) else conv.kernel_size
            conv.padding = ((kernel_size - 1) // 2, (kernel_size - 1) // 2)

    # Step 2: fully-causal local attention.
    recognizer_model.change_attention_model(
        self_attention_model="rel_pos_local_attn",
        att_context_size=[128, 0],
    )
    with open_dict(recognizer_model.cfg):
        recognizer_model.cfg.encoder.conv_context_size = "causal"

    # Step 3: causal convolution padding.
    for layer in recognizer_model.encoder.layers:
        if hasattr(layer, "conv") and hasattr(layer.conv, "conv"):
            conv = layer.conv.conv
            kernel_size = conv.kernel_size[0] if isinstance(conv.kernel_size, tuple) else conv.kernel_size
            conv.padding = (kernel_size - 1, 0)

    # Step 4: keep the model-card RNNT greedy configuration intact, but v3.6
    # performs live incremental decoding through the model's auxiliary CTC head.
    # This avoids the RNNT wrapper state path that produced AssertionError in v3.5
    # while preserving the same encoder, WebSocket API, Quran matcher, and transport.
    decoding_cfg = OmegaConf.structured(recognizer_model.cfg.decoding)
    OmegaConf.set_struct(decoding_cfg, False)
    decoding_cfg.strategy = "greedy"
    decoding_cfg.greedy.max_symbols = 10
    decoding_cfg.greedy.use_cuda_graph_decoder = False
    recognizer_model.change_decoding_strategy(decoding_cfg, decoder_type="rnnt")

    # Refresh encoder streaming parameters after the causal-mode changes.
    if hasattr(recognizer_model.encoder, "setup_streaming_params"):
        recognizer_model.encoder.setup_streaming_params()

    recognizer_model.eval()

    if not hasattr(recognizer_model, "ctc_decoder"):
        raise RuntimeError("Hybrid checkpoint does not expose ctc_decoder; v3.7 requires the auxiliary CTC head")
    if not hasattr(recognizer_model, "tokenizer"):
        raise RuntimeError("Hybrid checkpoint does not expose a tokenizer")

    # Follow NeMo streaming inference practice: use the checkpoint's own preprocessor,
    # disable dither/padding only, and do NOT replace its normalization configuration.
    try:
        recognizer_model.preprocessor.featurizer.dither = 0.0
        recognizer_model.preprocessor.featurizer.pad_to = 0
    except Exception:
        # Some NeMo versions expose these directly on the preprocessor config/module.
        pass

    pre_cfg = recognizer_model.cfg.preprocessor
    diag(
        "STREAMING_PREPROCESSOR_READY",
        "BOOT",
        source="model.preprocessor",
        dither=getattr(getattr(recognizer_model.preprocessor, "featurizer", None), "dither", getattr(pre_cfg, "dither", None)),
        pad_to=getattr(getattr(recognizer_model.preprocessor, "featurizer", None), "pad_to", getattr(pre_cfg, "pad_to", None)),
        normalize=getattr(pre_cfg, "normalize", None),
        features=getattr(pre_cfg, "features", None),
        decoder="rnnt_startup_history_then_partial_ctc_fallback",
    )

    print(
        "NeMo FastConformer loaded in encoder-cache + RNNT startup-bootstrap mode | "
        f"device={device} | chunk={STREAM_CHUNK_SECONDS:.1f}s ({STREAM_CHUNK_SAMPLES} samples)"
    )
    streaming_cfg = getattr(recognizer_model.encoder, "streaming_cfg", None)
    diag(
        "SERVER_MODEL_READY",
        "BOOT",
        model=MODEL_REPO_ID,
        device=str(device),
        sample_rate=SAMPLE_RATE,
        model_chunk_ms=STREAM_CHUNK_SECONDS * 1000.0,
        transport_frame_ms=TRANSPORT_FRAME_SECONDS * 1000.0,
        pre_roll_ms=PRE_ROLL_SECONDS * 1000.0,
        att_context=getattr(recognizer_model.encoder, "att_context_size", None),
        pre_encode_cache=getattr(streaming_cfg, "pre_encode_cache_size", None) if streaming_cfg is not None else None,
        drop_extra=getattr(streaming_cfg, "drop_extra_pre_encoded", None) if streaming_cfg is not None else None,
        diagnostics=STREAM_DIAGNOSTICS,
        streaming_decoder="rnnt_startup_history_then_partial_ctc_fallback",
        encoder_api="encoder.cache_aware_stream_step",
    )
except Exception as e:
    print(f"Error loading/configuring FastConformer streaming model: {e}")
    raise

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
diag("QURAN_DB_READY", "BOOT", ayahs=len(quran_df), db=str(DB_PATH))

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

# Precompute immutable matching records once. This removes pandas.iterrows() from
# the hot path, which was costing hundreds of milliseconds on first-surah search.
QURAN_MATCH_RECORDS = []
QURAN_MATCH_RECORDS_BY_SURAH = {}
for row in quran_df.itertuples(index=False):
    normalized_text = str(row.normalized_text)
    words = normalized_text.split()
    record = {
        "surah": int(row.sora),
        "surah_name": row.sora_name_ar,
        "ayah": int(row.aya_no),
        "normalized_text": normalized_text,
        "word_set": frozenset(words),
        "word_count": len(words),
        "plain_text": row.aya_text_emlaey,
        "display_text": row.aya_text_tashkil,
    }
    QURAN_MATCH_RECORDS.append(record)
    QURAN_MATCH_RECORDS_BY_SURAH.setdefault(record["surah"], []).append(record)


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

    if not normalized_input or not input_words:
        return {"status": "NO_CANDIDATES", "best_match": None, "top_candidates": []}

    if allowed_surahs:
        candidate_records = []
        for surah_number in allowed_surahs:
            candidate_records.extend(QURAN_MATCH_RECORDS_BY_SURAH.get(int(surah_number), ()))
    else:
        candidate_records = QURAN_MATCH_RECORDS

    candidates = []
    required_overlap = 1 if len(input_words) <= 2 else 2

    for record in candidate_records:
        ayah_no = record["ayah"]
        if min_ayah is not None and ayah_no < int(min_ayah):
            continue
        if max_ayah is not None and ayah_no > int(max_ayah):
            continue

        if record["word_count"] <= 2 and len(input_words) > 3:
            continue

        overlap_count = len(input_word_set.intersection(record["word_set"]))
        if overlap_count < required_overlap:
            continue

        ayah_text = record["normalized_text"]
        partial_score = fuzz.partial_ratio(normalized_input, ayah_text)
        token_score = fuzz.token_set_ratio(normalized_input, ayah_text)
        final_score = (partial_score * 0.6) + (token_score * 0.4)

        candidates.append({
            "surah": record["surah"],
            "surah_name": record["surah_name"],
            "ayah": ayah_no,
            "score": round(final_score, 2),
            "partial_score": round(partial_score, 2),
            "token_score": round(token_score, 2),
            "overlap_count": overlap_count,
            "plain_text": record["plain_text"],
            "display_text": record["display_text"],
        })

    if not candidates:
        return {"status": "NO_CANDIDATES", "best_match": None, "top_candidates": []}

    candidates.sort(key=lambda item: (item["score"], item["overlap_count"]), reverse=True)
    best = candidates[0]
    status = "MATCH_FOUND" if best["score"] >= min_score else "NO_CONFIDENT_MATCH"
    return {"status": status, "best_match": best, "top_candidates": candidates[:10]}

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
            max_ayah=(tracker.last_ayah + MAX_AYAH_CATCH_UP_GAP)
        )

        may_start_new_surah = (
            tracker.is_current_surah_finished() or (tracker.last_surah == 1 and tracker.last_ayah >= 6)
        )

        if contextual_result["status"] == "MATCH_FOUND":
            return contextual_result

        if not may_start_new_surah:
            return contextual_result

    return locate_verse_from_db(transcribed_text, min_score=min_score)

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
        return int(rows["aya_no"].max()) if not rows.empty else None

    def is_current_surah_finished(self):
        if self.last_surah is None or self.last_ayah is None:
            return False
        final_ayah = self.get_last_ayah_in_surah(self.last_surah)
        return False if final_ayah is None else self.last_ayah >= final_ayah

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

            return {
                "tracker_decision": "ACCEPT_FIRST_MATCH",
                "reason": "First confirmed ayah, surah locked",
                "display_text": display_text
            }

        if current_surah != self.last_surah:
            current_overlap = int(best_match.get("overlap_count", 0) or 0)

            if (
                self.last_surah == 1
                and self.last_ayah is not None
                and self.last_ayah >= 6
                and current_score >= NEW_SURAH_MIN_SCORE
                and current_overlap >= NEW_SURAH_MIN_OVERLAP
            ):
                previous_surah = self.last_surah
                self.last_surah = current_surah
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                self.clear_pending_opening()

                return {
                    "tracker_decision": "ACCEPT_NEW_SURAH_AFTER_FATIHA_RECOVERY",
                    "reason": f"High-confidence new surah accepted after Fatiha from surah {previous_surah} to {current_surah}",
                    "display_text": display_text
                }

            if (
                self.is_current_surah_finished()
                and current_score >= NEW_SURAH_MIN_SCORE
                and current_overlap >= NEW_SURAH_MIN_OVERLAP
            ):
                previous_surah = self.last_surah
                self.last_surah = current_surah
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                self.clear_pending_opening()

                return {
                    "tracker_decision": "ACCEPT_NEW_SURAH_FROM_ANY_AYAH",
                    "reason": f"New surah accepted after finishing surah {previous_surah}, starting from ayah {current_ayah}",
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": f"Unexpected surah change rejected: {self.last_surah} -> {current_surah}",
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
                "tracker_decision": "ACCEPT_FORWARD_GAP_FOR_CATCH_UP",
                "reason": f"Small forward gap accepted for Catch-up. Moved by {ayah_diff} ayahs",
                "display_text": display_text
            }

        if ayah_diff < 0:
            backward_distance = abs(ayah_diff)
            if (backward_distance <= 5 and current_score >= 90) or current_score >= 98:
                self.last_ayah = current_ayah
                self.last_display_text = display_text
                self.last_word_end_index = None
                return {
                    "tracker_decision": "ACCEPT_BACKWARD_REPEAT",
                    "reason": f"Imam repeated a previous ayah. Backward by {backward_distance}",
                    "display_text": display_text
                }

            return {
                "tracker_decision": "KEEP_LAST_CONFIRMED",
                "reason": f"Backward jump rejected due to low confidence. Dist={backward_distance}, score={current_score}",
                "display_text": self.last_display_text
            }

        return {
            "tracker_decision": "KEEP_LAST_CONFIRMED",
            "reason": f"Forward jump rejected. Expected ayah {self.last_ayah + 1}, got {current_ayah}",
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

    surah_rows = quran_df[quran_df["sora"] == confirmed_surah]
    surah_name = surah_rows.iloc[0]["sora_name_ar"] if not surah_rows.empty else None

    return [{
        "mode": "QURAN", "surah": confirmed_surah, "surah_name": surah_name, "ayah": 1,
        "text": display_text, "display_text": display_text, "canonical_text": display_text,
        "matched_start_word": 0, "matched_end_word": 1, "display_mode": "FULL_AYAH",
        "decision": "OPENING_LETTERS_CONFIRMED", "safety": "SAFE_TO_DISPLAY", "score": 100.0, "transcription": chunk_text
    }]

def select_current_ayah(locator_result, min_score=80, locked_surah_min_score=70):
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
            best_locked = locked_candidates[0]
            if best_locked["score"] >= locked_surah_min_score:
                return best_locked

    best_candidate = candidates[0]
    return best_candidate if best_candidate["score"] >= min_score else best_candidate

def contextual_safety_gate(selected_match, strict_score=85, context_score=75, resync_score=95):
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

        if ayah_diff < 0 and score >= strict_score and overlap_count >= 1:
            return {"decision": "SAFE_TO_DISPLAY", "reason": f"Possible imam repetition with evidence, score={score}", "best_score": score}

        return {"decision": "DO_NOT_DISPLAY", "reason": f"Unsafe movement inside locked surah, diff={ayah_diff}, score={score}", "best_score": score}

    if score >= NEW_SURAH_MIN_SCORE and overlap_count >= NEW_SURAH_MIN_OVERLAP:
        return {
            "decision": "SAFE_TO_DISPLAY",
            "reason": f"Strong new-surah evidence: score={score}, overlap={overlap_count}",
            "best_score": score,
        }

    return {
        "decision": "DO_NOT_DISPLAY",
        "reason": (
            f"New-surah transition needs stronger evidence: score={score}, "
            f"overlap={overlap_count}, required_score={NEW_SURAH_MIN_SCORE}, "
            f"required_overlap={NEW_SURAH_MIN_OVERLAP}"
        ),
        "best_score": score,
    }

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
    if contains_basmala(chunk_text):
        basmala_text = get_basmala_display()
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

        tracker_result = tracker.check_transition(selected, "SAFE_TO_DISPLAY", display_phrase)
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
        message["safety_reason"] = "Exact short ayah match" if final_safety == "SAFE_TO_DISPLAY" else "Short ayah transition rejected"
        message["tracker_reason"] = tracker_result.get("reason", "")
        return [message]

    if len(short_matches) > 1:
        return ensure_message_diagnostics([{
            "mode": "QURAN", "surah": None, "ayah": None, "text": short_matches[0]["display_text"],
            "decision": "AMBIGUOUS_SHORT_AYAH_DISPLAY", "safety": "SAFE_TO_DISPLAY",
            "safety_reason": "Exact short Quran text is safe to display", "tracker_reason": "Ambiguous short text"
        }], chunk_text)

    locator_result = locate_verse_with_tracker_context(chunk_text, min_score=75)
    selected = select_current_ayah(locator_result, min_score=80, locked_surah_min_score=70)

    if selected is None:
        return ensure_message_diagnostics([{
            "mode": "QURAN", "surah": None, "ayah": None, "text": None,
            "decision": "NO_CANDIDATES_KEEP_LAST", "safety": "DO_NOT_DISPLAY",
            "last_confirmed_surah": tracker.last_surah, "last_confirmed_ayah": tracker.last_ayah,
            "last_confirmed_text": tracker.last_display_text, "safety_reason": "No candidate passed filters",
            "tracker_reason": "Tracker state preserved"
        }], chunk_text)

    safety_result = contextual_safety_gate(selected, strict_score=85, context_score=75, resync_score=95)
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

    tracker_result = tracker.check_transition(selected, safety_result["decision"], display_phrase)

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

app = FastAPI(title="Quran Recognition & Tracking Server", version="3.8.0-startup-rnnt-bootstrap")
model_lock = threading.Lock()
tracker_lock = threading.Lock()


def _warmup_streaming_model_once():
    """Warm kernels/decoder without touching any live WebSocket session state."""
    if not ENABLE_MODEL_WARMUP:
        diag("MODEL_WARMUP_SKIPPED", "BOOT", enabled=False)
        return
    started = time.perf_counter()
    try:
        zeros = torch.zeros((1, STREAM_CHUNK_SAMPLES), device=device, dtype=torch.float32)
        zero_len = torch.tensor([STREAM_CHUNK_SAMPLES], device=device, dtype=torch.long)
        with model_lock, torch.inference_mode():
            p0 = time.perf_counter()
            processed, processed_len = recognizer_model.preprocessor(input_signal=zeros, length=zero_len)
            pre_ms = (time.perf_counter() - p0) * 1000.0
            e0 = time.perf_counter()
            encoded, encoded_len, _, _, _ = recognizer_model.encoder.cache_aware_stream_step(
                processed_signal=processed,
                processed_signal_length=processed_len,
                cache_last_channel=None,
                cache_last_time=None,
                cache_last_channel_len=None,
                keep_all_outputs=False,
            )
            enc_ms = (time.perf_counter() - e0) * 1000.0
            r0 = time.perf_counter()
            recognizer_model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_len,
                return_hypotheses=True,
                partial_hypotheses=None,
            )
            rnnt_ms = (time.perf_counter() - r0) * 1000.0
        diag(
            "MODEL_WARMUP_DONE",
            "BOOT",
            total_ms=(time.perf_counter() - started) * 1000.0,
            preprocess_ms=pre_ms,
            encoder_ms=enc_ms,
            rnnt_ms=rnnt_ms,
        )
    except Exception as exc:
        # Warmup is an optimization only. Never prevent the server from starting.
        diag("MODEL_WARMUP_ERROR", "BOOT", error=f"{type(exc).__name__}: {exc}")
        print(f"[LN:MODEL_WARMUP_TRACEBACK]\n{traceback.format_exc()}", flush=True)


_warmup_streaming_model_once()


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Quran server is running with cache-aware encoder + RNNT startup-history bootstrap",
        "streaming_mode": "CACHE_AWARE_ENCODER_RNNT_STARTUP_BOOTSTRAP",
        "stream_chunk_seconds": STREAM_CHUNK_SECONDS,
        "sample_rate": SAMPLE_RATE,
        "device": str(device),
        "ayahs_loaded": len(quran_df),
        "version": "3.8.0",
        "diagnostics": STREAM_DIAGNOSTICS,
        "pre_roll_ms": PRE_ROLL_SECONDS * 1000.0,
        "startup_history_rnnt_steps": STARTUP_HISTORY_RNNT_STEPS,
        "startup_history_rnnt_enabled": ENABLE_STARTUP_HISTORY_RNNT,
        "model_warmup_enabled": ENABLE_MODEL_WARMUP,
    }


@app.post("/reset-session")
def reset_session():
    # Quran tracker state is global in the existing project architecture.
    # FastConformer cache state is per WebSocket connection and starts clean on connect.
    with tracker_lock:
        tracker.reset()
    diag("TRACKER_RESET", "HTTP")
    return {"success": True, "message": "Quran tracker session reset successfully", "version": "3.8.0"}


def _hypothesis_text(value):
    """Extract plain text from NeMo strings/Hypothesis/list return values."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        value = value[0]
    if hasattr(value, "text"):
        return str(value.text or "").strip()
    return str(value).strip()


def _normalize_word_for_diff(word):
    return normalize_arabic(word)


def _extract_incremental_text(previous_text, current_text):
    """Return only the newly emitted/revised tail from cumulative streaming text."""
    previous_text = (previous_text or "").strip()
    current_text = (current_text or "").strip()

    if not current_text:
        return ""
    if not previous_text:
        return current_text
    if current_text == previous_text:
        return ""

    previous_words = previous_text.split()
    current_words = current_text.split()
    common = 0
    limit = min(len(previous_words), len(current_words))

    while common < limit:
        if _normalize_word_for_diff(previous_words[common]) != _normalize_word_for_diff(current_words[common]):
            break
        common += 1

    # Normal cumulative extension: only send the new suffix to Quran matching.
    if common == len(previous_words):
        return " ".join(current_words[common:]).strip()

    # A decoder may revise a recent word. Re-send a small revised tail rather than the whole stream.
    start = max(0, common - 2)
    return " ".join(current_words[start:]).strip()


class LiveAudioAssembler:
    """
    Convert small transport frames into non-overlapping 1.6 s model steps.

    Speech onset is detected only once at the beginning of a session. Natural pauses
    after onset never reset the NeMo caches. A short pre-roll is retained so the first
    phonemes are not clipped.
    """

    def __init__(self):
        self.pre_roll = np.empty(0, dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)
        self.speech_started = False
        self.speech_onset_monotonic = None
        self.speech_onset_transport_seq = None
        self.speech_onset_client_unix_ms = None
        self.noise_floor = 0.001
        self.last_vad_threshold = SPEECH_ONSET_MIN_RMS
        self.total_received_samples = 0
        self.asr_chunk_index = 0

    def _update_pre_roll(self, frame):
        if self.pre_roll.size == 0:
            self.pre_roll = frame.copy()
        else:
            self.pre_roll = np.concatenate((self.pre_roll, frame))
        if self.pre_roll.size > PRE_ROLL_SAMPLES:
            self.pre_roll = self.pre_roll[-PRE_ROLL_SAMPLES:]

    def add_frame(self, frame, frame_received_monotonic=None, transport_seq=None, client_unix_ms=None):
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame_received_monotonic is None:
            frame_received_monotonic = time.perf_counter()

        if frame.size == 0:
            return [], {
                "rms": 0.0,
                "speech_started": self.speech_started,
                "vad_threshold": self.last_vad_threshold,
                "buffered_audio_ms": round(self.pending.size * 1000.0 / SAMPLE_RATE, 1),
                "speech_just_started": False,
            }

        self.total_received_samples += frame.size
        rms = float(np.sqrt(np.mean(np.square(frame))))
        if not np.isfinite(rms):
            rms = 0.0

        speech_just_started = False

        if not self.speech_started:
            self._update_pre_roll(frame)

            adaptive_probe = max(
                SPEECH_ONSET_MIN_RMS,
                self.noise_floor * SPEECH_ONSET_NOISE_MULTIPLIER,
            )
            if rms < adaptive_probe:
                self.noise_floor = (0.92 * self.noise_floor) + (0.08 * rms)

            self.last_vad_threshold = min(
                SPEECH_ONSET_MAX_THRESHOLD,
                max(SPEECH_ONSET_MIN_RMS, self.noise_floor * SPEECH_ONSET_NOISE_MULTIPLIER),
            )

            if rms >= self.last_vad_threshold:
                self.speech_started = True
                # Use the RECEIVE time of the onset frame, not the later ASR-worker time.
                self.speech_onset_monotonic = frame_received_monotonic
                self.speech_onset_transport_seq = transport_seq
                self.speech_onset_client_unix_ms = client_unix_ms
                self.pending = self.pre_roll.copy()
                self.pre_roll = np.empty(0, dtype=np.float32)
                speech_just_started = True
            else:
                return [], {
                    "rms": rms,
                    "speech_started": False,
                    "speech_just_started": False,
                    "vad_threshold": self.last_vad_threshold,
                    "buffered_audio_ms": round(self.pre_roll.size * 1000.0 / SAMPLE_RATE, 1),
                }
        else:
            self.pending = np.concatenate((self.pending, frame))

        chunks = []
        while self.pending.size >= STREAM_CHUNK_SAMPLES:
            chunk = self.pending[:STREAM_CHUNK_SAMPLES].copy()
            self.pending = self.pending[STREAM_CHUNK_SAMPLES:]
            self.asr_chunk_index += 1

            # Model step 1 contains PRE_ROLL_SECONDS before the detected onset. For
            # diagnostics we clamp its logical start to the speech onset itself.
            expected_chunk_end = None
            logical_chunk_start = None
            if self.speech_onset_monotonic is not None:
                expected_chunk_end = (
                    self.speech_onset_monotonic
                    + (self.asr_chunk_index * STREAM_CHUNK_SECONDS)
                    - PRE_ROLL_SECONDS
                )
                logical_chunk_start = max(
                    self.speech_onset_monotonic,
                    expected_chunk_end - STREAM_CHUNK_SECONDS,
                )

            chunks.append({
                "index": self.asr_chunk_index,
                "audio": chunk,
                "ready_rx_monotonic": frame_received_monotonic,
                "expected_ready_monotonic": expected_chunk_end,
                "logical_chunk_start_monotonic": logical_chunk_start,
                "transport_seq": transport_seq,
                "client_unix_ms": client_unix_ms,
            })

        return chunks, {
            "rms": rms,
            "speech_started": self.speech_started,
            "speech_just_started": speech_just_started,
            "vad_threshold": self.last_vad_threshold,
            "buffered_audio_ms": round(self.pending.size * 1000.0 / SAMPLE_RATE, 1),
        }


def _normalized_words_for_merge(text):
    return [normalize_arabic(w) for w in str(text or "").split() if normalize_arabic(w)]


def _merge_cumulative_transcripts(prefix_text, current_text):
    """Merge a startup prefix with the continuing RNNT cumulative transcript.

    NeMo's partial RNNT stream can begin later than the first utterance.  During the
    startup bootstrap we may recover an earlier prefix by re-decoding encoded history.
    This helper keeps that prefix when the normal partial stream later starts in the
    middle, while avoiding duplicate words at the join.
    """
    prefix_text = str(prefix_text or "").strip()
    current_text = str(current_text or "").strip()
    if not prefix_text:
        return current_text
    if not current_text:
        return prefix_text

    p_words = prefix_text.split()
    c_words = current_text.split()
    p_norm = _normalized_words_for_merge(prefix_text)
    c_norm = _normalized_words_for_merge(current_text)

    # Same/extension cases first.
    if p_norm == c_norm:
        return current_text if len(current_text) >= len(prefix_text) else prefix_text
    if len(c_norm) >= len(p_norm) and c_norm[:len(p_norm)] == p_norm:
        return current_text
    if len(p_norm) >= len(c_norm) and p_norm[-len(c_norm):] == c_norm:
        return prefix_text

    # Longest exact normalized suffix/prefix overlap.
    max_overlap = min(len(p_norm), len(c_norm))
    overlap = 0
    for k in range(max_overlap, 0, -1):
        if p_norm[-k:] == c_norm[:k]:
            overlap = k
            break

    if overlap > 0:
        return " ".join(p_words + c_words[overlap:]).strip()

    # No overlap: the continuing stream likely started after the recovered prefix.
    return f"{prefix_text} {current_text}".strip()


def _prefer_more_complete_startup_text(partial_text, history_text):
    """Prefer the startup-history transcript when it carries more useful context."""
    partial_text = str(partial_text or "").strip()
    history_text = str(history_text or "").strip()
    if not history_text:
        return partial_text
    if not partial_text:
        return history_text

    merged = _merge_cumulative_transcripts(history_text, partial_text)
    # Prefer the merged/history view if it contains at least as many normalized words.
    if len(_normalized_words_for_merge(merged)) >= len(_normalized_words_for_merge(partial_text)):
        return merged
    return partial_text


class CacheAwareStreamingSession:
    """Per-WebSocket cache-aware encoder with startup recovery + live NeMo decoders.

    v3.8 keeps the transport, VAD, 1.6 s encoder steps, Quran matcher and WebSocket
    contract unchanged.  It adds a startup-only full-history RNNT re-decode over
    already-computed encoder frames so the first utterance is not lost when the
    normal partial RNNT stream starts late.

    Existing decoder paths remain available:

      * CTC: keep the *raw argmax frame predictions* from every encoder step and
        re-run NeMo's own ``CTCBPEDecoding.ctc_decoder_predictions_tensor`` over
        the full prediction history.  This is the same decoding path NeMo's
        ``conformer_stream_step`` uses for CTC and fixes hand-written BPE/CTC
        collapse at chunk boundaries.

      * RNNT: decode the same encoded frames with
        ``rnnt_decoder_predictions_tensor(..., partial_hypotheses=...)`` and carry
        the returned partial hypothesis into the next step.  No second encoder
        pass is performed.

    RNNT is the primary live transcript when it is available because this hybrid
    checkpoint's default decoder is RNNT.  CTC is a fallback and an independent
    diagnostic signal.  Quran safety/matching is still the final authority for
    what may be displayed.
    """

    def __init__(self, session_id="-"):
        self.session_id = session_id

        # Proven-working model-card encoder cache path from v3.6.
        self.cache_last_channel = None
        self.cache_last_time = None
        self.cache_last_channel_len = None

        self.step_num = 0
        self.last_stream_text = ""
        self.last_ctc_text = ""
        self.last_rnnt_text = ""
        self.last_stage = "INIT"

        # Official NeMo CTC strategy: retain raw frame predictions (including
        # blank/repeats) and let CTCBPEDecoding collapse/de-tokenize the complete
        # history.  Do NOT manually collapse SentencePiece IDs across chunks.
        self.ctc_prediction_history = None
        self.ctc_blank_id = None

        # Official RNNT strategy: carry partial hypotheses between encoder steps.
        self.rnnt_previous_hypotheses = None

        # v3.8 startup bootstrap: retain only the first few encoded chunks and
        # re-decode their complete history from scratch.  This does NOT run the
        # encoder twice and therefore keeps CPU cost bounded.
        self.startup_encoded_history = None
        self.startup_history_len = 0
        self.startup_history_text = ""
        self.startup_anchor_text = ""
        self.startup_bootstrap_finished = False

        self.selected_decoder = "none"

        streaming_cfg = getattr(recognizer_model.encoder, "streaming_cfg", None)
        diag(
            "STREAM_STATE_INIT",
            self.session_id,
            channel_cache="None(model-card init)",
            time_cache="None(model-card init)",
            cache_len="None",
            keep_all_outputs=False,
            decoder="rnnt_startup_history_then_partial_ctc_fallback",
            ctc_decode="NeMo CTCBPEDecoding over raw prediction history",
            rnnt_decode="NeMo RNNT partial hypotheses + startup full encoded-history re-decode",
            pre_encode_cache=getattr(streaming_cfg, "pre_encode_cache_size", None) if streaming_cfg is not None else None,
            drop_extra=getattr(streaming_cfg, "drop_extra_pre_encoded", None) if streaming_cfg is not None else None,
            startup_history_steps=STARTUP_HISTORY_RNNT_STEPS,
            startup_history_enabled=ENABLE_STARTUP_HISTORY_RNNT,
        )

    @staticmethod
    def _shape(value):
        return tuple(value.shape) if torch.is_tensor(value) else None

    @staticmethod
    def _hypothesis_text(hyp):
        if hyp is None:
            return ""
        text_value = getattr(hyp, "text", None)
        if isinstance(text_value, str) and text_value.strip():
            return text_value.strip()

        # Defensive fallback for NeMo versions that do not populate .text.
        seq = getattr(hyp, "y_sequence", None)
        if seq is None:
            return ""
        try:
            if torch.is_tensor(seq):
                ids = seq.detach().cpu().tolist()
            else:
                ids = list(seq)
            return recognizer_model.tokenizer.ids_to_text([int(x) for x in ids]).strip()
        except Exception:
            return ""

    def _decode_ctc_official(self, encoded, encoded_len):
        """Decode accumulated CTC predictions using NeMo's own CTC BPE decoder."""
        log_probs = recognizer_model.ctc_decoder(encoder_output=encoded)
        predictions_tensor = log_probs.argmax(dim=-1, keepdim=False)

        if torch.is_tensor(encoded_len):
            valid_len = int(encoded_len[0].detach().cpu().item())
        else:
            valid_len = int(encoded_len[0])
        valid_len = max(0, min(valid_len, int(predictions_tensor.shape[1])))
        preds_cur = predictions_tensor[0, :valid_len]

        if self.ctc_prediction_history is None:
            self.ctc_prediction_history = preds_cur.clone()
        else:
            self.ctc_prediction_history = torch.cat((self.ctc_prediction_history, preds_cur), dim=-1)

        history_len = torch.tensor(
            [int(self.ctc_prediction_history.numel())],
            device=self.ctc_prediction_history.device,
            dtype=torch.long,
        )

        decoded_out = recognizer_model.ctc_decoding.ctc_decoder_predictions_tensor(
            decoder_outputs=self.ctc_prediction_history.unsqueeze(0),
            decoder_lengths=history_len,
            return_hypotheses=False,
        )
        ctc_text = decoded_out[0].strip() if decoded_out and isinstance(decoded_out[0], str) else ""
        self.ctc_blank_id = int(log_probs.shape[-1] - 1)
        return ctc_text, log_probs, preds_cur, valid_len

    def _decode_rnnt_partial(self, encoded, encoded_len):
        """Decode current encoder frames while preserving RNNT hypothesis state."""
        best_hyp = recognizer_model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=encoded,
            encoded_lengths=encoded_len,
            return_hypotheses=True,
            partial_hypotheses=self.rnnt_previous_hypotheses,
        )
        self.rnnt_previous_hypotheses = best_hyp
        rnnt_text = self._hypothesis_text(best_hyp[0]) if best_hyp else ""
        return rnnt_text, best_hyp

    def _decode_rnnt_startup_history(self, encoded, encoded_len):
        """Re-decode the first few *encoded* chunks as one sequence.

        This is startup-only and intentionally does not carry partial hypotheses.
        It provides a second view of the same causal encoder frames, specifically
        to recover words from the first utterance when the partial RNNT stream
        begins several chunks late.
        """
        if torch.is_tensor(encoded_len):
            valid_len = int(encoded_len[0].detach().cpu().item())
        else:
            valid_len = int(encoded_len[0])
        valid_len = max(0, min(valid_len, int(encoded.shape[-1])))
        current = encoded[:, :, :valid_len].detach()

        if self.startup_encoded_history is None:
            self.startup_encoded_history = current.clone()
        else:
            self.startup_encoded_history = torch.cat((self.startup_encoded_history, current), dim=-1)
        self.startup_history_len = int(self.startup_encoded_history.shape[-1])

        history_len = torch.tensor(
            [self.startup_history_len],
            device=self.startup_encoded_history.device,
            dtype=torch.long,
        )
        best_hyp = recognizer_model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=self.startup_encoded_history,
            encoded_lengths=history_len,
            return_hypotheses=True,
            partial_hypotheses=None,
        )
        text = self._hypothesis_text(best_hyp[0]) if best_hyp else ""
        if text:
            self.startup_history_text = text
        return text, best_hyp

    def process_chunk(self, audio_signal):
        signal = np.asarray(audio_signal, dtype=np.float32).reshape(-1)
        if signal.size == 0:
            return {
                "stream_text": self.last_stream_text,
                "incremental_text": "",
                "ctc_text": self.last_ctc_text,
                "rnnt_text": self.last_rnnt_text,
                "selected_decoder": self.selected_decoder,
                "preprocess_ms": 0.0,
                "stream_step_ms": 0.0,
                "encoder_ms": 0.0,
                "ctc_ms": 0.0,
                "rnnt_ms": 0.0,
                "startup_rnnt_ms": 0.0,
                "startup_rnnt_text": self.startup_history_text,
                "asr_ms": 0.0,
                "step_num": self.step_num,
            }

        if signal.size != STREAM_CHUNK_SAMPLES:
            diag(
                "ASR_CHUNK_SIZE_NOTICE",
                self.session_id,
                expected_samples=STREAM_CHUNK_SAMPLES,
                received_samples=signal.size,
            )

        audio_tensor = torch.from_numpy(signal).unsqueeze(0).to(device=device, dtype=torch.float32)
        audio_len = torch.tensor([signal.shape[0]], device=device, dtype=torch.long)

        total_started = time.perf_counter()
        with model_lock, torch.inference_mode():
            self.last_stage = "PREPROCESSOR"
            preprocess_started = time.perf_counter()
            processed_signal, processed_signal_length = recognizer_model.preprocessor(
                input_signal=audio_tensor,
                length=audio_len,
            )
            preprocess_ms = (time.perf_counter() - preprocess_started) * 1000.0

            diag(
                "ENCODER_STREAM_START",
                self.session_id,
                next_step=self.step_num + 1,
                audio_shape=tuple(audio_tensor.shape),
                processed_shape=tuple(processed_signal.shape),
                processed_len=(processed_signal_length.detach().cpu().tolist() if torch.is_tensor(processed_signal_length) else processed_signal_length),
                channel_cache_shape=self._shape(self.cache_last_channel),
                time_cache_shape=self._shape(self.cache_last_time),
            )

            self.last_stage = "ENCODER_CACHE_AWARE_STREAM_STEP"
            encoder_started = time.perf_counter()
            (
                encoded,
                encoded_len,
                self.cache_last_channel,
                self.cache_last_time,
                cache_len_next,
            ) = recognizer_model.encoder.cache_aware_stream_step(
                processed_signal=processed_signal,
                processed_signal_length=processed_signal_length,
                cache_last_channel=self.cache_last_channel,
                cache_last_time=self.cache_last_time,
                cache_last_channel_len=self.cache_last_channel_len,
                keep_all_outputs=False,
            )
            encoder_ms = (time.perf_counter() - encoder_started) * 1000.0
            self.cache_last_channel_len = cache_len_next

            diag(
                "ENCODER_STREAM_DONE",
                self.session_id,
                next_step=self.step_num + 1,
                encoder_ms=encoder_ms,
                encoded_shape=tuple(encoded.shape),
                encoded_len=(encoded_len.detach().cpu().tolist() if torch.is_tensor(encoded_len) else encoded_len),
                channel_cache_shape=self._shape(self.cache_last_channel),
                time_cache_shape=self._shape(self.cache_last_time),
                cache_len=(cache_len_next.detach().cpu().tolist() if torch.is_tensor(cache_len_next) else cache_len_next),
            )

            # ---- Decoder A: official NeMo CTC BPE decode over the full raw-pred history.
            self.last_stage = "NEMO_CTC_HISTORY_DECODE"
            ctc_started = time.perf_counter()
            ctc_text, log_probs, preds_cur, valid_ctc_len = self._decode_ctc_official(encoded, encoded_len)
            ctc_ms = (time.perf_counter() - ctc_started) * 1000.0

            # ---- Decoder B (v3.8): startup full-history RNNT, then partial RNNT.
            # During the first few steps we avoid doing two RNNT decodes.  We decode
            # the accumulated encoded history once, then seed the normal partial
            # hypothesis from that history on the final bootstrap step.
            rnnt_text = ""
            rnnt_ms = 0.0
            rnnt_error = None
            startup_rnnt_text = ""
            startup_rnnt_ms = 0.0
            startup_best_hyp = None
            startup_active = bool(
                ENABLE_STARTUP_HISTORY_RNNT
                and self.step_num < STARTUP_HISTORY_RNNT_STEPS
            )

            if startup_active:
                self.last_stage = "RNNT_STARTUP_HISTORY_REDECODE"
                startup_started = time.perf_counter()
                try:
                    startup_rnnt_text, startup_best_hyp = self._decode_rnnt_startup_history(encoded, encoded_len)
                except Exception as exc:
                    diag(
                        "RNNT_STARTUP_REDECODE_ERROR",
                        self.session_id,
                        next_step=self.step_num + 1,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    print(
                        f"[LN:RNNT_STARTUP_REDECODE_TRACEBACK] session={self.session_id} "
                        f"step={self.step_num + 1}\n{traceback.format_exc()}",
                        flush=True,
                    )
                    startup_rnnt_text = ""
                    startup_best_hyp = None
                startup_rnnt_ms = (time.perf_counter() - startup_started) * 1000.0

                diag(
                    "RNNT_STARTUP_REDECODE",
                    self.session_id,
                    next_step=self.step_num + 1,
                    startup_ms=startup_rnnt_ms,
                    history_frames=self.startup_history_len,
                    history_audio_ms=self.startup_history_len * 80.0,
                    history_text=startup_rnnt_text,
                    partial_text="SKIPPED_DURING_STARTUP",
                )

                # On the last bootstrap step, seed NeMo's partial RNNT hypothesis
                # with the full-history result so the next chunk continues instead
                # of restarting mid-recitation.
                if self.step_num + 1 >= STARTUP_HISTORY_RNNT_STEPS:
                    self.startup_anchor_text = self.startup_history_text or startup_rnnt_text
                    self.startup_bootstrap_finished = True
                    if startup_best_hyp:
                        self.rnnt_previous_hypotheses = startup_best_hyp
                    self.startup_encoded_history = None
            else:
                self.last_stage = "NEMO_RNNT_PARTIAL_DECODE"
                rnnt_started = time.perf_counter()
                try:
                    rnnt_text, _ = self._decode_rnnt_partial(encoded, encoded_len)
                except Exception as exc:
                    rnnt_text = ""
                    rnnt_error = f"{type(exc).__name__}: {exc}"
                    diag(
                        "RNNT_DECODE_ERROR",
                        self.session_id,
                        next_step=self.step_num + 1,
                        error=rnnt_error,
                        traceback=traceback.format_exc(),
                    )
                rnnt_ms = (time.perf_counter() - rnnt_started) * 1000.0

                if not self.startup_bootstrap_finished and self.startup_history_text:
                    self.startup_anchor_text = self.startup_history_text
                    self.startup_bootstrap_finished = True

        asr_ms = (time.perf_counter() - total_started) * 1000.0

        # v3.8 selection: during startup prefer the full-history RNNT view when it
        # recovers more context.  Afterwards keep the recovered prefix and merge it
        # with the efficient partial RNNT continuation.  CTC remains fallback only.
        startup_prefix = self.startup_anchor_text or self.startup_history_text
        if startup_active and startup_rnnt_text:
            rnnt_selected_text = startup_rnnt_text
            selected_decoder = "rnnt_startup_history"
        elif rnnt_text and startup_prefix:
            rnnt_selected_text = _merge_cumulative_transcripts(startup_prefix, rnnt_text)
            selected_decoder = "rnnt_partial_plus_startup_prefix"
        else:
            rnnt_selected_text = rnnt_text
            selected_decoder = "rnnt_partial" if rnnt_text else "none"

        if rnnt_selected_text:
            stream_text = rnnt_selected_text
        else:
            stream_text = ctc_text
            selected_decoder = "ctc" if ctc_text else "none"

        incremental_text = _extract_incremental_text(self.last_stream_text, stream_text)
        self.step_num += 1
        self.last_stage = "DONE"

        diag(
            "CTC_DECODE",
            self.session_id,
            step=self.step_num,
            ctc_ms=ctc_ms,
            log_probs_shape=tuple(log_probs.shape),
            blank_id=self.ctc_blank_id,
            current_raw_frames=valid_ctc_len,
            history_raw_frames=(int(self.ctc_prediction_history.numel()) if self.ctc_prediction_history is not None else 0),
            ctc_text=ctc_text,
        )
        diag(
            "RNNT_DECODE",
            self.session_id,
            step=self.step_num,
            rnnt_ms=rnnt_ms,
            rnnt_text=rnnt_text,
            startup_rnnt_text=startup_rnnt_text,
            startup_rnnt_ms=startup_rnnt_ms,
            has_partial_hypothesis=bool(self.rnnt_previous_hypotheses),
            error=rnnt_error,
        )
        diag(
            "HYBRID_DECODE",
            self.session_id,
            step=self.step_num,
            selected=selected_decoder,
            rnnt_text=rnnt_text,
            startup_rnnt_text=startup_rnnt_text,
            startup_prefix=startup_prefix,
            ctc_text=ctc_text,
            stream_text=stream_text,
            incremental=incremental_text,
        )
        diag(
            "STREAM_STATE_AFTER",
            self.session_id,
            step=self.step_num,
            decoder=selected_decoder,
            stream_text=stream_text,
            incremental=incremental_text,
            ctc_history_frames=(int(self.ctc_prediction_history.numel()) if self.ctc_prediction_history is not None else 0),
            channel_cache_shape=self._shape(self.cache_last_channel),
            time_cache_shape=self._shape(self.cache_last_time),
            cache_len=(self.cache_last_channel_len.detach().cpu().tolist() if torch.is_tensor(self.cache_last_channel_len) else self.cache_last_channel_len),
        )

        self.last_stream_text = stream_text
        self.last_ctc_text = ctc_text
        self.last_rnnt_text = rnnt_text
        self.selected_decoder = selected_decoder
        return {
            "stream_text": stream_text,
            "incremental_text": incremental_text,
            "ctc_text": ctc_text,
            "rnnt_text": rnnt_text,
            "selected_decoder": selected_decoder,
            "preprocess_ms": preprocess_ms,
            "stream_step_ms": encoder_ms + ctc_ms + rnnt_ms + startup_rnnt_ms,
            "encoder_ms": encoder_ms,
            "ctc_ms": ctc_ms,
            "rnnt_ms": rnnt_ms,
            "startup_rnnt_ms": startup_rnnt_ms,
            "startup_rnnt_text": startup_rnnt_text,
            "startup_prefix": startup_prefix,
            "asr_ms": asr_ms,
            "step_num": self.step_num,
        }


def _process_chunk_text_threadsafe(transcription):
    with tracker_lock:
        return process_chunk_text(transcription)


async def _safe_ws_send_json(websocket, send_lock, payload):
    async with send_lock:
        await websocket.send_json(payload)


async def _matching_worker(websocket, match_queue, send_lock, session_id, stats):
    """Run Quran matching FIFO so SequentialTracker remains deterministic."""
    while True:
        item = await match_queue.get()
        try:
            if item is None:
                return

            transcription = item["transcription"]
            stream_text = item.get("stream_text", "")
            rms = item["rms"]
            no_text_decision = item.get("no_text_decision")
            speech_onset_monotonic = item.get("speech_onset_monotonic")
            speech_onset_client_unix_ms = item.get("speech_onset_client_unix_ms")
            chunk_client_unix_ms = item.get("chunk_client_unix_ms")
            asr_chunk_index = item.get("asr_chunk_index", 0)
            asr_step = item.get("asr_step", 0)
            chunk_ready_rx_monotonic = item.get("chunk_ready_rx_monotonic")
            chunk_start_monotonic = item.get("chunk_start_monotonic")
            match_queued_monotonic = item.get("match_queued_monotonic", time.perf_counter())

            match_start_now = time.perf_counter()
            match_queue_wait_ms = (match_start_now - match_queued_monotonic) * 1000.0
            diag(
                "MATCH_START",
                session_id,
                chunk=asr_chunk_index,
                step=asr_step,
                match_queue_wait_ms=match_queue_wait_ms,
                match_queue_depth=match_queue.qsize(),
                text=transcription or no_text_decision or "",
            )

            if no_text_decision:
                messages = [{
                    "mode": "QURAN",
                    "surah": None,
                    "ayah": None,
                    "text": None,
                    "decision": no_text_decision,
                    "safety": "DO_NOT_DISPLAY",
                    "safety_reason": (
                        "Non-silent audio produced no RNNT hypothesis"
                        if no_text_decision == "ASR_EMPTY_HYPOTHESIS"
                        else "RNNT hypothesis contains no new text in this stream step"
                    ),
                    "tracker_reason": "Tracker state preserved",
                }]
            else:
                messages = await asyncio.to_thread(_process_chunk_text_threadsafe, transcription)

            messages = ensure_message_diagnostics(messages, transcription)
            result = messages[-1] if messages else None
            match_done_now = time.perf_counter()
            match_ms = (match_done_now - match_start_now) * 1000.0
            speech_to_match_ms = (
                (match_done_now - speech_onset_monotonic) * 1000.0
                if speech_onset_monotonic is not None
                else 0.0
            )
            # Do not subtract client Unix time from server Unix time; the clocks may differ
            # by several seconds. Unity will compute true client-observed latency when this
            # response comes back, using the echoed client timestamps below.
            client_speech_to_match_ms_est = 0.0
            chunk_ready_to_match_ms = (
                (match_done_now - chunk_ready_rx_monotonic) * 1000.0
                if chunk_ready_rx_monotonic is not None
                else 0.0
            )
            chunk_start_to_match_ms = (
                (match_done_now - chunk_start_monotonic) * 1000.0
                if chunk_start_monotonic is not None
                else 0.0
            )

            safe_to_display = any(
                isinstance(message, dict)
                and message.get("safety") == "SAFE_TO_DISPLAY"
                and bool(message.get("text") or message.get("display_text"))
                for message in messages
            )

            if safe_to_display:
                stats["safe_display_count"] = stats.get("safe_display_count", 0) + 1

            # These are SERVER-ONLY monotonic diagnostics. They are useful for finding
            # server delay, but the real <=2s client-observed metric is calculated in Unity
            # using timestamps produced and consumed by the same client clock.
            if safe_to_display and stats.get("safe_display_count", 0) == 1:
                pbi_metric_ms = speech_to_match_ms
                pbi_metric_kind = "SERVER_ONLY_FIRST_FROM_ONSET"
            elif safe_to_display:
                pbi_metric_ms = chunk_start_to_match_ms
                pbi_metric_kind = "SERVER_ONLY_UPDATE_FROM_CHUNK_START"
            else:
                pbi_metric_ms = 0.0
                pbi_metric_kind = "NO_SAFE_DISPLAY"

            pbi_met = bool(safe_to_display and 0.0 < pbi_metric_ms <= 2000.0)

            decision = result.get("decision") if isinstance(result, dict) else None
            surah = result.get("surah") if isinstance(result, dict) else None
            ayah = result.get("ayah") if isinstance(result, dict) else None
            score = result.get("score") if isinstance(result, dict) else None
            overlap = result.get("overlap_count") if isinstance(result, dict) else None

            diag(
                "MATCH_DONE",
                session_id,
                chunk=asr_chunk_index,
                step=asr_step,
                match_ms=match_ms,
                queue_wait_ms=match_queue_wait_ms,
                speech_to_match_ms=speech_to_match_ms,
                client_speech_to_match_ms_est=client_speech_to_match_ms_est,
                chunk_ready_to_match_ms=chunk_ready_to_match_ms,
                chunk_start_to_match_ms=chunk_start_to_match_ms,
                safe=safe_to_display,
                decision=decision,
                surah=surah,
                ayah=ayah,
                score=score,
                overlap=overlap,
                pbi_metric_kind=pbi_metric_kind,
                pbi_metric_ms=pbi_metric_ms,
                pbi_met=pbi_met,
            )

            await _safe_ws_send_json(websocket, send_lock, {
                "success": True,
                "phase": "FINAL",
                "session_id": session_id,
                "server_stage": "MATCHED" if not no_text_decision else no_text_decision,
                "audio_rms": round(rms, 6),
                "transcription": transcription,
                "stream_text": stream_text,
                "match_ms": round(match_ms, 1),
                "match_queue_wait_ms": round(match_queue_wait_ms, 1),
                "speech_to_match_ms": round(speech_to_match_ms, 1),
                "client_speech_to_match_ms_est": round(client_speech_to_match_ms_est, 1),
                "chunk_ready_to_match_ms": round(chunk_ready_to_match_ms, 1),
                "chunk_start_to_match_ms": round(chunk_start_to_match_ms, 1),
                "pbi_metric_ms": round(pbi_metric_ms, 1),
                "pbi_metric_kind": pbi_metric_kind,
                "pbi_2s_server_met": pbi_met,
                "speech_onset_client_unix_ms": int(speech_onset_client_unix_ms or 0),
                "chunk_client_unix_ms": int(chunk_client_unix_ms or 0),
                "asr_chunk_index": int(asr_chunk_index),
                "stream_step": int(asr_step),
                "match_queue_depth": int(match_queue.qsize()),
                "result": result,
                "messages": messages,
            })
        except Exception as worker_err:
            diag("MATCH_ERROR", session_id, error=repr(worker_err))
            try:
                await _safe_ws_send_json(websocket, send_lock, {
                    "success": False,
                    "phase": "ERROR",
                    "session_id": session_id,
                    "server_stage": "MATCH_ERROR",
                    "error": str(worker_err),
                })
            except Exception:
                pass
        finally:
            match_queue.task_done()


async def _asr_worker(
    websocket,
    audio_queue,
    match_queue,
    send_lock,
    session_id,
    stats,
):
    """Consume already-received transport frames without blocking WebSocket receive."""
    asr_session = CacheAwareStreamingSession(session_id=session_id)
    audio_assembler = LiveAudioAssembler()
    last_waiting_notice = 0.0

    while True:
        item = await audio_queue.get()
        try:
            if item is None:
                return

            audio_signal_transport = item["audio"]
            received_monotonic = item["received_monotonic"]
            transport_seq = item["transport_seq"]
            rx_rms = item["rms"]
            queue_wait_ms = (time.perf_counter() - received_monotonic) * 1000.0
            stats["max_audio_queue_wait_ms"] = max(stats.get("max_audio_queue_wait_ms", 0.0), queue_wait_ms)

            # The protocol expects 80 ms transport frames. For robustness, if an old Unity
            # Inspector value sends a larger packet, split it here so VAD/pre-roll operate at
            # 80 ms granularity instead of discarding most of a multi-second packet.
            transport_subframes = []
            if audio_signal_transport.size <= TRANSPORT_FRAME_SAMPLES:
                transport_subframes.append((audio_signal_transport, item.get("client_unix_ms")))
            else:
                packet_duration_ms = audio_signal_transport.size * 1000.0 / SAMPLE_RATE
                packet_end_client_ms = item.get("client_unix_ms")
                packet_start_client_ms = (
                    int(packet_end_client_ms - packet_duration_ms)
                    if packet_end_client_ms is not None
                    else None
                )
                for sub_start in range(0, audio_signal_transport.size, TRANSPORT_FRAME_SAMPLES):
                    sub = audio_signal_transport[sub_start:sub_start + TRANSPORT_FRAME_SAMPLES]
                    if sub.size == 0:
                        continue
                    sub_client_ms = (
                        int(packet_start_client_ms + ((sub_start + sub.size) * 1000.0 / SAMPLE_RATE))
                        if packet_start_client_ms is not None
                        else None
                    )
                    transport_subframes.append((sub, sub_client_ms))

            all_chunks = []
            audio_state = None
            for sub_index, (subframe, sub_client_ms) in enumerate(transport_subframes):
                sub_chunks, audio_state = audio_assembler.add_frame(
                    subframe,
                    frame_received_monotonic=received_monotonic,
                    transport_seq=transport_seq,
                    client_unix_ms=sub_client_ms,
                )
                all_chunks.extend(sub_chunks)

            chunks = all_chunks
            if audio_state is None:
                audio_state = {
                    "rms": 0.0,
                    "speech_started": audio_assembler.speech_started,
                    "speech_just_started": False,
                    "vad_threshold": audio_assembler.last_vad_threshold,
                    "buffered_audio_ms": round(audio_assembler.pending.size * 1000.0 / SAMPLE_RATE, 1),
                }

            if audio_state.get("speech_just_started", False):
                diag(
                    "SPEECH_ONSET",
                    session_id,
                    seq=transport_seq,
                    rms=rx_rms,
                    threshold=audio_state.get("vad_threshold"),
                    pre_roll_ms=PRE_ROLL_SECONDS * 1000.0,
                    audio_queue_wait_ms=queue_wait_ms,
                )
                await _safe_ws_send_json(websocket, send_lock, {
                    "success": True,
                    "phase": "STATUS",
                    "session_id": session_id,
                    "server_stage": "SPEECH_ONSET_DETECTED",
                    "audio_rms": round(rx_rms, 6),
                    "vad_threshold": round(float(audio_state.get("vad_threshold", 0.0)), 6),
                    "buffered_audio_ms": float(audio_state.get("buffered_audio_ms", 0.0)),
                    "transport_seq": int(transport_seq),
                    "server_audio_queue_depth": int(audio_queue.qsize()),
                    "server_queue_wait_ms": round(queue_wait_ms, 1),
                    "transcription": "",
                    "stream_text": asr_session.last_stream_text,
                    "result": None,
                    "messages": [],
                })

            if not audio_state.get("speech_started", False):
                now = time.perf_counter()
                if now - last_waiting_notice >= 0.8:
                    last_waiting_notice = now
                    await _safe_ws_send_json(websocket, send_lock, {
                        "success": True,
                        "phase": "STATUS",
                        "session_id": session_id,
                        "server_stage": "WAITING_FOR_SPEECH",
                        "audio_rms": round(float(audio_state.get("rms", 0.0)), 6),
                        "vad_threshold": round(float(audio_state.get("vad_threshold", 0.0)), 6),
                        "buffered_audio_ms": float(audio_state.get("buffered_audio_ms", 0.0)),
                        "transport_seq": int(transport_seq),
                        "server_audio_queue_depth": int(audio_queue.qsize()),
                        "server_queue_wait_ms": round(queue_wait_ms, 1),
                        "transcription": "",
                        "stream_text": asr_session.last_stream_text,
                        "result": None,
                        "messages": [],
                    })
                continue

            if not chunks:
                continue

            for chunk_info in chunks:
                asr_chunk_index = int(chunk_info["index"])
                audio_signal = chunk_info["audio"]
                chunk_rms = float(np.sqrt(np.mean(np.square(audio_signal))))
                if not np.isfinite(chunk_rms):
                    chunk_rms = 0.0

                asr_start = time.perf_counter()
                expected_ready = chunk_info.get("expected_ready_monotonic")
                actual_ready = chunk_info.get("ready_rx_monotonic")
                logical_chunk_start = chunk_info.get("logical_chunk_start_monotonic")
                transport_delay_ms = (
                    (actual_ready - expected_ready) * 1000.0
                    if expected_ready is not None and actual_ready is not None
                    else 0.0
                )
                ready_to_asr_start_ms = (
                    (asr_start - actual_ready) * 1000.0
                    if actual_ready is not None
                    else 0.0
                )

                diag(
                    "ASR_START",
                    session_id,
                    chunk=asr_chunk_index,
                    next_step=asr_session.step_num + 1,
                    rms=chunk_rms,
                    transport_seq=chunk_info.get("transport_seq"),
                    audio_queue_depth=audio_queue.qsize(),
                    transport_delay_ms=transport_delay_ms,
                    ready_to_asr_start_ms=ready_to_asr_start_ms,
                    buffered_ms=audio_state.get("buffered_audio_ms", 0.0),
                )

                try:
                    asr_result = await asyncio.to_thread(asr_session.process_chunk, audio_signal)
                except Exception as stream_err:
                    error_stage = getattr(asr_session, "last_stage", "UNKNOWN")
                    tb_text = traceback.format_exc()
                    diag(
                        "ASR_ERROR",
                        session_id,
                        chunk=asr_chunk_index,
                        stage=error_stage,
                        error_type=type(stream_err).__name__,
                        error=repr(stream_err),
                    )
                    print(
                        f"[LN:ASR_ERROR_TRACEBACK] session={session_id} chunk={asr_chunk_index} stage={error_stage}\n{tb_text}",
                        flush=True,
                    )
                    await _safe_ws_send_json(websocket, send_lock, {
                        "success": False,
                        "phase": "ERROR",
                        "session_id": session_id,
                        "server_stage": "ASR_ERROR",
                        "error_stage": error_stage,
                        "audio_rms": round(chunk_rms, 6),
                        "error": f"{type(stream_err).__name__}: {stream_err}",
                    })
                    continue

                asr_done = time.perf_counter()
                stream_text = asr_result["stream_text"]
                transcription = asr_result["incremental_text"]

                if not stream_text:
                    stage = "ASR_EMPTY_HYPOTHESIS"
                    no_text_decision = "ASR_EMPTY_HYPOTHESIS"
                elif not transcription:
                    stage = "ASR_NO_NEW_TEXT"
                    no_text_decision = "ASR_NO_NEW_TEXT"
                else:
                    stage = "CACHE_AWARE_ASR"
                    no_text_decision = None

                speech_to_asr_ms = (
                    (asr_done - audio_assembler.speech_onset_monotonic) * 1000.0
                    if audio_assembler.speech_onset_monotonic is not None
                    else 0.0
                )
                chunk_ready_to_asr_ms = (
                    (asr_done - actual_ready) * 1000.0
                    if actual_ready is not None
                    else 0.0
                )
                # Cross-machine wall-clock subtraction is invalid without clock sync.
                # Keep these legacy fields at zero; Unity computes accurate same-clock values
                # from echoed timestamps when it receives the response.
                client_frame_to_asr_ms = 0.0
                client_speech_to_asr_ms_est = 0.0

                diag(
                    "ASR_DONE",
                    session_id,
                    chunk=asr_chunk_index,
                    step=asr_result["step_num"],
                    stage=stage,
                    total_ms=asr_result["asr_ms"],
                    preprocess_ms=asr_result["preprocess_ms"],
                    stream_ms=asr_result["stream_step_ms"],
                    encoder_ms=asr_result.get("encoder_ms", 0.0),
                    ctc_ms=asr_result.get("ctc_ms", 0.0),
                    rnnt_ms=asr_result.get("rnnt_ms", 0.0),
                    startup_rnnt_ms=asr_result.get("startup_rnnt_ms", 0.0),
                    startup_rnnt_text=asr_result.get("startup_rnnt_text", ""),
                    startup_prefix=asr_result.get("startup_prefix", ""),
                    selected_decoder=asr_result.get("selected_decoder", "none"),
                    ctc_text=asr_result.get("ctc_text", ""),
                    rnnt_text=asr_result.get("rnnt_text", ""),
                    speech_to_asr_ms=speech_to_asr_ms,
                    chunk_ready_to_asr_ms=chunk_ready_to_asr_ms,
                    client_frame_to_asr_ms=client_frame_to_asr_ms,
                    client_speech_to_asr_ms_est=client_speech_to_asr_ms_est,
                    transport_delay_ms=transport_delay_ms,
                    audio_queue_depth=audio_queue.qsize(),
                    new_text=transcription,
                    cumulative=stream_text,
                )

                await _safe_ws_send_json(websocket, send_lock, {
                    "success": True,
                    "phase": "PARTIAL",
                    "session_id": session_id,
                    "server_stage": stage,
                    "audio_rms": round(chunk_rms, 6),
                    "vad_threshold": round(float(audio_state.get("vad_threshold", 0.0)), 6),
                    "buffered_audio_ms": float(audio_state.get("buffered_audio_ms", 0.0)),
                    "transcription": transcription,
                    "stream_text": stream_text,
                    "asr_ms": round(asr_result["asr_ms"], 1),
                    "preprocess_ms": round(asr_result["preprocess_ms"], 1),
                    "stream_step_ms": round(asr_result["stream_step_ms"], 1),
                    "encoder_ms": round(asr_result.get("encoder_ms", 0.0), 1),
                    "ctc_ms": round(asr_result.get("ctc_ms", 0.0), 1),
                    "rnnt_ms": round(asr_result.get("rnnt_ms", 0.0), 1),
                    "startup_rnnt_ms": round(asr_result.get("startup_rnnt_ms", 0.0), 1),
                    "startup_rnnt_text": asr_result.get("startup_rnnt_text", ""),
                    "startup_prefix": asr_result.get("startup_prefix", ""),
                    "selected_decoder": asr_result.get("selected_decoder", "none"),
                    "ctc_text": asr_result.get("ctc_text", ""),
                    "rnnt_text": asr_result.get("rnnt_text", ""),
                    "stream_step": int(asr_result["step_num"]),
                    "asr_chunk_index": int(asr_chunk_index),
                    "speech_to_asr_ms": round(speech_to_asr_ms, 1),
                    "server_audio_queue_depth": int(audio_queue.qsize()),
                    "server_queue_wait_ms": round(queue_wait_ms, 1),
                    "transport_delay_ms": round(transport_delay_ms, 1),
                    "chunk_ready_to_asr_ms": round(chunk_ready_to_asr_ms, 1),
                    "client_frame_to_asr_ms": round(client_frame_to_asr_ms, 1),
                    "client_speech_to_asr_ms_est": round(client_speech_to_asr_ms_est, 1),
                    "transport_seq": int(chunk_info.get("transport_seq") or 0),
                    "speech_onset_client_unix_ms": int(audio_assembler.speech_onset_client_unix_ms or 0),
                    "chunk_client_unix_ms": int(chunk_info.get("client_unix_ms") or 0),
                    "result": None,
                    "messages": [],
                })

                match_queued = time.perf_counter()
                await match_queue.put({
                    "transcription": transcription,
                    "stream_text": stream_text,
                    "rms": chunk_rms,
                    "no_text_decision": no_text_decision,
                    "speech_onset_monotonic": audio_assembler.speech_onset_monotonic,
                    "speech_onset_client_unix_ms": audio_assembler.speech_onset_client_unix_ms,
                    "chunk_client_unix_ms": chunk_info.get("client_unix_ms"),
                    "asr_chunk_index": asr_chunk_index,
                    "asr_step": asr_result["step_num"],
                    "chunk_ready_rx_monotonic": actual_ready,
                    "chunk_start_monotonic": logical_chunk_start,
                    "match_queued_monotonic": match_queued,
                })
                stats["max_match_queue_depth"] = max(stats.get("max_match_queue_depth", 0), match_queue.qsize())
        except Exception as worker_err:
            diag("ASR_WORKER_ERROR", session_id, error=repr(worker_err))
            try:
                await _safe_ws_send_json(websocket, send_lock, {
                    "success": False,
                    "phase": "ERROR",
                    "session_id": session_id,
                    "server_stage": "ASR_WORKER_ERROR",
                    "error": str(worker_err),
                })
            except Exception:
                pass
        finally:
            audio_queue.task_done()


@app.websocket("/ws-stream")
async def websocket_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = uuid.uuid4().hex[:10]
    session_started = time.perf_counter()
    send_lock = asyncio.Lock()
    audio_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX_FRAMES)
    match_queue = asyncio.Queue(maxsize=MATCH_QUEUE_MAX_ITEMS)
    stats = {
        "rx_frames": 0,
        "rx_samples": 0,
        "safe_display_count": 0,
        "max_audio_queue_depth": 0,
        "max_audio_queue_wait_ms": 0.0,
        "max_match_queue_depth": 0,
    }

    diag(
        "SESSION_OPEN",
        session_id,
        client=str(websocket.client),
        transport_ms=TRANSPORT_FRAME_SECONDS * 1000.0,
        model_chunk_ms=STREAM_CHUNK_SECONDS * 1000.0,
        pre_roll_ms=PRE_ROLL_SECONDS * 1000.0,
        diagnostics=STREAM_DIAGNOSTICS,
    )

    matching_task = asyncio.create_task(
        _matching_worker(websocket, match_queue, send_lock, session_id, stats)
    )
    asr_task = asyncio.create_task(
        _asr_worker(websocket, audio_queue, match_queue, send_lock, session_id, stats)
    )

    # Make the active server configuration visible in Unity too.
    await _safe_ws_send_json(websocket, send_lock, {
        "success": True,
        "phase": "STATUS",
        "session_id": session_id,
        "server_stage": "SERVER_SESSION_READY",
        "diagnostics_enabled": bool(STREAM_DIAGNOSTICS),
        "buffered_audio_ms": 0.0,
        "vad_threshold": SPEECH_ONSET_MIN_RMS,
        "model_chunk_ms": STREAM_CHUNK_SECONDS * 1000.0,
        "transport_frame_ms": TRANSPORT_FRAME_SECONDS * 1000.0,
        "pre_roll_ms": PRE_ROLL_SECONDS * 1000.0,
        "transcription": "",
        "stream_text": "",
        "result": None,
        "messages": [],
    })

    last_rx_monotonic = None
    last_transport_seq = None
    fallback_sequence = 0

    try:
        while True:
            data = await websocket.receive_bytes()
            received_monotonic = time.perf_counter()
            received_unix_ms = int(time.time() * 1000)
            fallback_sequence += 1

            if not data:
                continue

            try:
                transport_seq, client_unix_ms, transport_audio, protocol = parse_transport_packet(
                    data,
                    fallback_sequence,
                )
            except Exception as packet_err:
                diag("RX_MALFORMED", session_id, bytes=len(data), error=str(packet_err))
                continue

            if transport_audio.size == 0:
                continue

            rx_gap_ms = (
                (received_monotonic - last_rx_monotonic) * 1000.0
                if last_rx_monotonic is not None
                else 0.0
            )
            last_rx_monotonic = received_monotonic

            sequence_gap = 0
            if last_transport_seq is not None:
                sequence_gap = transport_seq - last_transport_seq - 1
                if sequence_gap != 0:
                    diag(
                        "RX_SEQUENCE_GAP",
                        session_id,
                        previous_seq=last_transport_seq,
                        current_seq=transport_seq,
                        missing=sequence_gap,
                    )
            last_transport_seq = transport_seq

            # IMPORTANT: client and server wall clocks are not guaranteed to be synchronized.
            # We keep the client timestamp only to echo it back to Unity, where elapsed time is
            # measured on the same client clock. Do not use server_time - client_time as latency.
            client_to_server_ms = None
            packet_audio_ms = float(transport_audio.size * 1000.0 / SAMPLE_RATE)

            if transport_audio.size != TRANSPORT_FRAME_SAMPLES:
                diag(
                    "RX_FRAME_SIZE_MISMATCH",
                    session_id,
                    seq=transport_seq,
                    samples=transport_audio.size,
                    expected_samples=TRANSPORT_FRAME_SAMPLES,
                    packet_audio_ms=packet_audio_ms,
                    expected_audio_ms=TRANSPORT_FRAME_SECONDS * 1000.0,
                )

            rms = float(np.sqrt(np.mean(np.square(transport_audio))))
            if not np.isfinite(rms):
                rms = 0.0

            stats["rx_frames"] += 1
            stats["rx_samples"] += int(transport_audio.size)
            queue_depth_before = audio_queue.qsize()
            stats["max_audio_queue_depth"] = max(stats["max_audio_queue_depth"], queue_depth_before)

            if DIAG_EVERY_TRANSPORT_FRAME:
                diag(
                    "RX_FRAME",
                    session_id,
                    seq=transport_seq,
                    protocol=protocol,
                    bytes=len(data),
                    samples=transport_audio.size,
                    rms=rms,
                    rx_gap_ms=rx_gap_ms,
                    client_to_server_ms="UNSYNCED_CLOCKS",
                    packet_audio_ms=packet_audio_ms,
                    expected_audio_ms=TRANSPORT_FRAME_SECONDS * 1000.0,
                    audio_queue_depth=queue_depth_before,
                )

            if audio_queue.full():
                diag(
                    "AUDIO_QUEUE_FULL",
                    session_id,
                    seq=transport_seq,
                    depth=audio_queue.qsize(),
                )

            await audio_queue.put({
                "audio": transport_audio,
                "received_monotonic": received_monotonic,
                "transport_seq": transport_seq,
                "client_unix_ms": client_unix_ms,
                "client_to_server_ms": client_to_server_ms,
                "rx_gap_ms": rx_gap_ms,
                "rms": rms,
            })

    except WebSocketDisconnect:
        diag("CLIENT_DISCONNECTED", session_id)
    except Exception as e:
        diag("WEBSOCKET_ERROR", session_id, error=repr(e))
    finally:
        # The user has ended the live session; do not waste time transcribing stale
        # queued audio after the socket has gone away.
        for task in (asr_task, matching_task):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(asr_task, matching_task, return_exceptions=True)

        duration_ms = (time.perf_counter() - session_started) * 1000.0
        diag(
            "SESSION_CLOSE",
            session_id,
            duration_ms=duration_ms,
            rx_frames=stats.get("rx_frames", 0),
            rx_audio_ms=stats.get("rx_samples", 0) * 1000.0 / SAMPLE_RATE,
            safe_displays=stats.get("safe_display_count", 0),
            max_audio_queue_depth=stats.get("max_audio_queue_depth", 0),
            max_audio_queue_wait_ms=stats.get("max_audio_queue_wait_ms", 0.0),
            max_match_queue_depth=stats.get("max_match_queue_depth", 0),
        )

        try:
            if websocket.client_state.name != "DISCONNECTED":
                await websocket.close()
        except Exception:
            pass


# 🌟 2. HTTP POST Upload Endpoint (القديم لتأكيد الخدمة والنسخ الاحتياطي) 🌟
def transcribe_quran_audio_offline(audio_path):
    output_wav = str(audio_path) + "_fixed.wav"
    try:
        import subprocess
        subprocess.run([
            'ffmpeg', '-y', '-i', str(audio_path),
            '-ar', '16000', '-ac', '1', '-f', 'wav', output_wav
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        data, samplerate = sf.read(output_wav, dtype='float32')
    except Exception as e:
        raise ValueError(f"Could not process audio format: {e}")

    rms = float(np.sqrt(np.mean(np.square(data))))
    if rms < SILENCE_RMS_THRESHOLD:
        return "", rms

    files = [output_wav]
    transcriptions = recognizer_model.transcribe(files)
    
    text = ""
    if transcriptions and len(transcriptions) > 0:
        res = transcriptions[0]
        text = res.text if hasattr(res, 'text') else str(res)

    return text.strip(), rms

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
            transcription, rms = transcribe_quran_audio_offline(temp_audio_path)
            inference_seconds = time.perf_counter() - inference_start

            if not transcription:
                messages = [{
                    "mode": "QURAN", "surah": None, "ayah": None, "text": None,
                    "decision": "SILENCE_OR_LOW_AUDIO", "safety": "DO_NOT_DISPLAY",
                    "last_confirmed_surah": tracker.last_surah, "last_confirmed_ayah": tracker.last_ayah,
                    "last_confirmed_text": tracker.last_display_text, "safety_reason": "Audio below RMS threshold",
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