# VERSION 3.0.5 - FIX DIRECT TRANSCRIBE HYPOTHESIS EXTRACTION
from pathlib import Path
import asyncio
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
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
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
FIRST_MATCH_MIN_SCORE = 92
FIRST_MATCH_MIN_OVERLAP = 2

# =========================================================
# Load & Configure FastConformer Quran Model for Streaming
# =========================================================
print("Loading FastConformer Quran model for Streaming...")

try:
    model_path = hf_hub_download(
        repo_id="mohammed/fastconformer-quran-ar",
        filename="phase3_full/phase3_full_wer0.0014.nemo"
    )
    
    recognizer_model = nemo_asr.models.ASRModel.restore_from(model_path)
    recognizer_model.eval()
    
    # 1. تحويل الـ Attention والـ Conv إلى Causal Streaming
    if hasattr(recognizer_model, 'change_attention_model'):
        recognizer_model.change_attention_model(
            self_attention_model="rel_pos_local_attn",
            att_context_size=[128, 0]
        )
    if hasattr(recognizer_model, 'change_conv_asr_model_to_causal'):
        recognizer_model.change_conv_asr_model_to_causal()

    # 2. ضبط فك التشفير الخاص بـ RNNT/CTC بأمان
    try:
        if hasattr(recognizer_model, 'change_decoding_strategy'):
            recognizer_model.change_decoding_strategy(decoding_cfg={"strategy": "greedy"})
        elif hasattr(recognizer_model, 'decoding') and hasattr(recognizer_model.decoding, 'change_decoding_strategy'):
            recognizer_model.decoding.change_decoding_strategy(decoding_cfg={"strategy": "greedy"})
    except Exception as dec_err:
        print(f"Warning setting decoding strategy (will use default greedy): {dec_err}")

    print("NeMo FastConformer model loaded and configured for Streaming successfully!")
except Exception as e:
    print(f"Error loading FastConformer model file: {e}")
    raise e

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