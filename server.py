# VERSION 3.1.0 - OFFICIAL NEMO CACHE-AWARE FASTCONFORMER STREAMING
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
# Load & Configure FastConformer Quran Model for OFFICIAL cache-aware streaming
# =========================================================
print("Loading FastConformer Quran model for official cache-aware streaming...")

MODEL_REPO_ID = "mohammed/fastconformer-quran-ar"
MODEL_FILENAME = "phase3_full/phase3_full_wer0.0014.nemo"
SAMPLE_RATE = 16000
STREAM_CHUNK_SECONDS = 1.6
STREAM_CHUNK_SAMPLES = int(SAMPLE_RATE * STREAM_CHUNK_SECONDS)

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

    # Step 4: RNNT greedy decoding. CUDA graph decoder is not compatible with this streaming path.
    decoding_cfg = OmegaConf.structured(recognizer_model.cfg.decoding)
    OmegaConf.set_struct(decoding_cfg, False)
    decoding_cfg.strategy = "greedy"