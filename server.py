from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata
import os
import subprocess

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import soundfile as sf

import nemo.collections.asr as nemo_asr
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

# =========================================================
# Load FastConformer Quran Model Directly
# =========================================================
print("Loading FastConformer Quran model from exact .nemo file...")

try:
    model_path = hf_hub_download(
        repo_id="mohammed/fastconformer-quran-ar",
        filename="phase3_full/phase3_full_wer0.0014.nemo"
    )
    
    recognizer_model = nemo_asr.models.ASRModel.restore_from(model_path)
    recognizer_model.eval()
    print("NeMo model loaded successfully from exact .nemo file!")
except Exception as e:
    print(f"Error loading specific model file: {e}")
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

# =========================================================
# NeMo Audio Transcription Function
# =========================================================

def transcribe_quran_audio(audio_path):
    output_wav = str(audio_path) + "_fixed.wav"
    try:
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

# =========================================================
# Quranic Ayah Matching Helper
# =========================================================

def find_matching_ayah(transcription_text: str) -> dict | None:
    """
    Performs a direct text search against the normalized Quran database
    to locate the matching ayah for a given transcription input.
    """
    if not transcription_text:
        return None

    normalized_input = normalize_arabic(transcription_text)
    if not normalized_input:
        return None

    matches = quran_df[
        quran_df["normalized_text"].str.contains(
            re.escape(normalized_input), case=False, na=False
        )
    ]

    if not matches.empty:
        best_match = matches.iloc[0]
        return {
            "sora": int(best_match["sora"]),
            "sora_name_ar": str(best_match["sora_name_ar"]),
            "aya_no": int(best_match["aya_no"]),
            "aya_text_tashkil": str(best_match["aya_text_tashkil"]),
        }

    return None

# =========================================================
# FastAPI Endpoints & App Instantiation
# =========================================================

app = FastAPI(title="Quran Recognition & Matching Server", version="2.0.0")
model_lock = threading.Lock()

@app.get("/")
def home():
    return {"success": True, "message": "Quran server is running with NeMo FastConformer & Matching"}

@app.post("/reset-session")
def reset_session():
    """
    Resets current session state for the Quran tracking system.
    Required by Unity client before starting a new recording stream.
    """
    return {"success": True, "message": "Quran tracker session reset successfully"}

@app.post("/upload-audio")
def upload_audio(audio: UploadFile = File(...)):
    """
    Processes incoming audio files, transcribes speech using NeMo ASR,
    and attempts to match the transcription to the Quran database.
    """
    try:
        audio_bytes = audio.file.read()
        if not audio_bytes:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Empty audio file"}
            )

        with open(LATEST_AUDIO_PATH, "wb") as f:
            f.write(audio_bytes)

        with model_lock:
            inference_start = time.perf_counter()
            transcription, rms = transcribe_quran_audio(LATEST_AUDIO_PATH)
            inference_seconds = time.perf_counter() - inference_start

            match_result = find_matching_ayah(transcription)

        return {
            "success": True,
            "filename": audio.filename,
            "transcription": transcription,
            "match": match_result,
            "audio_rms": round(rms, 6),
            "inference_seconds": round(inference_seconds, 2),
        }

    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(error)}
        )