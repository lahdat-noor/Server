from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import soundfile as sf
import subprocess

# استيراد مكتبة NeMo للتعرف على الصوت
import nemo.collections.asr as nemo_asr

# =========================================================
# Paths and settings
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "quran.db"
AUDIO_DIR = BASE_DIR / "received_audio"
AUDIO_DIR.mkdir(exist_ok=True)

LATEST_AUDIO_PATH = AUDIO_DIR / "latest_imam_chunk.wav"
SILENCE_RMS_THRESHOLD = 0.003

from huggingface_hub import hf_hub_download

import os
from huggingface_hub import hf_hub_download

# =========================================================
# Load FastConformer Quran Model Directly
# =========================================================
print("Loading FastConformer Quran model from exact .nemo file...")

try:
    # تحميل ملف الموديل النهائي ذو الدقة الأعلى مباشرة من المجلد الفرعي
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
    data = None
    try:
        data, samplerate = sf.read(audio_path, dtype='float32')
    except Exception:
        output_wav = str(audio_path) + "_fixed.wav"
        try:
            subprocess.run([
                'ffmpeg', '-y', '-i', str(audio_path),
                '-ar', '16000', '-ac', '1', '-f', 'wav', output_wav
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data, samplerate = sf.read(output_wav, dtype='float32')
        except Exception as e:
            raise ValueError(f"Could not decode audio format: {e}")

    # التأكد من تحويل الصوت إلى Mono (قناة واحدة) إذا كان Stereo (أكثر من قناة)
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    # التأكد من أن الأبعاد مطابقة تماماً لما يتوقعه NeMo (بعد واحد للوقت)
    # وفحص مستوى الصمت
    rms = float(np.sqrt(np.mean(np.square(data))))
    if rms < SILENCE_RMS_THRESHOLD:
        return "", rms

    # استخدام مسار الملف الصوتي مباشرة للتنفيذ (NeMo يفضل قراءة الملف مباشرة عبر مساره لتفادي مشاكل الـ Tensors)
    files = [str(audio_path)]
    
    # إذا كان الملف تم تعديله عبر ffmpeg إلى Mono نستخدم الملف المعدل
    if os.path.exists(str(audio_path) + "_fixed.wav"):
        files = [str(audio_path) + "_fixed.wav"]

    transcriptions = recognizer_model.transcribe(files)
    
    text = ""
    if transcriptions and len(transcriptions) > 0:
        res = transcriptions[0]
        text = res.text if hasattr(res, 'text') else str(res)

    return text.strip(), rms
    # استخدام دالة التفريد (transcribe) الخاصة بـ NeMo
    # تتطلب مسار الملف الصوتي كقائمة (List)
    files = [str(audio_path)]
    transcriptions = recognizer_model.transcribe(files)
    
    text = ""
    if transcriptions and len(transcriptions) > 0:
        # التعامل مع مخرجات NeMo سواء كانت نصاً مباشراً أو كائناً يحتوي على النص
        res = transcriptions[0]
        text = res.text if hasattr(res, 'text') else str(res)

    return text.strip(), rms

# =========================================================
# FastAPI Endpoints
# =========================================================

app = FastAPI(title="Quran Recognition Server - NeMo FastConformer", version="2.0.0")
model_lock = threading.Lock()

@app.get("/")
def home():
    return {"success": True, "message": "Quran server is running with NVIDIA NeMo FastConformer", "ayahs_loaded": len(quran_df)}

@app.post("/upload-audio")
def upload_audio(audio: UploadFile = File(...)):
    try:
        audio_bytes = audio.file.read()
        if not audio_bytes:
            return JSONResponse(status_code=400, content={"success": False, "error": "Empty audio file"})
        
        with open(LATEST_AUDIO_PATH, "wb") as f:
            f.write(audio_bytes)

        with model_lock:
            inference_start = time.perf_counter()
            transcription, rms = transcribe_quran_audio(LATEST_AUDIO_PATH)
            inference_seconds = time.perf_counter() - inference_start

        return {
            "success": True,
            "filename": audio.filename,
            "transcription": transcription,
            "audio_rms": round(rms, 6),
            "inference_seconds": round(inference_seconds, 2)
        }
    except Exception as error:
        return JSONResponse(status_code=500, content={"success": False, "error": str(error)})