"""Alternative lazy NeMo file recognizer retained under its historical filename.

Despite the name, this implementation uses PyTorch, not ONNX. The broadcast
server loads its full-context model through asr_runtime; neither helper makes
raw recognition text authoritative Quran display content."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import torch
import nemo.collections.asr as nemo_asr
import librosa
import numpy as np
from huggingface_hub import hf_hub_download

MODEL_REPO_ID = "mohammed/fastconformer-quran-ar"
SAMPLE_RATE = 16000
SILENCE_RMS_THRESHOLD = 0.003


class QuranNeMoASR:
    """Lazy PyTorch-based NeMo recognizer for Quranic recitation."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "provider": str(self._device),
            "model_repo": MODEL_REPO_ID,
        }

    def load(self) -> None:
        """Download and load the NeMo FastConformer model."""
        if self.loaded:
            return

        with self._load_lock:
            if self.loaded:
                return

            token = os.getenv("HF_TOKEN")
            # التحقق من الرمز إذا كان المستودع يتطلب ذلك، أو تحميله مباشرة
            if token:
                os.environ["HF_TOKEN"] = token

            # تحميل الموديل باستخدام مكتبة NeMo
            model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained(
                MODEL_REPO_ID
            )
            model = model.to(self._device)
            model.eval()

            self._model = model

    def transcribe_file(self, audio_path: str | Path) -> dict[str, Any]:
        """Decode a mono 16 kHz file and return raw text plus acoustic timing metadata.
        
        Silence bypasses inference after loading. The inference lock serializes model
        use; returned text still requires downstream canonical Quran verification."""
        self.load()
        assert self._model is not None

        # قراءة الملف الصوتي لتحساب الـ RMS وكشف الصمت
        waveform, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        audio_seconds = waveform.size / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(np.square(waveform))))

        if rms < SILENCE_RMS_THRESHOLD:
            return {
                "text": "",
                "rms": rms,
                "audio_seconds": audio_seconds,
                "inference_seconds": 0.0,
                "silence": True,
            }

        started = time.perf_counter()
        with self._inference_lock:
            with torch.no_grad():
                # استخدام دالة التنسيق والنسخ الخاصة بـ NeMo للتعرف دون اتصال (Offline Transcription)
                result = self._model.transcribe([str(audio_path)])
        
        inference_seconds = time.perf_counter() - started

        text = ""
        if result and len(result) > 0:
            # معالجة الناتج بناءً على نوع مخرجات NeMo
            if hasattr(result[0], "text"):
                text = result[0].text
            elif isinstance(result[0], str):
                text = result[0]

        return {
            "text": text.strip(),
            "rms": rms,
            "audio_seconds": audio_seconds,
            "inference_seconds": inference_seconds,
            "silence": False,
        }


quran_asr = QuranNeMoASR()