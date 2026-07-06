from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from huggingface_hub import hf_hub_download


MODEL_REPO_ID = "Muno459/fastconformer-quran"
MODEL_FILENAME = "onnx/model.q8.onnx"
TOKENIZER_FILENAME = "tokenizer.model"

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80
PREEMPH = 0.97
LOG_GUARD = 2 ** -24
PAD_TO = 16
SILENCE_RMS_THRESHOLD = 0.003
MAX_AMPLIFICATION = 10.0
TARGET_PEAK = 10 ** (-3.0 / 20.0)


class QuranASROnnx:
    """Lazy CPU-only ONNX recognizer for Quranic recitation."""

    def __init__(self) -> None:
        self._session: ort.InferenceSession | None = None
        self._tokenizer: spm.SentencePieceProcessor | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._model_path: str | None = None
        self._tokenizer_path: str | None = None

    @property
    def loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "provider": "CPUExecutionProvider",
            "model_repo": MODEL_REPO_ID,
            "model_file": MODEL_FILENAME,
            "model_path": self._model_path,
        }

    def load(self) -> None:
        """Download the gated model once and create the ONNX session."""
        if self.loaded:
            return

        with self._load_lock:
            if self.loaded:
                return

            token = os.getenv("HF_TOKEN")
            if not token:
                raise RuntimeError(
                    "HF_TOKEN is missing. Add it as a Hugging Face Space secret."
                )

            model_path = hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=MODEL_FILENAME,
                token=token,
            )
            tokenizer_path = hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=TOKENIZER_FILENAME,
                token=token,
            )

            options = ort.SessionOptions()
            options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            options.intra_op_num_threads = max(
                1,
                min(2, os.cpu_count() or 1),
            )
            options.inter_op_num_threads = 1

            session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            tokenizer = spm.SentencePieceProcessor(
                model_file=tokenizer_path
            )

            input_names = {item.name for item in session.get_inputs()}
            required_inputs = {"audio_signal", "length"}
            if not required_inputs.issubset(input_names):
                raise RuntimeError(
                    "Unexpected ONNX inputs: "
                    + ", ".join(sorted(input_names))
                )

            self._session = session
            self._tokenizer = tokenizer
            self._model_path = model_path
            self._tokenizer_path = tokenizer_path

    @staticmethod
    def _prepare_waveform(audio_path: str | Path) -> tuple[np.ndarray, float]:
        waveform, _ = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True,
            dtype=np.float32,
        )

        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.size == 0:
            raise ValueError("Audio file is empty.")

        rms = float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64)))

        # Raise quiet microphone audio conservatively, without unlimited gain.
        peak = float(np.max(np.abs(waveform)))
        if peak > 0.0:
            gain = min(TARGET_PEAK / peak, MAX_AMPLIFICATION)
            waveform = np.clip(
                waveform * gain,
                -1.0,
                1.0,
            ).astype(np.float32)

        return waveform, rms

    @staticmethod
    def _log_mel_features(waveform: np.ndarray) -> tuple[np.ndarray, int]:
        """Reproduce NeMo's inference-time FilterbankFeatures pipeline."""
        if waveform.size < HOP_LENGTH * 2:
            raise ValueError("Audio is too short for recognition.")

        emphasized = np.empty_like(waveform, dtype=np.float32)
        emphasized[0] = waveform[0]
        emphasized[1:] = waveform[1:] - PREEMPH * waveform[:-1]

        # NeMo uses torch.hann_window(periodic=False).
        window = np.hanning(WIN_LENGTH).astype(np.float32)

        stft = librosa.stft(
            emphasized,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=window,
            center=True,
            pad_mode="constant",
        )
        power_spectrum = np.abs(stft).astype(np.float32) ** 2

        mel_filter = librosa.filters.mel(
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            n_mels=N_MELS,
            fmin=0.0,
            fmax=SAMPLE_RATE / 2,
            htk=False,
            norm="slaney",
            dtype=np.float32,
        )
        features = mel_filter @ power_spectrum
        features = np.log(features + LOG_GUARD).astype(np.float32)

        # NeMo's valid feature length when STFT center=True.
        valid_frames = int(waveform.size // HOP_LENGTH)
        valid_frames = max(1, min(valid_frames, features.shape[1]))

        valid = features[:, :valid_frames]
        mean = valid.mean(axis=1, keepdims=True)
        std = valid.std(axis=1, ddof=1, keepdims=True)
        std = np.nan_to_num(std, nan=0.0, posinf=0.0, neginf=0.0)
        std = std + 1e-5

        features = (features - mean) / std
        if features.shape[1] > valid_frames:
            features[:, valid_frames:] = 0.0

        remainder = features.shape[1] % PAD_TO
        if remainder:
            features = np.pad(
                features,
                ((0, 0), (0, PAD_TO - remainder)),
                mode="constant",
                constant_values=0.0,
            )

        return features[None].astype(np.float32), valid_frames

    def transcribe_file(self, audio_path: str | Path) -> dict[str, Any]:
        self.load()
        assert self._session is not None
        assert self._tokenizer is not None

        waveform, rms = self._prepare_waveform(audio_path)
        audio_seconds = waveform.size / SAMPLE_RATE

        if rms < SILENCE_RMS_THRESHOLD:
            return {
                "text": "",
                "rms": rms,
                "audio_seconds": audio_seconds,
                "inference_seconds": 0.0,
                "silence": True,
            }

        features, valid_frames = self._log_mel_features(waveform)
        length = np.asarray([valid_frames], dtype=np.int64)

        started = time.perf_counter()
        with self._inference_lock:
            outputs = self._session.run(
                None,
                {
                    "audio_signal": features,
                    "length": length,
                },
            )
        inference_seconds = time.perf_counter() - started

        log_probs = np.asarray(outputs[0])
        token_path = log_probs[0].argmax(axis=-1).astype(np.int64)
        blank_id = int(log_probs.shape[-1] - 1)

        token_ids: list[int] = []
        previous = -1
        for token in token_path:
            token = int(token)
            if token != previous and token != blank_id:
                token_ids.append(token)
            previous = token

        text = self._tokenizer.decode(token_ids).strip()

        return {
            "text": text,
            "rms": rms,
            "audio_seconds": audio_seconds,
            "inference_seconds": inference_seconds,
            "silence": False,
        }


quran_asr = QuranASROnnx()
