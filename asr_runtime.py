"""Exact native FastConformer load and boot warmup; no model instance at import."""
import time
import numpy as np
import soundfile as sf
import torch
import nemo.collections.asr as nemo_asr
from huggingface_hub import hf_hub_download

def load_full_context_model():
    """Load the native full-context checkpoint and return path, model and device.
    
    This explicit boot operation may download weights and allocate accelerator
    memory. Failures propagate so callers cannot advertise an unavailable model."""
    print("Loading FastConformer Quran model in FULL-CONTEXT POST baseline mode...")

    try:
        model_path = hf_hub_download(
            repo_id="mohammed/fastconformer-quran-ar",
            filename="phase3_full/phase3_full_wer0.0014.nemo"
        )

        # IMPORTANT: do not convert the checkpoint to causal/cache-aware streaming.
        # The active Quran route decodes complete WAV views through the normal
        # full-context transcribe() path. The separate PCM WebSocket feeds Azure;
        # it does not turn this checkpoint into a streaming recognizer.
        recognizer_model = nemo_asr.models.ASRModel.restore_from(model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        recognizer_model = recognizer_model.to(device)
        recognizer_model.eval()

        print(
            "NeMo FastConformer loaded in FULL-CONTEXT POST baseline mode | "
            f"device={device}"
        )
    except Exception as e:
        print(f"Error loading FastConformer model file: {e}")
        raise
    return model_path, recognizer_model, device

def warmup_full_context_model_once(recognizer_model, AUDIO_DIR):
    """Run one silent boot inference and remove its temporary WAV.
    
    Warmup failure is reported but does not replace model initialization failure;
    this operation does not establish recognition or Quran evidence."""
    warmup_path = AUDIO_DIR / "_warmup_full_context.wav"
    try:
        warmup_audio = np.zeros(int(1.2 * 16000), dtype=np.float32)
        sf.write(str(warmup_path), warmup_audio, 16000, subtype="PCM_16")
        started = time.perf_counter()
        with torch.inference_mode():
            recognizer_model.transcribe([str(warmup_path)])
        print(f"[POST_WARMUP_DONE] {(time.perf_counter() - started) * 1000.0:.1f} ms")
    except Exception as warmup_error:
        print(f"[POST_WARMUP_WARNING] {warmup_error}")
    finally:
        try:
            if warmup_path.exists():
                warmup_path.unlink()
        except Exception:
            pass
