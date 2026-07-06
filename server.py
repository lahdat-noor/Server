# Add this import near the top of the server file:
import uuid


# Replace transcribe_quran_audio with this version.
# It checks silence using the original level, then applies bounded gain so
# quiet recitation is not sent to Whisper at an extremely low amplitude.
def transcribe_quran_audio(audio_path):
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

    # Bounded normalization for quiet live microphone/playback audio.
    # Do not use unlimited peak normalization because it can amplify noise.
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


# Replace the /upload-audio endpoint with this version.
# The important change is a UNIQUE temporary WAV path per request.
# The old shared latest_imam_chunk.wav can be overwritten by another live
# request before the queued request reaches model_lock.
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

        total_seconds = (
            time.perf_counter() - request_start
        )

        return {
            "success": True,
            "filename": audio.filename,
            "size_bytes": len(audio_bytes),
            "audio_rms": round(rms, 6),
            "transcription": transcription,
            "inference_seconds": round(
                inference_seconds,
                2
            ),
            "total_seconds": round(
                total_seconds,
                2
            ),
            "result": result,
            "messages": messages
        }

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
