"""Standalone, private listening API for Lahdat Noor.

Attach this router to the existing FastAPI app WITHOUT changing server.py.
Shares original NeMo model, its model_lock, canonical word-progress and rolling audio context.
Does not use broadcast registry, Scheduling, Supabase or imam publication.

Deployment is single-process: keep one uvicorn worker/one Space replica.
"""
import hmac
import io
import logging
import os
import secrets
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import APIRouter, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse

import server as quran
from listening_azure import ListeningAzure, ListeningAzureError

logger = logging.getLogger('lahdat.listening')
router = APIRouter(tags=['Private Listening'])
RATE = 16000
MAX_CLIP_BYTES = 16000 * 2 * 3 + 256   # <= 3s raw PCM + WAV header
MAX_SESSIONS = 6
SESSION_TTL = 20 * 60
MAX_TOTAL_SECONDS = 60 * 60

@dataclass
class Listener:
    session_id: str
    token: str
    azure: ListeningAzure
    recognition: object
    lock: object = field(default_factory=threading.RLock, repr=False)
    next_seq: int = 1
    last_response: dict = None
    created: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    closed: bool = False
    in_prayer: bool = False
    occurrence_id: int = 0
    event_ordinal: int = 0

_sessions = {}
_registry_lock = threading.RLock()


def _error(code, status=400):
    return JSONResponse(status_code=status, content={'success': False, 'error': code})


def _feature_on():
    return os.getenv('ENABLE_LISTENING_AZURE', 'false').strip().lower() == 'true'


def _check_auth(listener, capability):
    return bool(capability and hmac.compare_digest(listener.token, capability))


def _cleanup():
    now = time.monotonic()
    with _registry_lock:
        expired = [(k, v) for k, v in _sessions.items()
                   if now - v.touched > SESSION_TTL or now - v.created > MAX_TOTAL_SECONDS]
        # Do not delete a session while its request is running.
        for sid, listener in expired:
            if not listener.lock.acquire(blocking=False):
                continue
            try:
                if _sessions.get(sid) is listener:
                    listener.closed = True
                    try:
                        listener.azure.close()
                    except Exception:
                        logger.exception('Azure close failed during listening cleanup')
                    del _sessions[sid]
            finally:
                listener.lock.release()


def _read_wav(payload):
    if not payload or len(payload) > MAX_CLIP_BYTES:
        raise ValueError('INVALID_AUDIO_SIZE')
    try:
        with wave.open(io.BytesIO(payload), 'rb') as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != RATE or f.getcomptype() != 'NONE':
                raise ValueError('EXPECTED_16K_MONO_PCM16_WAV')
            frames = f.getnframes()
            if frames < RATE // 4 or frames > RATE * 3:
                raise ValueError('INVALID_AUDIO_DURATION')
            pcm = f.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError('TRUNCATED_AUDIO')
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        return pcm, samples
    except (wave.Error, EOFError) as exc:
        raise ValueError('INVALID_PCM_WAV') from exc


def _caption(listener, text, kind, *, cue=None):
    listener.event_ordinal += 1
    # Private caption/cue metadata; Quran itself uses the strict original RC1 contract.
    result = dict(
        action='SHOW_INFO',
        displayType='PRAYER_EVENT' if cue else 'GENERAL_SPEECH',
        safety='SAFE_TO_DISPLAY', visible=True,
        text=text, display_text=text, displaySequence=listener.event_ordinal,
        speechTranscriptId=str(listener.event_ordinal),
        speechSegmentIndex=0, speechTranscriptPhase='START',
        speechPhase='PRE_PRAYER', contractVersion=2,
        eventType='SHOW_INFO', presentationLayer='GENERAL_SPEECH_TRANSCRIPT',
        clearPolicy='CONFIRMED_SPEECH_EXIT', durationMs=0,
        sessionId=listener.session_id,
        broadcastSessionId='listening:' + listener.session_id,
        messageId=f'{listener.session_id}:display:{listener.event_ordinal}',
        source='AZURE_CONTINUOUS_ASR',
    )
    if cue:
        result.update(cue=cue, eventType='SPOKEN_PHRASE', contractVersion=2,
                      presentationLayer='TEMPORARY_PHRASE',
                      clearPolicy='LOCAL_MESSAGE_TOKEN', durationMs=3500)
    return result


def _apply_azure(listener, cues, ordinary):
    output, events = [], []
    ordered = sorted([dict(e, _kind='cue') for e in cues] +
                     [dict(e, _kind='speech') for e in ordinary],
                     key=lambda e: (e.get('sourceSampleStart', 0), e.get('sourceSampleEnd', 0)))
    for evidence in ordered:
        text = str(evidence.get('spokenText', '')).strip()
        if not text:
            continue
        cue = evidence.get('cue') if evidence['_kind'] == 'cue' else None
        if cue == 'TAKBIR':
            listener.in_prayer = True
        elif cue == 'TASLEEM':
            listener.in_prayer = False
        # Every recognized phrase is visible, including Allahu Akbar.
        output.append(_caption(listener, text, 'AZURE', cue=cue))
        if cue:
            events.append(dict(cue=cue, spokenText=text, source='AZURE_CONTINUOUS_ASR',
                               prayer_state='PRAYING' if listener.in_prayer else 'NOT_IN_PRAYER',
                               confidence='RECOGNIZED_PHRASE_ONLY'))
    return output, events


def _quran_packet(listener, message):
    """Adapt original canonical word-progress messages to original RC1 display contract.

    The coordinates and words are supplied by the ORIGINAL progress tracker,
    never constructed by fuzzy matching a free-form preview in Unity.
    """
    progress = listener.recognition.word_progress
    source = dict(message)
    if source.get('safety') != 'SAFE_TO_DISPLAY' or not source.get('text'):
        return None
    listener.event_ordinal += 1
    common = dict(source, sessionId=listener.session_id,
                  broadcastSessionId='listening:' + listener.session_id,
                  messageId=f'{listener.session_id}:display:{listener.event_ordinal}',
                  displaySequence=listener.event_ordinal, visible=True)
    if source.get('decision') == 'BASMALA_DISPLAY' and source.get('surah') is None:
        common.update(action='SHOW_QURAN', displayType='STANDALONE',
                      standaloneType='BASMALA', text=source['text'],
                      display_text=source['text'])
        return common
    surah, ayah = source.get('surah'), source.get('ayah')
    start, end = source.get('matched_start_word'), source.get('matched_end_word')
    if not (isinstance(surah, int) and isinstance(ayah, int) and
            isinstance(start, int) and isinstance(end, int) and
            end > start and (surah, ayah) in quran.AYAH_WORDS):
        return None
    canonical_words = quran.AYAH_WORDS[(surah, ayah)][0]
    if end > len(canonical_words):
        return None
    observed_text = progress.publication_text(source)
    # Receiver requires an unambiguous one-to-one canonical word span.
    if len(observed_text.split()) != end - start:
        logger.warning('Listening Quran span rejected: %s:%s %s:%s', surah, ayah, start, end)
        return None
    common.update(action='SHOW_QURAN', displayType='QURAN',
                  text=observed_text, display_text=observed_text,
                  wordStart=start, wordEnd=end,
                  canonicalWordCount=len(canonical_words),
                  recitationOccurrenceId=listener.occurrence_id,
                  ayahComplete=bool(end == len(canonical_words) and
                                    progress.last_full_ayah == (surah, ayah)))
    return common


def _recognize_quran(listener, samples):
    """Use original per-session rolling audio and installed word cursor.

    The model_lock and listener.lock are held by the calling request.
    No imam HTTP endpoint, publication or broadcast session is involved.
    """
    state = listener.recognition.continuous_audio_context
    with listener.recognition.activate():
        state.append(samples)
        rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
        if rms < quran.SILENCE_RMS_THRESHOLD:
            state.record_recognition_outcome(0, attempted=False)
            return [], 'AUDIO_CONTEXT_SILENCE'
        inference_audio = state.inference_audio()
        if len(inference_audio) < RATE // 4:
            return [], 'AUDIO_TOO_SHORT'
        temp = quran.AUDIO_DIR / ('listen_' + uuid.uuid4().hex + '.wav')
        try:
            sf.write(str(temp), inference_audio, RATE, subtype='PCM_16')
            with torch.inference_mode():
                hypothesis = quran.recognizer_model.transcribe([str(temp)])
            item = hypothesis[0] if hypothesis else ''
            if isinstance(item, list):
                item = item[0] if item else ''
            transcription = str(item.text if hasattr(item, 'text') else item).strip()
            if not transcription:
                state.record_recognition_outcome(0, attempted=True)
                return [], 'EMPTY_QURAN_TRANSCRIPT'
            progress = listener.recognition.word_progress
            if quran.INITIAL_LOCK_EVIDENCE_RECOVERY:
                progress.set_recognition_source('PRIMARY_ASR',
                    state.inference_window_start_sample,
                    state.inference_window_length_samples)
            progress._require_located_publication = False
            messages = progress.process(transcription)
            confirmed = [m for m in messages or []
                         if m.get('safety') == 'SAFE_TO_DISPLAY' and m.get('text')]
            visible = []
            for message in confirmed:
                packet = _quran_packet(listener, message)
                if packet is not None:
                    visible.append(packet)
            new_words = sum(max(0, int(m.get('matched_end_word', 0)) -
                                int(m.get('matched_start_word', 0)))
                            for m in confirmed if m.get('display_mode') == 'INCREMENTAL_WORDS')
            state.record_recognition_outcome(new_words, attempted=True)
            return visible, 'QURAN_WORD_PROGRESS' if visible else 'QURAN_WAITING_FOR_WORD_EVIDENCE'
        finally:
            temp.unlink(missing_ok=True)


@router.get('/listening/health')
def health():
    return {'success': True, 'enabled': _feature_on(),
            'mode': 'PRIVATE_LISTENING', 'publication': False}


@router.post('/listening/start')
def start():
    if not _feature_on():
        return _error('LISTENING_DISABLED', 503)
    _cleanup()
    with _registry_lock:
        if len(_sessions) >= MAX_SESSIONS:
            return _error('LISTENING_CAPACITY_REACHED', 503)
        session_id = uuid.uuid4().hex
        token = secrets.token_hex(32)
        # A new private tracker, not a broadcast/recognition registry session.
        with quran.model_lock:
            recognition = quran._create_recognition_session()
        azure = ListeningAzure(session_id, token, 0)
        try:
            azure.start()
        except Exception:
            logger.exception('Could not initialize Azure for private listening')
            try: azure.close()
            except Exception: pass
            return _error('LISTENING_AZURE_START_FAILED', 503)
        _sessions[session_id] = Listener(session_id, token, azure, recognition)
    return {'success': True, 'session_id': session_id, 'listening_token': token,
            'delivery': 'LISTENING_LOCAL_ONLY', 'prayer_state': 'NOT_IN_PRAYER'}


def _process_audio(listener, seq, payload):
    with listener.lock:
        if listener.closed:
            return _error('LISTENING_SESSION_CLOSED', 410)
        if seq == listener.next_seq - 1 and listener.last_response is not None:
            return listener.last_response
        if seq != listener.next_seq:
            return _error('Expected sequence %s, received %s' % (listener.next_seq, seq), 409)
        try:
            pcm, samples = _read_wav(payload)
        except ValueError as exc:
            return _error(str(exc), 422)
        try:
            listener.azure.feed_pcm(pcm)
            movements, speech = listener.azure.collect()
        except ListeningAzureError:
            logger.exception('Private Azure audio feed failed')
            listener.closed = True
            return _error('LISTENING_AZURE_STREAM_FAILED', 503)
        captions, cues = _apply_azure(listener, movements, speech)
        quran_messages, quran_decision = [], 'NOT_RUN'
        # NeMo + shared Quran matching must hold original model lock.
        try:
            with quran.model_lock:
                quran_messages, quran_decision = _recognize_quran(
                    listener, samples)
        except Exception:
            # Azure captions must survive Quran errors. Do not turn Takbir into 500.
            logger.exception('Private listening Quran processing failed')
            quran_decision = 'QURAN_PROCESSING_FAILED'
        result = dict(success=True, session_id=listener.session_id,
                      sequence_number=seq, delivery='LISTENING_LOCAL_ONLY',
                      publication={'status': 'not_requested'},
                      prayer_state='PRAYING' if listener.in_prayer else 'NOT_IN_PRAYER',
                      prayer_events=cues,
                      presentation_messages=captions + quran_messages,
                      quran_decision=quran_decision)
        listener.next_seq += 1
        listener.touched = time.monotonic()
        listener.last_response = result
        return result


@router.post('/listening/audio')
async def audio(audio: UploadFile = File(...), session_id: str = Form(...),
                sequence_number: int = Form(...), x_quran_session: str = Header(None)):
    if not _feature_on():
        return _error('LISTENING_DISABLED', 503)
    with _registry_lock:
        listener = _sessions.get(session_id)
    if listener is None:
        return _error('LISTENING_SESSION_NOT_FOUND', 404)
    if not _check_auth(listener, x_quran_session):
        return _error('INVALID_LISTENING_TOKEN', 401)
    payload = await audio.read(MAX_CLIP_BYTES + 1)
    # Blocking Azure feed / inference runs off the event loop.
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_process_audio, listener, sequence_number, payload)


@router.post('/listening/stop')
def stop(session_id: str = Form(...), x_quran_session: str = Header(None)):
    with _registry_lock:
        listener = _sessions.get(session_id)
    if listener is None:
        return {'success': True, 'stopped': True}
    if not _check_auth(listener, x_quran_session):
        return _error('INVALID_LISTENING_TOKEN', 401)
    with listener.lock:
        listener.closed = True
        try:
            listener.azure.close()
        except Exception:
            logger.exception('Azure stop failed for private listening')
            return _error('LISTENING_AZURE_STOP_FAILED', 503)
        with _registry_lock:
            if _sessions.get(session_id) is listener:
                del _sessions[session_id]
    return {'success': True, 'stopped': True}
