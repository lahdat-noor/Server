"""Real Azure SDK seam. start() is the explicit cloud-request boundary.

No SDK import/recognizer construction at module import. No credentials in source.
"""
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread
import json, os, re, time
import logging
from azure_types import Result, RATE


# Approved replacement vocabulary, not a recovered historical GP1 Phrase List.
# Biasing recognition never establishes a movement or canonical Quran position.
ARABIC_PRAYER_PHRASES = (
    'الله أكبر', 'سمع الله لمن حمده', 'سمع الله لمن حمده ربنا ولك الحمد',
    'ربنا ولك الحمد', 'ربنا لك الحمد', 'السلام عليكم',
    'السلام عليكم ورحمة الله', 'السلام عليكم ورحمة الله وبركاته',
    'سبحان ربي الأعلى', 'اللهم اهدنا فيمن هديت', 'اللهم اهدني فيمن هديت',
    'اللهم إنا نستعينك', 'اللهم إني أستعينك', 'استووا', 'استقيموا', 'اعتدلوا',
    'بسم الله الرحمن الرحيم', 'الحمد لله رب العالمين',
)


class AdapterError(RuntimeError):
    """Stable, secret-free error code; native exception text is never forwarded."""


@dataclass(frozen=True)
class AzureObservation(Result):
    received_unix_ns: int = 0
    received_monotonic_ns: int = 0
    fed_samples_at_callback: int = 0
    sdk_session_id: str = ''
    callback_index: int = 0
    native_reason: str = ''
    no_match: bool = False


class RealAzureAdapter:
    def __init__(self, key, *, allow_cloud=False, sdk=None, environ=None,
                 journal=None, start_timeout=15., eof_timeout=15.,
                 stop_timeout=5., callback_timeout=5.):
        self.key = key
        self.allow_cloud = allow_cloud
        self.sdk = sdk
        self.environ = os.environ if environ is None else environ
        self.journal_path = journal
        self.timeouts = dict(start=start_timeout, eof=eof_timeout,
                             stop=stop_timeout, callbacks=callback_timeout)
        if any(x <= 0 for x in self.timeouts.values()):
            raise ValueError('timeouts must be positive')
        self.state = 'NEW'
        self.fed = 0
        self.error = None
        self.events = []
        self.stopped = Event()
        self.cancelled = Event()
        self.condition = Condition()
        self.operation_lock = Lock()
        self.journal_lock = Lock()
        self.active_callbacks = 0
        self.accept_callbacks = False
        self.late_callbacks = 0
        self.session_id = ''
        self.stream = self.audio = self.recognizer = self.config = None
        self.phrase_list = None
        self.handlers = []
        self.pending_operations = []
        self._secret = ''
        self._journal_file = None
        self._stream_closed = False

    def _redact(self, value):
        if isinstance(value, str):
            return value.replace(self._secret, '[REDACTED]') if self._secret else value
        if isinstance(value, dict):
            return {k: self._redact(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._redact(v) for v in value]
        return value

    def _record(self, kind, *, console=True, **fields):
        with self.journal_lock:
            row = self._redact(dict(index=len(self.events)+1, kind=kind,
                unix_ns=time.time_ns(), monotonic_ns=time.perf_counter_ns(),
                fed_samples=self.fed, **fields))
            self.events.append(row)
            if self._journal_file is not None:
                self._journal_file.write(json.dumps(row, ensure_ascii=False)+'\n')
                self._journal_file.flush()
        if console:self._emit_record(row)
        return row

    def _emit_record(self, row):
        if row['kind'] not in ('pcm_written','recognizing'):
            # Low-rate existing lifecycle/final records only. No raw native
            # JSON, credentials or per-frame/partial logging.
            diagnostic={k:v for k,v in row.items() if k not in ('native_json',)}
            if 'text' in diagnostic:diagnostic['text']=str(diagnostic['text'])[:256]
            logging.getLogger('uvicorn.error').info('[AzureNative] session=%s broadcast=%s epoch=%s %s',
                self.key.audio_id,self.key.broadcast_id,self.key.epoch,json.dumps(diagnostic,ensure_ascii=False))

    def _run_bounded(self, factory, timeout, label):
        done = Event()
        outcome = []
        def work():
            try:
                factory().get()
                outcome.append(True)
            except Exception:
                outcome.append(False)
            finally:
                done.set()
        thread = Thread(target=work, daemon=True, name='azure-'+label)
        self.pending_operations.append(thread)
        thread.start()
        if not done.wait(timeout):
            raise AdapterError(label.upper()+'_TIMEOUT')
        if outcome != [True]:
            raise AdapterError(label.upper()+'_FAILED')

    @staticmethod
    def _enum(value):
        # Never serialize arbitrary cancellation/error_details text.
        return re.sub(r'[^A-Za-z0-9_.-]', '', str(value))[:96]

    def _handler(self, kind, function):
        def wrapped(event):
            with self.condition:
                if not self.accept_callbacks:
                    self.late_callbacks += 1
                    return
                self.active_callbacks += 1
            try:
                function(event)
            except Exception:
                self.error = self.error or 'CALLBACK_FAILED'
                self._record('callback_error', callback=kind, code='CALLBACK_FAILED')
            finally:
                with self.condition:
                    self.active_callbacks -= 1
                    self.condition.notify_all()
        return wrapped

    def _recognized(self, event, final):
        native = event.result
        reason = self._enum(native.reason)
        text = native.text or ''
        offset = int(native.offset)
        duration = int(native.duration)
        if offset < 0 or duration < 0:
            raise ValueError('negative SDK coordinates')
        row = self._record('recognized' if final else 'recognizing', console=False,
            text=text, result_id=native.result_id, final=final,
            offset_ticks=offset, duration_ticks=duration, reason=reason,
            sdk_session_id=getattr(event, 'session_id', self.session_id),
            native_json=getattr(native, 'json', None))
        try:
            expected = self.sdk.ResultReason.RecognizedSpeech if final else self.sdk.ResultReason.RecognizingSpeech
            no_match = final and native.reason == getattr(self.sdk.ResultReason, 'NoMatch', None)
            if native.reason != expected and not no_match:
                return
            if no_match and (not self.session_id or
                    getattr(event, 'session_id', self.session_id) != self.session_id):
                return  # Ambiguous SDK-session ownership cannot retract a caption.
            observation = AzureObservation(self.key, native.result_id, text, final,
                offset, duration, row['unix_ns'], row['monotonic_ns'],
                row['fed_samples'], getattr(event, 'session_id', self.session_id),
                row['index'], reason, no_match)
            self.callback(observation)
        finally:
            # Deliver evidence before potentially slow console I/O.
            self._emit_record(row)

    def _session_started(self, event):
        self.session_id = getattr(event, 'session_id', '')
        self._record('session_started', sdk_session_id=self.session_id)

    def _session_stopped(self, event):
        row=self._record('session_stopped', console=False, sdk_session_id=getattr(event, 'session_id', self.session_id),
                     unexpected=self.state=='RUNNING' and not self._stream_closed,adapter_state=self.state)
        self.stopped.set()
        self._emit_record(row)

    def _cancelled(self, event):
        # Python SDK cancellation fields live on cancellation_details, not event.
        # Direct fields remain a compatibility path for the original test seam.
        details = getattr(event, 'cancellation_details', None)
        source = details if details is not None else event
        native_reason = getattr(source, 'reason', None)
        reason = self._enum(native_reason if native_reason is not None else 'Unknown')
        code = self._enum(getattr(source, 'error_code', 'Unknown'))
        normal = native_reason == getattr(self.sdk.CancellationReason, 'EndOfStream', object())
        if not normal:
            self.error = self.error or 'SDK_CANCELLED'
        row=self._record('cancelled', console=False, reason=reason, error_code=code,
                     details_omitted=True, normal_end_of_stream=normal,
                     diagnostic_source='cancellation_details' if details is not None else 'direct_compatibility',
                     adapter_state=self.state)
        self.cancelled.set()
        # Cancellation ends useful input even if SessionStopped follows later.
        self.stopped.set()
        self._emit_record(row)

    def start(self, callback):
        with self.operation_lock:
            if self.state != 'NEW':
                raise AdapterError('START_REQUIRES_NEW_ADAPTER')
            if not self.allow_cloud:
                raise AdapterError('CLOUD_EXECUTION_NOT_AUTHORIZED')
            secret = self.environ.get('AZURE_SPEECH_KEY', '').strip()
            region = self.environ.get('AZURE_SPEECH_REGION', '').strip()
            if not secret or not re.fullmatch(r'[a-z0-9-]+', region):
                raise AdapterError('AZURE_ENVIRONMENT_MISSING_OR_INVALID')
            self._secret = secret
            self.callback = callback
            if self.journal_path is not None:
                self._journal_file = open(self.journal_path, 'x', encoding='utf-8')
            self.state = 'STARTING'
            self.accept_callbacks = True
            try:
                if self.sdk is None:
                    import azure.cognitiveservices.speech as speechsdk
                    self.sdk = speechsdk
                self.config = self.sdk.SpeechConfig(subscription=secret, region=region)
                self.config.speech_recognition_language = 'ar-SA'
                self.config.output_format = self.sdk.OutputFormat.Detailed
                self.config.request_word_level_timestamps()
                fmt = self.sdk.audio.AudioStreamFormat(samples_per_second=RATE, bits_per_sample=16, channels=1)
                self.stream = self.sdk.audio.PushAudioInputStream(stream_format=fmt)
                self.audio = self.sdk.audio.AudioConfig(stream=self.stream)
                self.recognizer = self.sdk.SpeechRecognizer(speech_config=self.config, audio_config=self.audio)
                # Apply to every recognizer instance before its first start,
                # including replacement transport generations. SDK default weight
                # 1.0 supplies the approved initial bias; it cannot guarantee a
                # phrase or Arabic-script output. Keep native results untouched.
                self.phrase_list = self.sdk.PhraseListGrammar.from_recognizer(self.recognizer)
                for phrase in ARABIC_PRAYER_PHRASES:
                    self.phrase_list.addPhrase(phrase)
                for name, handler in [('recognizing', lambda e: self._recognized(e, False)),
                        ('recognized', lambda e: self._recognized(e, True)),
                        ('session_started', self._session_started),
                        ('session_stopped', self._session_stopped), ('canceled', self._cancelled)]:
                    wrapped = self._handler(name, handler)
                    signal = getattr(self.recognizer, name)
                    signal.connect(wrapped)
                    self.handlers.append((signal, wrapped))
                self._record('start_requested', language='ar-SA', pcm='s16le/mono/16000',
                             phrase_list=True, phrase_count=len(ARABIC_PRAYER_PHRASES),
                             phrase_weight=1.0, custom_segmentation=False)
                self._run_bounded(self.recognizer.start_continuous_recognition_async,
                                  self.timeouts['start'], 'start')
                if self.error or self.stopped.is_set():
                    raise AdapterError(self.error or 'SESSION_ENDED_DURING_START')
                self.state = 'RUNNING'
            except Exception as exc:
                self.error = str(exc) if isinstance(exc, AdapterError) else 'INITIALIZATION_FAILED'
                self._record('start_failed', code=self.error)
                self._cleanup()
                self.state = 'CLOSED'
                raise AdapterError(self.error) from None

    def write(self, pcm, fed_end):
        with self.operation_lock:
            if self.state != 'RUNNING' or self.error or self.stopped.is_set():
                raise AdapterError('STREAM_NOT_RUNNING')
            if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2 or fed_end != self.fed+len(pcm)//2:
                raise AdapterError('INVALID_PCM_OR_SAMPLE_ORDER')
            before = self.fed
            self.fed = fed_end  # A synchronous SDK callback can see this write.
            try:
                self.stream.write(pcm)
            except Exception:
                self.error = 'STREAM_WRITE_FAILED'
                self._record('write_failed', start=before, end=fed_end)
                raise AdapterError(self.error) from None
            self._record('pcm_written', start=before, end=fed_end, bytes=len(pcm))

    def _close_input(self):
        if self.stream is not None and not self._stream_closed:
            self.stream.close()
            self._stream_closed = True

    def _cleanup(self):
        # Called from the owner thread, never an SDK callback thread.
        try: self._close_input()
        except Exception: self.error = self.error or 'STREAM_CLOSE_FAILED'
        if self.recognizer is not None:
            try:
                self._run_bounded(self.recognizer.stop_continuous_recognition_async,
                                  self.timeouts['stop'], 'stop')
            except AdapterError as exc:
                self.error = self.error or str(exc)
                self._record('stop_failed', code=str(exc))
        with self.condition:
            self.accept_callbacks = False
        for signal, handler in self.handlers:
            # Each signal belongs exclusively to this adapter's recognizer.
            # Python SDK 1.53 exposes disconnect_all(), not disconnect(handler).
            try: signal.disconnect_all()
            except Exception: self.error = self.error or 'HANDLER_DISCONNECT_FAILED'
        deadline = time.monotonic()+self.timeouts['callbacks']
        with self.condition:
            while self.active_callbacks:
                left = deadline-time.monotonic()
                if left <= 0:
                    self.error = self.error or 'CALLBACK_DRAIN_TIMEOUT'
                    break
                self.condition.wait(left)
        # Native handles have Python-owned lifetime. Release only after native
        # operations/callbacks finish; retain references on timeout until process exit.
        pending = any(t.is_alive() for t in self.pending_operations)
        self._record('cleanup_complete', pending_native_operation=pending,
                     active_callbacks=self.active_callbacks, error=self.error)
        if not pending and not self.active_callbacks:
            self.handlers.clear()
            self.phrase_list = None
            self.recognizer = self.audio = self.stream = self.config = None
        if self._journal_file is not None and not self.active_callbacks:
            self._journal_file.close()
            self._journal_file = None

    def close(self):
        with self.operation_lock:
            if self.state == 'CLOSED':
                return
            if self.state == 'NEW':
                self.state = 'CLOSED'
                return
            self.state = 'DRAINING'
            self._record('input_eof')
            try:
                self._close_input()
            except Exception:
                self.error = self.error or 'STREAM_CLOSE_FAILED'
            # Let the service emit its final tail before requesting stop.
            if not self.stopped.wait(self.timeouts['eof']):
                self.error = self.error or 'EOF_FINALIZATION_TIMEOUT'
                self._record('eof_timeout')
            self._cleanup()
            self.state = 'CLOSED'
            if self.error:
                raise AdapterError(self.error)
