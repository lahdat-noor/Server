"""Trusted in-process Azure evidence ingress. No cloud SDK, client-text API or publisher.

The callback thread never takes model_lock/recognition-session.lock. Only final,
standalone phrases with SDK source intervals inside admitted PCM may move state.
"""
from dataclasses import dataclass
from queue import Queue, Full
from threading import RLock, Thread
import hashlib
import time
from prayer_runtime import PrayerRuntime, normalize, PHRASES


@dataclass(frozen=True)
class AzureResult:
    session_id: str
    broadcast_id: str
    epoch: int
    result_id: str
    text: str
    final: bool
    offset_ticks: int
    duration_ticks: int
    callback_index: int


class AzurePrayerRuntime(PrayerRuntime):
    external_azure = True

    def __init__(self, context):
        self.quran_origin=0
        super().__init__(context)
        self.state_lock = RLock()
        self.pending_events = []
        self.azure_decisions = []
        self.revision = 0
        self.bridge = None
        self.external_publisher=False

    @property
    def quran_audio_floor(self):
        value=getattr(self,'_capture_floor',None)
        return None if value is None or self.quran_origin is None else max(0,value-self.quran_origin)
    @quran_audio_floor.setter
    def quran_audio_floor(self,value):self._capture_floor=value

    @property
    def recitation_boundary(self):
        value=getattr(self,'_capture_boundary',None)
        return None if value is None or self.quran_origin is None else max(0,value-self.quran_origin)
    @recitation_boundary.setter
    def recitation_boundary(self,value):self._capture_boundary=value

    def observe(self, session, raw, samples, window_start, window_end, isolated=None):
        with self.state_lock:
            # Retain unchanged Quran freshness/PCM clocks, never decode movements twice.
            self.evidence.append(samples)
            self.evidence.previous_words = normalize(raw).split()
            self.evidence.previous_end = window_end
            self.evidence.observation += 1
            self.last_diagnostic = 'AZURE_FINAL_EVIDENCE_ONLY'
            if self.external_publisher:return []
            events, self.pending_events = self.pending_events, []
            return events

    def confirm_recitation(self, session, messages, markers):
        with self.state_lock:
            return super().confirm_recitation(session, messages, markers)

    def commit_cue(self, evidence):
        # SDK phrase spans are not FastConformer VAD island identities.
        self.evidence.last_cue_end = evidence['sourceSampleEnd']
        self.evidence.last_cue = evidence['cue']
        self.utterance.boundary = evidence['sourceSampleEnd']

    def quran_healthy(self):
        bridge = self.bridge
        return (bridge is not None and not bridge.closed and bridge.error is None
                and not self._closed_owner(bridge))

    @staticmethod
    def _closed_owner(bridge):
        return (bridge.session.closed or bridge.owner.state != 'active'
                or time.time() >= bridge.owner.expires_at
                or time.monotonic() >= bridge.owner.lease_until)


class AzureCueBridge:
    """One admitted audio/broadcast/epoch, one bounded worker, explicit closure.

    No automatic reconnect or reset reuse. Admission/auth is the existing server
    register/context handshake; construction is trusted server-side only.
    """
    def __init__(self, session, broadcast_id, epoch=None, *, capacity=256, origin=0):
        epoch = session.continuous_audio_context.context_epoch if epoch is None else epoch
        if not isinstance(session.prayer, AzurePrayerRuntime) or epoch < 0 or origin < 0:
            raise ValueError('INVALID_AZURE_BINDING')
        self.session = session
        self.owner = getattr(session, 'azure_owner', None)
        if (self.owner is None or self.owner.audio_id != session.session_id
                or self.owner.broadcast_id != str(broadcast_id)):
            raise ValueError('ADMITTED_BROADCAST_REQUIRED')
        self.runtime = session.prayer
        self.identity = (session.session_id, str(broadcast_id), epoch)
        self.origin = origin
        self.fed = origin
        self.next_pcm_sequence = 1
        self.pcm_records = {}
        self.finals = {}
        self.partials = {}
        self.last_final_end = origin
        self.last_callback = 0
        self.closed = False
        self.error = None
        self.lock = RLock()
        self.queue = Queue(capacity)
        self.worker = Thread(target=self._work, daemon=True, name='azure-prayer-'+session.session_id)
        self.runtime.bridge = self
        self.worker.start()

    def feed_pcm(self, sequence, start, pcm):
        """Called by admitted PCM ingress, independent of Quran inference."""
        with self.lock:
            if self.closed or self.error or self.session.closed:
                raise RuntimeError('AZURE_SESSION_CLOSED')
            record = (start, len(pcm), hashlib.sha256(pcm).hexdigest())
            if sequence in self.pcm_records:
                if self.pcm_records[sequence] != record:
                    raise ValueError('PCM_RETRY_CONFLICT')
                return 'DUPLICATE_PCM'
            if sequence != self.next_pcm_sequence or start != self.fed or not pcm or len(pcm) % 2:
                raise ValueError('PCM_GAP_OR_ORDER')
            if len(self.pcm_records) >= 16384:
                self.error = 'PCM_LEDGER_LIMIT'
                raise RuntimeError(self.error)
            self.pcm_records[sequence] = record
            self.next_pcm_sequence += 1
            self.fed += len(pcm)//2
            return 'ACCEPTED_PCM'

    def submit(self, result):
        # Bounded, non-blocking callback path. Never holds model/session locks.
        with self.lock:
            if self.closed or self.error or self.session.closed:
                return 'SESSION_CLOSED'
            try:
                self.queue.put_nowait(result)
            except Full:
                self.error = 'AZURE_RESULT_QUEUE_OVERFLOW'
                return self.error
        return 'QUEUED'

    def on_azure_observation(self, observation):
        """Compatible with RealAzureAdapter callback; no SDK import or key use."""
        k = observation.key
        if (k.audio_id, str(k.broadcast_id), k.epoch) != self.identity:
            return 'WRONG_SESSION_OR_EPOCH'
        end = ((observation.offset_ticks+observation.duration_ticks)*16000+9999999)//10000000
        if end > observation.fed_samples_at_callback:
            return 'SOURCE_NOT_YET_FED_TO_SDK'
        return self.submit(AzureResult(k.audio_id, str(k.broadcast_id), k.epoch,
            observation.result_id, observation.text, observation.final,
            observation.offset_ticks, observation.duration_ticks, observation.callback_index))

    def drain(self):
        self.queue.join()
        if self.error:
            raise RuntimeError(self.error)

    def _work(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                self._process(item)
            except Exception as exc:
                self.error = 'AZURE_RECONCILIATION_FAILED:' + type(exc).__name__
            finally:
                self.queue.task_done()

    def _process(self, r):
        # Waiting for Quran/publication state must not hold PCM admission's lock.
        with self.owner.lock, self.runtime.state_lock, self.lock:
            def decision(code):
                self.runtime.azure_decisions.append(dict(callbackIndex=getattr(r,'callback_index',None),
                    resultId=getattr(r,'result_id',None), decision=code))
                return code
            if self.session.closed or self.error:
                return decision('SESSION_CLOSED')
            if (self.owner.state != 'active' or time.time() >= self.owner.expires_at
                    or time.monotonic() >= self.owner.lease_until):
                return decision('BROADCAST_INACTIVE')
            if not isinstance(r, AzureResult) or (r.session_id, str(r.broadcast_id), r.epoch) != self.identity:
                return decision('WRONG_SESSION_OR_EPOCH')
            if (not r.result_id or type(r.offset_ticks) is not int or type(r.duration_ticks) is not int
                    or r.offset_ticks < 0 or r.duration_ticks <= 0 or type(r.final) is not bool):
                return decision('INVALID_SOURCE')
            start = self.origin + r.offset_ticks*16000//10000000
            end = self.origin + ((r.offset_ticks+r.duration_ticks)*16000+9999999)//10000000
            if not self.origin <= start < end <= self.fed:
                return decision('SOURCE_NOT_YET_ADMITTED')
            fingerprint = (normalize(r.text), start, end)
            if r.result_id in self.finals:
                return decision('DUPLICATE_FINAL' if self.finals[r.result_id] == fingerprint else 'FINAL_ID_CONFLICT')
            if r.callback_index <= self.last_callback:
                return decision('CALLBACK_ORDER')
            self.last_callback = r.callback_index
            if not r.final:
                self.partials[r.result_id] = fingerprint
                while len(self.partials) > 256:
                    self.partials.pop(next(iter(self.partials)))
                return decision('PARTIAL_ONLY')
            if len(self.finals) >= 8192 or len(self.runtime.pending_events) >= 256:
                self.error = 'AZURE_SESSION_EVIDENCE_LIMIT'
                return decision(self.error)
            self.finals[r.result_id] = fingerprint
            self.partials.pop(r.result_id, None)
            if start < self.last_final_end:
                return decision('OVERLAPPING_OR_LATE_FINAL')
            # Consume complete final source even for invalid predecessors. Never
            # save an old invalid Takbir to apply after a later state change.
            self.last_final_end = end
            cue = dict(PHRASES).get(fingerprint[0])
            if cue is None:
                return decision('NO_COMPLETE_STANDALONE_CUE')
            evidence = dict(cue=cue, spokenText=r.text, source='AZURE_CONTINUOUS_ASR',
                utteranceId='azure:'+r.result_id, sourceSampleStart=start, sourceSampleEnd=end,
                acousticIslandStart=start, acousticIslandEnd=end,
                sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND',
                session_id=r.session_id, broadcastSessionId=r.broadcast_id,
                audio_context_epoch=r.epoch, resultId=r.result_id,
                azureRecognizerEpoch=r.epoch,
                offsetTicks=r.offset_ticks, durationTicks=r.duration_ticks,
                sequence_number=self.session.continuous_audio_context.next_sequence-1,
                callbackIndex=r.callback_index)
            self.runtime.last_evidence = []
            events = self.runtime.apply_cues(self.session, [evidence], start)
            evidence.update(uploadedSampleStart=self.origin, uploadedSampleEnd=self.fed)
            evidence.pop('speechEnergyThreshold', None)  # No VAD claim for SDK spans.
            for row in self.runtime.last_evidence:
                row.update(uploadedSampleStart=self.origin, uploadedSampleEnd=self.fed)
                row.pop('speechEnergyThreshold', None)
            self.runtime.pending_events.extend(events)
            if events:
                self.runtime.revision += 1
                notify=getattr(self,'notify',None)
                if notify is not None:notify()
            return decision(self.runtime.last_evidence[-1]['decision'])

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.queue.join()
        self.queue.put(None)
        self.worker.join(5)
        if self.worker.is_alive():
            raise RuntimeError('AZURE_WORKER_STOP_TIMEOUT')
        if self.error:
            raise RuntimeError(self.error)
