"""Listening-only Azure speech ingress; no imam publication ownership.

This module never imports the Azure SDK until RealAzureAdapter.start(). Azure
callbacks only enqueue bounded, source-scoped observations. The HTTP request
thread applies events under the existing recognition/model locks.
"""
from collections import deque
from threading import Lock
import hmac

from azure_types import Key, RATE
from prayer_runtime import normalize, PHRASES


class ListeningAzureError(RuntimeError):
    pass


class ListeningAzure:
    def __init__(self, session_id, capability, epoch, *, adapter_factory=None, max_pending=256):
        if not session_id or not capability or epoch < 0:
            raise ValueError('Invalid listening identity')
        self.key = Key(session_id, 'listening:' + session_id, epoch)
        self._capability = capability
        self.max_pending = max_pending
        self._adapter_factory = adapter_factory
        self._adapter = None
        self._lock = Lock()
        self._queue = deque()
        self.fed = 0
        self.closed = False
        self.failed = False
        self.last_result_index = 0
        self.last_final_end = 0
        self.seen_results = set()

    def start(self):
        if self._adapter is not None or self.closed:
            raise ListeningAzureError('LISTENING_AZURE_ALREADY_STARTED')
        if self._adapter_factory is None:
            from real_azure_adapter import RealAzureAdapter
            self._adapter_factory = lambda key: RealAzureAdapter(key, allow_cloud=True)
        adapter = self._adapter_factory(self.key)
        # SDK callbacks must never mutate the prayer state.
        adapter.start(self._enqueue)
        self._adapter = adapter

    def _enqueue(self, result):
        with self._lock:
            if self.closed or self.failed:
                return
            if getattr(result, 'key', None) != self.key:
                return
            if len(self._queue) >= self.max_pending:
                self.failed = True
                return
            self._queue.append(result)

    def feed_pcm(self, pcm):
        if self.closed or self.failed or self._adapter is None:
            raise ListeningAzureError('LISTENING_AZURE_UNAVAILABLE')
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2:
            raise ListeningAzureError('INVALID_LISTENING_PCM')
        self._adapter.write(pcm, self.fed + len(pcm)//2)
        self.fed += len(pcm)//2

    def collect(self):
        """Consume recognized finals; caller holds model + exact session locks.

        Returns (movement evidence, source-validated general speech). No Quran
        position is inferred here. SDK offsets are ticks relative to this stream.
        """
        with self._lock:
            if self.failed:
                raise ListeningAzureError('AZURE_LISTENING_QUEUE_OVERFLOW')
            pending = list(self._queue)
            self._queue.clear()
        movements, speech = [], []
        phrases = dict(PHRASES)
        for result in pending:
            if result.key != self.key or not result.final:
                continue
            # Shared adapter NoMatch is a control observation, not recognized
            # speech. Do not consume its ID/source range or block a later final.
            if getattr(result, 'no_match', False):
                continue
            if (not result.result_id or result.result_id in self.seen_results
                    or type(result.offset_ticks) is not int
                    or type(result.duration_ticks) is not int
                    or result.offset_ticks < 0 or result.duration_ticks <= 0):
                continue
            index = getattr(result, 'callback_index', 0)
            if not isinstance(index, int) or index <= self.last_result_index:
                continue
            start = result.offset_ticks * RATE // 10_000_000
            end = (result.offset_ticks + result.duration_ticks) * RATE // 10_000_000
            if start < self.last_final_end or end <= start or end > self.fed:
                continue
            self.last_result_index = index
            self.last_final_end = end
            self.seen_results.add(result.result_id)
            if len(self.seen_results) > 8192:
                raise ListeningAzureError('AZURE_LISTENING_RESULT_LIMIT')
            spoken = result.text.strip()
            phrase = normalize(spoken)
            cue = phrases.get(phrase)
            if not cue and spoken.rstrip(' .!?؟').casefold() == 'allahu akbar':
                cue = 'TAKBIR'
                spoken = 'الله أكبر'
            if cue == 'TASLEEM' and phrase not in (
                'السلام عليكم ورحمة الله', 'السلام عليكم ورحمة الله وبركاته'):
                cue = None
            evidence = dict(source='AZURE_CONTINUOUS_ASR', spokenText=spoken,
                resultId=result.result_id, cue=cue, utteranceId='azure:'+result.result_id,
                sourceSampleStart=start, sourceSampleEnd=end,
                acousticIslandStart=start, acousticIslandEnd=end,
                audio_context_epoch=self.key.epoch,
                sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND')
            if cue:
                movements.append(evidence)
            elif spoken:
                speech.append(evidence)
        return movements, speech

    def close(self):
        with self._lock:
            self.closed = True
            self._queue.clear()
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
