"""Trusted in-process Azure evidence ingress. No cloud SDK, client-text API or publisher.

The callback thread never takes model_lock/recognition-session.lock. Only final,
standalone phrases with SDK source intervals inside admitted PCM may move state.
"""
from ameen import AmeenCoordinator
from dataclasses import dataclass
from queue import Queue, Full, Empty
from threading import RLock, Thread
import hashlib
import time
import logging
from prayer_runtime import PrayerRuntime, normalize, PHRASES, commands


# Conservative invocation syntax, not a memorized supplication script. This is
# considered only with supported standing and the explicit Qunoot context policy.
_DUA_REQUESTS = frozenset(('اغفر','ارحم','ارحمنا','ارحمني','اهدنا','اهدني',
    'عافنا','عافني','تولنا','تولني','بارك','قنا','قني','اعنا','اعني',
    'اصلح','ارزقنا','ارزقني','احفظنا','احفظني'))


def _qunoot_invocation(text):
    words=normalize(text).split()
    if (len(words)<3 or words[0]!='اللهم'
            or not all(all('\u0600'<=c<='\u06ff' and c.isalpha() for c in w) for w in words)):
        return False
    if words[1] in _DUA_REQUESTS:return True
    return len(words)>=4 and words[1:3] in (['انا','نسالك'],['اني','اسالك'])


def _incomplete_qunoot_invocation(text):
    words=normalize(text).split()
    return (words==['اللهم'] or (len(words)==2 and words[0]=='اللهم'
            and words[1] in _DUA_REQUESTS.union(('انا','اني'))))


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
    """Adapt prayer evidence to Azure source clocks and serialized Quran work.
    
        Source sample positions are absolute capture coordinates; Quran windows
        use the current buffer origin. Conversion keeps old audio from satisfying
        fresh recovery after a transport generation or recitation boundary."""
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
        self.ambiguous_cues=[]
        self.ameen=AmeenCoordinator(self)

    def quran_takbir_expected(self, evidence):
        if (not self.machine.quran_allowed() or evidence['cue']!='TAKBIR'
                or self.expected_recitation()=='SILENT'):return False
        if any(r.get('movement_takbir_tail',False) and r['epoch']==evidence['audio_context_epoch'] and
            r.get('generation',self.recitation_generation)==self.recitation_generation and
            r['start']<=evidence['sourceSampleStart']<evidence['sourceSampleEnd']<=r['end'] for r in self.quran_observations):return False
        # An expected upcoming phrase alone is NOT positive acoustic context.
        return any(r['rakah']==self.machine.rakah and r['epoch']==evidence['audio_context_epoch'] and
            r.get('generation',self.recitation_generation)==self.recitation_generation and
            r['start']<=evidence['sourceSampleStart']<evidence['sourceSampleEnd']<=r['end'] and
            (r.get('takbir_supported',False) or r.get('takbir_prefix_context',False))
            for r in self.quran_observations)

    def defer_or_apply(self, session, evidence):
        """Defer ambiguous Quran/cue overlaps until their context is resolvable.
        
                evidence is already source-qualified. Quran text containing a command
                word must not become a physical movement solely because Azure heard
                that word; final resolution retains the existing overlap safeguards."""
        if self.ambiguous_cues and evidence['cue'] in ('TASMI','TASLEEM'):
            # Distinctive later evidence recovers CURRENT posture; never replay
            # an ambiguous older Takbir as a fictitious observed Ruku.
            self.azure_decisions.append(dict(resultId=self.ambiguous_cues[0][1].get('resultId'),decision='TAKBIR_RETIRED_BY_DISTINCTIVE_'+evidence['cue']))
            self.ambiguous_cues=[]
            return self.apply_cues(session,[evidence],evidence['sourceSampleStart'])
        if self.ambiguous_cues or self.quran_takbir_expected(evidence):
            if len(self.ambiguous_cues)>=8:
                self.bridge.error='AMBIGUOUS_CUE_LIMIT';return []
            # Bounded wait on the EXISTING callback worker, never the PCM/event loop.
            self.ambiguous_cues.append((time.monotonic()+1.5,evidence))
            self.sync.set_sync_status('prayer','UNCERTAIN','QURAN_TAKBIR_AMBIGUITY','AZURE_COORDINATION')
            self.last_evidence=[dict(evidence,decision='QURAN_TAKBIR_PENDING')]
            return []
        return self.apply_cues(session,[evidence],evidence['sourceSampleStart'])

    def resolve_ambiguity(self, session, final=False):
        events=[]
        while self.ambiguous_cues:
            deadline,e=self.ambiguous_cues[0]
            rows=[r for r in self.quran_observations if r['rakah']==self.machine.rakah and
                r['epoch']==e['audio_context_epoch'] and r['end']>=e['sourceSampleEnd']]
            movement_tail=any(r.get('movement_takbir_tail',False) and r.get('generation',self.recitation_generation)==self.recitation_generation and
                r['start']<=e['sourceSampleStart']<e['sourceSampleEnd']<=r['end'] for r in rows)
            contradicted=not movement_tail and any(r.get('takbir_supported',False) and
                r.get('generation',self.recitation_generation)==self.recitation_generation and
                r['start']<=e['sourceSampleStart']<e['sourceSampleEnd']<=r['end'] for r in rows)
            expired=final or time.monotonic()>=deadline
            resolved=not contradicted and ((bool(rows) and not self.quran_takbir_expected(e)) or expired)
            if not contradicted and not resolved:break
            self.ambiguous_cues.pop(0)
            if resolved:
                self.azure_decisions.append(dict(resultId=e.get('resultId'),decision='BOUNDED_DEFERRAL_RELEASED_NO_CONFIRMED_QURAN_CONFLICT'))
                recovered_events=self.apply_cues(session,[e],e['sourceSampleStart'])
                if e.get('observedCueAlreadyDisplayed'):
                    for event in recovered_events:
                        event.update(text='',visible=False,safety='DO_NOT_DISPLAY')
                events+=recovered_events
            else:
                self.azure_decisions.append(dict(resultId=e.get('resultId'),decision=
                    'QURAN_TAKBIR_CONFLICT_HOLD' if contradicted else 'QURAN_TAKBIR_UNRESOLVED_HOLD'))
                # Do not apply later generic Takbirs to an uncertain predecessor.
                self.ambiguous_cues=[]
                self.sync.set_sync_status('prayer','UNCERTAIN','TAKBIR_NOT_MOVEMENT_CONFIRMED','AZURE_COORDINATION')
                break
        return events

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
            events=super().confirm_recitation(session, messages, markers)
            if getattr(self,'transport_gap_pending',False) and self.machine.state=='STANDING_RECITATION':
                if any(m.get('safety')=='SAFE_TO_DISPLAY' and m.get('text') and m.get('surah') is not None
                        and not m.get('context_inferred_word_indices') and not m.get('historically_recovered_word_indices') for m in messages):
                    self.transport_gap_pending=False
            return events+self.ameen.on_quran(session,messages)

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
    """Queue trusted SDK observations and validate them before state mutation.
    
        Final standalone cues require the current session, epoch, source interval
        and admitted PCM. Duplicate and stale observations cannot advance prayer.
        Callback ingress avoids model/session locks; the worker serializes state
        and publication ownership so concurrent Quran inference cannot overwrite
        a newer movement or completed prayer."""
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
        self.qunoot_opening_pending = None # One final, confined to this bridge/epoch.
        self.last_callback = 0
        self.closed = False
        self.error = None
        self.lock = RLock()
        self.queue = Queue(capacity)
        self.worker = Thread(target=self._work, daemon=True, name='azure-prayer-'+session.session_id)
        self.runtime.bridge = self
        if self.runtime.context.open_ended and getattr(self.runtime,'transport_gap_pending',False):
            self.runtime.rakah_confidence='UNCERTAIN'
            self.runtime.observed_rakah_total=None
        self.worker.start()

    @property
    def error(self):return getattr(self,'_error',None)

    @error.setter
    def error(self, value):
        self._error=value
        if value and hasattr(self,'runtime') and self.runtime.bridge is self and not self.closed:
            self.runtime.sync.set_sync_status('pipeline','UNAVAILABLE',value,'AZURE_PIPELINE')

    def _resolve_pending(self, final=False):
        with self.owner.lock,self.runtime.state_lock:
            if self.closed or self.error or self.runtime._closed_owner(self):
                self.runtime.ambiguous_cues=[]
                return
            events=self.runtime.resolve_ambiguity(self.session,final)
            if events:
                self.runtime.pending_events.extend(events);self.runtime.revision+=1
                notify=getattr(self,'notify',None)
                if notify:notify()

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
            try:item = self.queue.get(timeout=.05)
            except Empty:
                self._resolve_pending()
                continue
            try:
                if item is None:
                    return
                self._process(item)
                self._resolve_pending()
            except Exception as exc:
                self.error = 'AZURE_RECONCILIATION_FAILED:' + type(exc).__name__
            finally:
                self.queue.task_done()

    def _process(self, r):
        diagnostics=[]
        try:
            return self._process_locked(r,diagnostics)
        finally:
            for fmt,args in diagnostics:logging.getLogger('uvicorn.error').info(fmt,*args)

    def _process_locked(self, r, diagnostics):
        # Waiting for Quran/publication state must not hold PCM admission's lock.
        """Validate an SDK result and apply only context-supported fresh evidence.
        
                r contains source metadata and text, not client-authoritative movement.
                diagnostics collects observations outside critical publication work.
                Qunoot and Tilawah retain explicit context policies; Tasmi uses the
                shared posture-recovery mechanism rather than a Tilawah exception."""
        with self.owner.lock, self.runtime.state_lock, self.lock:
            before_state=self.runtime.machine.state
            transcript_eligible = False
            def decision(code):
                # Publication eligibility is independent of cue rejection. Only
                # source-validated finals reach this path; existing caption events
                # own their result and must not get a second transcript append.
                p = self.runtime
                already_queued = any(e.get('text') and
                    e.get('evidence', {}).get('resultId') == r.result_id
                    for e in p.pending_events) if transcript_eligible else False
                if transcript_eligible and not already_queued:
                    evidence = dict(spokenText=r.text, source='AZURE_CONTINUOUS_ASR',
                        resultId=r.result_id, callbackIndex=r.callback_index,
                        session_id=r.session_id, broadcastSessionId=r.broadcast_id,
                        audio_context_epoch=r.epoch, azureRecognizerEpoch=r.epoch,
                        sourceSampleStart=start, sourceSampleEnd=end,
                        offsetTicks=r.offset_ticks, durationTicks=r.duration_ticks,
                        sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND')
                    # The existing builder alone determines PRE/POST eligibility.
                    # Active prayer has no general transcript phase in this contract.
                    packet = p.general_speech_segment(self.session, evidence)
                    if packet is not None:
                        p.pending_events.append(packet)
                        notify = getattr(self, 'notify', None)
                        if notify is not None: notify()
                if code!='PARTIAL_ONLY':
                    offset=getattr(r,'offset_ticks',None);duration=getattr(r,'duration_ticks',None)
                    source_start=self.origin+offset*16000//10000000 if type(offset) is int else None
                    source_end=self.origin+((offset+duration)*16000+9999999)//10000000 if type(offset) is int and type(duration) is int else None
                    diagnostics.append((
                        '[PrayerCueDecision] session=%s broadcast=%s epoch=%s result=%s callback=%s text=%r offset=%s duration=%s admitted_end=%s decision=%s before=%s after=%s rakah=%s confidence=%s expected_epoch=%s source_start=%s source_end=%s monotonic_ns=%s', (
                        self.identity[0],self.identity[1],getattr(r,'epoch',None),getattr(r,'result_id',None),
                        getattr(r,'callback_index',None),str(getattr(r,'text',''))[:256],getattr(r,'offset_ticks',None),
                        getattr(r,'duration_ticks',None),self.fed,code,before_state,self.runtime.machine.state,
                        self.runtime.machine.rakah,self.runtime.rakah_confidence,self.identity[2],source_start,source_end,time.perf_counter_ns())))
                self.runtime.azure_decisions.append(dict(callbackIndex=getattr(r,'callback_index',None),
                    resultId=getattr(r,'result_id',None), decision=code))
                return code
            if self.session.closed or self.error or self.closed or self.runtime.bridge is not self:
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
                self.runtime.offer_standing_probe(r.text,start,end,session=self.session)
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
            previous_final_end=self.last_final_end
            self.last_final_end = end
            transcript_eligible = bool(r.text.strip())
            pending=self.qunoot_opening_pending
            self.qunoot_opening_pending=None # Only the immediately following final may complete it.
            opening_segments=None
            cue = dict(PHRASES).get(fingerprint[0])
            # One exact standalone Latin Takbir alias, after final/source/order
            # admission. This is not general translation or mixed-script repair.
            # Keep native result/fingerprint unchanged, retain recognizedText in
            # evidence, and pass Arabic spokenText through ordinary movement guards.
            canonical_cue_text = None
            if cue is None and ' '.join(r.text.strip().rstrip('.!?؟').split()).casefold() == 'allahu akbar':
                cue = 'TAKBIR'
                canonical_cue_text = 'الله أكبر'
            # Finals have already passed authenticated source/order/dedup guards.
            # Prayer/Quran classification remains conservative. A suspected cue
            # cannot establish prayer membership or block the independent
            # pre/post-prayer transcript below; captions never validate Quran.
            p = self.runtime
            if p.machine.state=='DUA':
                # A new Fatiha opening may contradict standing Qunoot. Ordinary
                # invocations/Quran quotations still follow the Dua transcript.
                p.offer_standing_probe(r.text,start,end,session=self.session,final=True)
            if p.machine.state in ('OFFLINE','ALIGNING_ROWS','PRAYER_COMPLETE','GROUP_COMPLETE'):
                _, speech_hits = commands(r.text)
                words = fingerprint[0].split()
                quran_like = False
                if cue is None and not speech_hits:
                    if not hasattr(p, 'speech_quran_grams'):
                        p.speech_quran_grams = set()
                        for canonical, *_ in self.session.environment['AYAH_WORDS'].values():
                            tokens = normalize(' '.join(canonical)).split()
                            p.speech_quran_grams.update(tuple(tokens[i:i+4]) for i in range(len(tokens)-3))
                    quran_like = any(tuple(words[i:i+4]) in p.speech_quran_grams for i in range(len(words)-3))
                contradictory = bool(speech_hits) or quran_like or p._opening_kind(r.text) is not None
                if contradictory:
                    # A possible cue/Quran quotation is not confirmed prayer
                    # context and must not poison subsequent speech eligibility.
                    pass
                elif cue is None and any('\u0600' <= c <= '\u06ff' and c.isalpha() for c in r.text):
                    evidence = dict(spokenText=r.text, source='AZURE_CONTINUOUS_ASR',
                        sourceSampleStart=start, sourceSampleEnd=end, session_id=r.session_id,
                        broadcastSessionId=r.broadcast_id, audio_context_epoch=r.epoch,
                        resultId=r.result_id, callbackIndex=r.callback_index,
                        offsetTicks=r.offset_ticks, durationTicks=r.duration_ticks,
                        azureRecognizerEpoch=r.epoch,
                        sequence_number=self.session.continuous_audio_context.next_sequence-1,
                        sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND')
                    packet = p.general_speech_segment(self.session, evidence)
                    if packet is not None:
                        p.pending_events.append(packet)
                        notify = getattr(self, 'notify', None)
                        if notify is not None: notify()
                        return decision('GENERAL_SPEECH_FINAL_SEGMENT')
            if cue=='TASLEEM' and fingerprint[0] not in ('السلام عليكم ورحمة الله','السلام عليكم ورحمة الله وبركاته'):
                return decision('TASLEEM_REQUIRES_COMPLETE_PHRASE')
            # Explicit scheduled post-ruku Witr opening may continue into the
            # same final. Never split mixed movement commands without timings.
            if (cue is None and self.runtime.machine.state in ('STANDING_UP','BOWING')
                    and self.runtime.machine.group.section=='witr'
                    and self.runtime.machine.rakah==self.runtime.machine.group.count
                    and self.runtime.rakah_confidence=='SUPPORTED'
                    and self.runtime.context.dua_policy=='WITR_POST_RUKU_EXPLICIT_PHRASE'):
                words,hits=commands(r.text)
                if (any(kind=='DUA' and fingerprint[0].startswith(phrase+' ') for phrase,kind in PHRASES)
                        and all(kind in ('DUA','TAHMID') for _,_,kind in hits)):
                    cue='DUA'
            p=self.runtime
            opening_scope=(p.machine.group_index,p.machine.rakah,p.recitation_generation,p.revision)
            contextual_entry=(p.context.prayer_name in ('Taraweeh','Qiyam')
                and p.machine.state=='STANDING_UP' and p.standing_confidence=='SUPPORTED'
                and ((p.context.open_ended and p.context.dua_policy=='CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE')
                    or (not p.context.open_ended and p.rakah_confidence=='SUPPORTED' and p.machine.group.section=='witr'
                        and p.machine.rakah==p.machine.group.count
                        and p.context.dua_policy=='WITR_POST_RUKU_EXPLICIT_PHRASE'))
                and not getattr(p,'transport_gap_pending',False))
            if contextual_entry and cue in (None,'DUA'):
                _,hits=commands(r.text)
                if all(kind in ('DUA','TAHMID') for _,_,kind in hits):
                    current=dict(text=r.text,resultId=r.result_id,sourceSampleStart=start,
                        sourceSampleEnd=end,audio_context_epoch=r.epoch)
                    retained=(pending and pending['scope']==opening_scope
                        and pending['segment']['sourceSampleEnd']==previous_final_end)
                    combined=(pending['segment']['text'].strip()+' '+r.text.strip()) if retained else r.text
                    explicit=any(kind=='DUA' and normalize(r.text).startswith(phrase+' ') for phrase,kind in PHRASES)
                    if explicit or _qunoot_invocation(r.text) or (retained and _qunoot_invocation(combined)) or cue=='DUA':
                        cue='DUA'
                        opening_segments=([pending['segment']] if retained else [])+[current]
                    elif len(r.text)<=512 and _incomplete_qunoot_invocation(r.text):
                        self.qunoot_opening_pending=dict(scope=opening_scope,segment=current)
                        return decision('QUNOOT_OPENING_AWAITING_NEXT_FINAL')
            if cue=='DUA' and len(r.text)>65536:
                return decision('DUA_TRANSCRIPT_LIMIT_OR_CONTEXT_MISMATCH')
            if opening_segments and sum(len(row['text'])+1 for row in opening_segments)-1>65536:
                return decision('DUA_TRANSCRIPT_LIMIT_OR_CONTEXT_MISMATCH')
            if (cue in (None,'DUA','TAHMID') and self.runtime.machine.state=='DUA'
                    and getattr(self.runtime,'dua_transcript',None)):
                _,hits=commands(r.text)
                if any(kind not in ('DUA','TAHMID') for _,_,kind in hits):
                    return decision('DUA_MIXED_MOVEMENT_UNSPLITTABLE')
                if not any('\u0600' <= c <= '\u06ff' and c.isalpha() for c in r.text):
                    return decision('DUA_NO_ARABIC_SPEECH')
                evidence=dict(cue='DUA_SEGMENT',spokenText=r.text,source='AZURE_CONTINUOUS_ASR',
                    sourceSampleStart=start,sourceSampleEnd=end,session_id=r.session_id,
                    broadcastSessionId=r.broadcast_id,audio_context_epoch=r.epoch,
                    resultId=r.result_id,callbackIndex=r.callback_index,
                    sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND',
                    decision='DUA_FINAL_TRANSCRIPT_SEGMENT')
                packet=self.runtime.dua_segment(self.session,evidence)
                if packet is None:return decision('DUA_TRANSCRIPT_LIMIT_OR_CONTEXT_MISMATCH')
                self.runtime.pending_events.append(packet)
                notify=getattr(self,'notify',None)
                if notify is not None:notify()
                return decision('DUA_FINAL_TRANSCRIPT_SEGMENT')
            if cue is None:
                # Retain only a complete, source-validated Fatiha-opening phrase.
                # Quran occurrence validation/publication remains in the HTTP path.
                p=self.runtime
                basmala=normalize('\u0628\u0633\u0645 \u0627\u0644\u0644\u0647 \u0627\u0644\u0631\u062d\u0645\u0646 \u0627\u0644\u0631\u062d\u064a\u0645')
                if (fingerprint[0]==basmala and (p.next_occurrence_pending
                        or (p.machine.state=='PRAYER_START' and self.session.word_progress.surah is None
                            and not self.session.word_progress.last_emitted_offset))
                        and p.recitation_phase=='EXPECTING_FATIHA'
                        and p.machine.state in ('PRAYER_START','STANDING_RECITATION')
                        and p.rakah_confidence=='SUPPORTED' and p.standing_confidence=='SUPPORTED'
                        and p.recitation_boundary is not None and p.quran_origin is not None
                        and start>p.quran_origin+p.recitation_boundary
                        and not getattr(p,'transport_gap_pending',False)):
                    retained=getattr(p,'azure_fatiha_basmala',None)
                    if not (retained and retained['identity']==self.identity
                            and retained['generation']==p.recitation_generation
                            and retained['boundary']==p.recitation_boundary):
                        p.azure_fatiha_basmala=dict(text=r.text,start=start,end=end,
                            identity=self.identity,generation=p.recitation_generation,
                            boundary=p.recitation_boundary,resultId=r.result_id,
                            rakah=p.machine.rakah,group=p.machine.group_index)
                    return decision('FATIHA_BASMALA_RETAINED_FOR_QURAN_VALIDATION')
                self.runtime.offer_standing_probe(r.text,start,end,session=self.session,final=True)
                return decision('NO_COMPLETE_STANDALONE_CUE')
            evidence = dict(cue=cue, spokenText=canonical_cue_text or r.text, source='AZURE_CONTINUOUS_ASR',
                utteranceId='azure:'+r.result_id, sourceSampleStart=start, sourceSampleEnd=end,
                acousticIslandStart=start, acousticIslandEnd=end,
                sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND',
                session_id=r.session_id, broadcastSessionId=r.broadcast_id,
                audio_context_epoch=r.epoch, resultId=r.result_id,
                azureRecognizerEpoch=r.epoch,
                offsetTicks=r.offset_ticks, durationTicks=r.duration_ticks,
                sequence_number=self.session.continuous_audio_context.next_sequence-1,
                callbackIndex=r.callback_index)
            if canonical_cue_text is not None:
                evidence['recognizedText'] = r.text
            self.runtime.last_evidence = []
            if opening_segments:
                # Original final text/timestamps above remain unmodified. Earlier
                # buffered words carry their own real source intervals, not a
                # fabricated single SDK utterance or invented word timestamps.
                evidence['qunootOpeningSegments']=opening_segments
                evidence['qunootOpeningText']=' '.join(row['text'].strip() for row in opening_segments)
            gap_takbir=cue=='TAKBIR' and getattr(self.runtime,'transport_gap_pending',False)
            gaps=getattr(self.session,'transport_gaps',())
            fresh_initial_opening=(gap_takbir and before_state in ('OFFLINE','ALIGNING_ROWS')
                and self.runtime.machine.rakah==0 and self.runtime.machine.group_index==0
                and self.runtime.recitation_generation==0 and bool(gaps)
                and gaps[-1]['context_epoch']==self.identity[2]
                and gaps[-1]['sourceStart']==self.origin
                and start>self.origin and self.next_pcm_sequence>1)
            # Source/session/final/standalone/order checks above and contiguous
            # PCM admission remain mandatory. A cue touching the replacement
            # boundary may be clipped; an in-prayer Takbir remains ambiguous.
            # Let the existing validator decide the INITIAL opening, never force
            # a posture or replay movements presumed lost inside the gap.
            events = ([] if gap_takbir and not fresh_initial_opening
                      else self.runtime.defer_or_apply(self.session, evidence))
            if (fresh_initial_opening and events
                    and self.runtime.machine.state=='PRAYER_START'):
                self.runtime.transport_gap_pending=False
                evidence['openingAfterRecovery']=dict(sourceOrigin=self.origin,
                    contextEpoch=self.identity[2],sourceSampleStart=start,
                    sourceSampleEnd=end,retroactiveEvents=[])
            if cue=='TAKBIR' and not events:
                # Observed speech is independent of an inferred movement. Do not
                # commit a generic cue as posture/count evidence after an outage.
                evidence['decision']='OBSERVED_TAKBIR_MOVEMENT_UNCONFIRMED'
                evidence['observedCueAlreadyDisplayed']=True
                evidence['movementConfirmed']=False
                events=[self.runtime.event(self.session,before_state,evidence)]
                events[0].update(eventType='SPOKEN_PHRASE',movementConfirmed=False)
                self.runtime.last_evidence=[evidence]
            if cue=='TASMI' and self.runtime.machine.state=='STANDING_UP':
                self.runtime.transport_gap_pending=False
            if cue=='TASLEEM' and events and self.runtime.machine.state in ('GROUP_COMPLETE','PRAYER_COMPLETE'):
                # A trusted ending closes the ambiguous old movement history.
                # It does not certify audio restoration or the performed count.
                self.runtime.transport_gap_pending=False
            evidence.update(uploadedSampleStart=self.origin, uploadedSampleEnd=self.fed)
            evidence.pop('speechEnergyThreshold', None)  # No VAD claim for SDK spans.
            for row in self.runtime.last_evidence:
                row.update(uploadedSampleStart=self.origin, uploadedSampleEnd=self.fed)
                row.pop('speechEnergyThreshold', None)
            self.runtime.pending_events.extend(events)
            if events:
                # A caption-only observation must not invalidate concurrent Quran work.
                if any(e.get('eventType')!='SPOKEN_PHRASE' for e in events):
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
        self._resolve_pending(final=True)
        self.queue.put(None)
        self.worker.join(5)
        if self.worker.is_alive():
            raise RuntimeError('AZURE_WORKER_STOP_TIMEOUT')
        if self.error:
            raise RuntimeError(self.error)
