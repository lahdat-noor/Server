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
from prayer_runtime import PrayerRuntime, normalize, PHRASES, commands, tasleem_phrase_count

POST_FATIHA_BASMALA_PENDING_SECONDS = 10.0


# Conservative invocation syntax, not a memorized supplication script. This is
# considered only inside an active night prayer, after source admission.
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
    no_match: bool = False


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
        self.ambiguous_cues=[]
        self.ameen=AmeenCoordinator(self)
        self.post_fatiha_basmala = None
        self.pending_post_fatiha_basmala = None

    def _basmala_scope(self, session):
        return (session.session_id, self.bridge.identity if self.bridge else None,
                self.recitation_generation, self.machine.group_index, self.machine.rakah,
                self.quran_origin)

    def admit_quran_display(self, session, message, source_end):
        """Presentation-only arbitration, under the shared publication locks.

        Record committed Fatiha evidence, not an in-flight locator snapshot.
        Never change tracker state, recitation authority or Quran accounting.
        """
        scope = self._basmala_scope(session)
        slot = self.post_fatiha_basmala
        if slot is None or slot['scope'] != scope:
            slot = self.post_fatiha_basmala = dict(scope=scope, end=None, shown=False, following=False)
        self.retire_post_fatiha_basmala(session)
        if message.get('decision') == 'BASMALA_DISPLAY':
            if slot['end'] is not None and not slot['following']:
                if slot['shown']: return False
                slot['shown'] = True
                self.pending_post_fatiha_basmala = None
        elif (message.get('surah') not in (None, 1) or
                (slot['end'] is not None and message.get('surah') is None)):
            # Canonical early text may have no location yet. Once displayed,
            # even that text must not be preceded by a late opening caption.
            slot['following'] = True
            self.pending_post_fatiha_basmala = None
        elif (message.get('surah'), message.get('ayah')) == (1, 7):
            if message.get('ayahComplete') and slot['end'] is None:
                slot['end'] = source_end
        if message.get('surah') == 1:
            slot['fatiha_source_end'] = source_end
        return True

    def retire_post_fatiha_basmala(self, session):
        candidate = self.pending_post_fatiha_basmala
        slot = self.post_fatiha_basmala
        if candidate and (candidate['scope'] != self._basmala_scope(session)
                or candidate['cue_end'] != self.evidence.last_cue_end
                or time.monotonic() >= candidate['expires_at']
                or self.machine.state != 'STANDING_RECITATION'
                or self.recitation_phase not in ('FATIHA', 'AFTER_FATIHA')
                or getattr(self, 'transport_gap_pending', False) or not self.quran_healthy()
                or not slot or slot['shown'] or slot['following']):
            self.pending_post_fatiha_basmala = None

    def retain_post_fatiha_basmala(self, session, start, end, result_id):
        """One exact, already source-admitted final; no publication authority yet."""
        self.retire_post_fatiha_basmala(session)
        slot = self.post_fatiha_basmala
        if (not slot or slot['scope'] != self._basmala_scope(session)
                or slot['end'] is not None or slot['shown'] or slot['following']
                or self.machine.state != 'STANDING_RECITATION' or self.recitation_phase != 'FATIHA'
                or self.next_occurrence_pending or self.quran_origin is None
                or getattr(self, 'transport_gap_pending', False) or not self.quran_healthy()
                or slot.get('fatiha_source_end') is None
                or not slot['fatiha_source_end'] < start < end
                or start < self.evidence.last_cue_end):
            return False
        if self.pending_post_fatiha_basmala is None:
            self.pending_post_fatiha_basmala = dict(scope=self._basmala_scope(session),
                start=start, end=end, result_id=result_id, cue_end=self.evidence.last_cue_end,
                expires_at=time.monotonic()+POST_FATIHA_BASMALA_PENDING_SECONDS)
        return True

    def resolve_post_fatiha_basmala(self, session):
        """Called only after the Fatiha-ending display has been sent, under locks."""
        self.retire_post_fatiha_basmala(session)
        candidate = self.pending_post_fatiha_basmala
        slot = self.post_fatiha_basmala
        if not candidate or not slot or slot['end'] is None: return None
        self.pending_post_fatiha_basmala = None
        return self.azure_post_fatiha_basmala(session, candidate['start'], candidate['end'], candidate['result_id'])

    def azure_post_fatiha_basmala(self, session, start, end, result_id):
        """A source-admitted exact final can publish a phrase, never a location."""
        slot = self.post_fatiha_basmala
        if (not slot or slot['scope'] != self._basmala_scope(session)
                or slot['end'] is None or slot['shown'] or slot['following']
                or self.machine.state != 'STANDING_RECITATION'
                or self.recitation_phase != 'AFTER_FATIHA'
                or self.next_occurrence_pending or self.quran_origin is None
                or getattr(self, 'transport_gap_pending', False) or not self.quran_healthy()
                or not slot['end'] < start < end
                or start < self.evidence.last_cue_end):
            return None
        # Canonical Quran database text only. No raw callback text on the wire.
        canonical = ' '.join(session.environment['AYAH_WORDS'][1, 1][1])
        # Acoustic authority is the source-admitted final above, not its visual
        # publication. Keep absolute capture coordinates: Quran buffers can reset
        # independently, so the tracker must convert/check them when consumed.
        slot['azure_receipt'] = dict(scope=slot['scope'], start=start, end=end,
            fatiha_end=slot['end'], cue_end=self.evidence.last_cue_end,
            audio_context_epoch=session.continuous_audio_context.context_epoch,
            sequence_number=session.continuous_audio_context.next_sequence-1,
            result_id=result_id)
        slot['shown'] = True
        self.pending_post_fatiha_basmala = None
        return dict(mode='QURAN', action='SHOW_QURAN', contractVersion=1,
            displayType='STANDALONE', standaloneType='BASMALA',
            surah=None, ayah=None, text=canonical, display_text=canonical,
            canonical_text=canonical, matched_start_word=0, matched_end_word=4,
            display_mode='FULL_PHRASE', decision='BASMALA_DISPLAY', safety='SAFE_TO_DISPLAY',
            currentState=self.machine.state,
            evidence=dict(source='AZURE_CONTINUOUS_ASR', resultId=result_id,
                sourceSampleStart=start, sourceSampleEnd=end,
                azureRecognizerEpoch=self.bridge.identity[2],
                recitationGeneration=self.recitation_generation))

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
        if self.ambiguous_cues and (evidence['cue'] in ('TASMI','TASLEEM')
                or (evidence['cue']=='DUA' and self.context.event_driven
                    and evidence.get('qunootOpeningSegments'))):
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
            # Retire before fresh Quran evidence can clear a transport-gap flag.
            # This changes only the pending caption, not recovery authorization.
            self.retire_post_fatiha_basmala(session)
            events=super().confirm_recitation(session, messages, markers)
            if getattr(self,'transport_gap_pending',False) and self.machine.state=='STANDING_RECITATION':
                if any(m.get('safety')=='SAFE_TO_DISPLAY' and m.get('text') and m.get('surah') is not None
                        and not m.get('context_inferred_word_indices') and not m.get('historically_recovered_word_indices') for m in messages):
                    self.transport_gap_pending=False
            return events+self.ameen.on_quran(session,messages)

    def commit_cue(self, evidence):
        # SDK phrase spans are not FastConformer VAD island identities.
        self.evidence.last_cue_end = evidence['sourceSampleEnd']
        self.pending_post_fatiha_basmala = None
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
        self.invalidated_partials = set()
        self.dua_partial_source = None
        self.last_final_end = origin
        self.qunoot_opening_pending = None # One final, confined to this bridge/epoch.
        self.partial_opening = None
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
            observation.offset_ticks, observation.duration_ticks, observation.callback_index,
            getattr(observation,'no_match',False)))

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

    def _strong_qunoot_opening(self, text):
        words,hits=commands(text)
        if any(kind not in ('DUA','TAHMID') for _,_,kind in hits):return False
        value=normalize(text)
        strong=(_qunoot_invocation(text) or any(kind=='DUA' and
            (value==phrase or value.startswith(phrase+' ')) for phrase,kind in PHRASES))
        if not strong:return False
        return not (len(words)>=4 and any(tokens[j:j+4]==words[:4]
            for tokens,*_ in self.session.environment['AYAH_WORDS'].values()
            for j in range(len(tokens)-3)))

    def _partial_dua(self, r, start, end):
        p=self.runtime
        if len(r.text)>65536:return 'DUA_PARTIAL_LIMIT'
        evidence=dict(cue='DUA_SEGMENT',spokenText=r.text,source='AZURE_CONTINUOUS_ASR',
            resultId=r.result_id,callbackIndex=r.callback_index,audio_context_epoch=r.epoch,azureRecognizerEpoch=r.epoch,
            sourceSampleStart=start,sourceSampleEnd=end,recognitionFinal=False,
            sourceBoundaryKind='AZURE_SDK_ESTIMATED_PHRASE_NOT_VAD_ISLAND')
        if not p.context.event_driven or getattr(p,'transport_gap_pending',False):return None
        if p.machine.state=='DUA' and getattr(p,'dua_transcript',None):
            _,hits=commands(r.text)
            if any(kind not in ('DUA','TAHMID') for _,_,kind in hits):return 'DUA_PARTIAL_MIXED_MOVEMENT_HOLD'
            if not any('\u0600'<=c<='\u06ff' and c.isalpha() for c in r.text):return None
            t=p.dua_transcript
            if t['admission_state'] and not self._strong_qunoot_opening(r.text):return 'DUA_PARTIAL_OPENING_REVISION_HOLD'
            packet=p.dua_partial(self.session,evidence)
            events=[packet] if packet else []
        else:
            # Early admission needs positive posture, not a count/Witr assumption.
            # Missing both Ruku and rising still uses the stronger existing FINAL path.
            if (p.machine.state not in ('STANDING_UP','BOWING')
                    or p.standing_confidence not in ('SUPPORTED','RECOVERED_FROM_TASMI')
                    or p.context.dua_policy!='CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE'
                    or len(normalize(r.text).split())<4 or not self._strong_qunoot_opening(r.text)):
                self.partial_opening=None
                return None
            scope=(p.machine.group_index,p.machine.rakah,p.recitation_generation,p.revision,r.epoch)
            key=(r.result_id,start,tuple(normalize(r.text).split()[:4]),scope)
            prior=self.partial_opening
            if not prior or prior['key']!=key:
                self.partial_opening=dict(key=key,first_end=end)
                return 'QUNOOT_PARTIAL_AWAITING_STABILITY'
            if end-prior['first_end']<3200:return 'QUNOOT_PARTIAL_AWAITING_STABILITY'
            evidence.update(cue='DUA',qunootProvisional=True,
                qunootOpeningSegments=[dict(text=r.text,resultId=r.result_id,
                    sourceSampleStart=start,sourceSampleEnd=end,audio_context_epoch=r.epoch)],
                acousticIslandStart=start,acousticIslandEnd=end)
            events=p.defer_or_apply(self.session,evidence)
            if events:p.revision+=1 # Invalidate concurrent Quran before publication.
            self.partial_opening=None
        # Match the FINAL path's source diagnostics: SDK intervals are not VAD
        # islands, and their admission clock is the PCM ledger, not the HTTP buffer.
        evidence.update(uploadedSampleStart=self.origin,uploadedSampleEnd=self.fed)
        evidence.pop('speechEnergyThreshold',None)
        for row in p.last_evidence:
            if row.get('resultId')==r.result_id:
                row.update(uploadedSampleStart=self.origin,uploadedSampleEnd=self.fed)
                row.pop('speechEnergyThreshold',None)
        p.pending_events.extend(events)
        if events:
            self.dua_partial_source=((r.epoch,r.result_id,start),r.offset_ticks,r.offset_ticks+r.duration_ticks)
            notify=getattr(self,'notify',None)
            if notify is not None:notify()
            return 'DUA_PROVISIONAL_SNAPSHOT'
        return 'DUA_PARTIAL_HELD'

    def _process_locked(self, r, diagnostics):
        # Waiting for Quran/publication state must not hold PCM admission's lock.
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
                # High-rate provisional revisions never add speech-content logs.
                if getattr(r,'final',False):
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
            key=(r.epoch,r.result_id,start)
            if r.no_match:
                t=getattr(self.runtime,'dua_transcript',None)
                if (not r.final or not t or not t['provisional'] or
                        t['provisional_key']!=key or end<t['partial_end'] or
                        self.dua_partial_source is None or self.dua_partial_source[0]!=key or
                        r.offset_ticks!=self.dua_partial_source[1] or
                        r.offset_ticks+r.duration_ticks<self.dua_partial_source[2]):
                    return decision('NOMATCH_UNRELATED_OR_AMBIGUOUS')
                if len(self.invalidated_partials)>=8192 or len(self.runtime.pending_events)>=256:
                    self.error='AZURE_SESSION_EVIDENCE_LIMIT';return decision(self.error)
                # NoMatch is not an accepted final or prayer movement. Keep
                # confirmed text/state and allow a later valid final to reconcile.
                packet=self.runtime.invalidate_dua_provisional(self.session,dict(
                    source='AZURE_CONTINUOUS_ASR',spokenText='',resultId=r.result_id,
                    audio_context_epoch=r.epoch,azureRecognizerEpoch=r.epoch,
                    sourceSampleStart=start,sourceSampleEnd=end))
                if packet is None:return decision('NOMATCH_NO_PROVISIONAL')
                self.invalidated_partials.add(key)
                self.runtime.pending_events.append(packet)
                self.runtime.revision+=1
                notify=getattr(self,'notify',None)
                if notify is not None:notify()
                return decision('NOMATCH_PROVISIONAL_INVALIDATED')
            if not r.final:
                if key in self.invalidated_partials:return decision('INVALIDATED_PARTIAL')
                if start<self.last_final_end:return decision('OVERLAPPING_OR_LATE_PARTIAL')
                t=getattr(self.runtime,'dua_transcript',None)
                same_provisional=t and t['provisional_key']==(r.epoch,r.result_id,start)
                if start<self.runtime.evidence.last_cue_end and not same_provisional:
                    return decision('PARTIAL_BEFORE_MOVEMENT_BOUNDARY')
                if self.partials.get(r.result_id)==fingerprint:return decision('DUPLICATE_PARTIAL')
                if len(self.runtime.pending_events)>=256:
                    self.error='AZURE_SESSION_EVIDENCE_LIMIT';return decision(self.error)
                self.runtime.offer_standing_probe(r.text,start,end,session=self.session)
                self.partials[r.result_id] = fingerprint
                while len(self.partials) > 256:
                    self.partials.pop(next(iter(self.partials)))
                return decision(self._partial_dua(r,start,end) or 'PARTIAL_ONLY')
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
            t=getattr(self.runtime,'dua_transcript',None)
            if (t and t['admission_state'] and r.text.strip() and not self._strong_qunoot_opening(r.text)):
                revoked=self.runtime.discard_dua_provisional(self.session,dict(
                    source='AZURE_CONTINUOUS_ASR',spokenText='',audio_context_epoch=r.epoch,azureRecognizerEpoch=r.epoch,
                    sourceSampleStart=start,sourceSampleEnd=end,resultId=r.result_id))
                if revoked:
                    self.runtime.pending_events.append(revoked)
                    self.runtime.revision+=1
                    notify=getattr(self,'notify',None)
                    if notify is not None:notify()
            transcript_eligible = bool(r.text.strip())
            pending=self.qunoot_opening_pending
            self.qunoot_opening_pending=None # Only the immediately following final may complete it.
            opening_segments=None
            cue = dict(PHRASES).get(fingerprint[0])
            if self.runtime.context.event_driven and tasleem_phrase_count(r.text):
                cue = 'TASLEEM'
            # Finals have already passed authenticated source/order/dedup guards.
            # Prayer/Quran classification remains conservative. A suspected cue
            # cannot establish prayer membership or block the independent
            # pre/post-prayer transcript below; captions never validate Quran.
            p = self.runtime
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
            if cue=='TASLEEM' and not (self.runtime.context.event_driven and tasleem_phrase_count(r.text)) and fingerprint[0] not in ('السلام عليكم ورحمة الله','السلام عليكم ورحمة الله وبركاته'):
                return decision('TASLEEM_REQUIRES_COMPLETE_PHRASE')
            p=self.runtime
            opening_scope=(p.machine.group_index,p.machine.rakah,p.recitation_generation,p.revision)
            contextual_entry=(p.context.event_driven
                and p.machine.state in ('STANDING_UP','BOWING','PRAYER_START','STANDING_RECITATION')
                and p.context.dua_policy=='CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE'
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
                    strong=explicit or _qunoot_invocation(r.text) or (retained and _qunoot_invocation(combined)) or cue=='DUA'
                    # Quran containing a supplication is still Quran. In particular,
                    # a canonical opening cannot be reclassified by a missed posture.
                    words=normalize(combined).split()
                    quran_opening=(len(words)>=4 and any(
                        tokens[j:j+4]==words[:4]
                        for tokens,*_ in self.session.environment['AYAH_WORDS'].values()
                        for j in range(len(tokens)-3))) if strong else False
                    if strong and not quran_opening:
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
                # Eligible finals may open the same Fatiha-only check as partials.
                # Keep DUA active until fresh FastConformer evidence verifies recovery.
                self.runtime.offer_standing_probe(r.text,start,end,session=self.session)
                evidence=dict(cue='DUA_SEGMENT',spokenText=r.text,source='AZURE_CONTINUOUS_ASR',
                    sourceSampleStart=start,sourceSampleEnd=end,session_id=r.session_id,
                    broadcastSessionId=r.broadcast_id,audio_context_epoch=r.epoch,
                    resultId=r.result_id,callbackIndex=r.callback_index,
                    recognitionFinal=True,
                    azureRecognizerEpoch=r.epoch,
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
                if fingerprint[0] == basmala:
                    packet = p.azure_post_fatiha_basmala(self.session, start, end, r.result_id)
                    if packet is not None:
                        p.pending_events.append(packet)
                        notify = getattr(self, 'notify', None)
                        if notify is not None: notify()
                        return decision('POST_FATIHA_BASMALA_ADMITTED')
                    if p.retain_post_fatiha_basmala(self.session, start, end, r.result_id):
                        return decision('POST_FATIHA_BASMALA_PENDING')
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
                self.runtime.offer_standing_probe(r.text,start,end,session=self.session)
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
