"""FastConformer-only, source-scoped informational Ameen; never Quran authority."""
from prayer_runtime import normalize

SOURCE_SLOP = 4 * 16000  # bounded source-clock coordination, not word timestamps


def filter_quran_ameen(text, db, tracker, norm):
    """Inspect raw tokens; exclude only a supported non-Quran separator.

    No prolonged-letter fuzzy matching. Canonical Quran أمين is not stripped.
    """
    words=norm(text).split();flat=[]
    for a in range(2,8):flat+=db.get((1,a),([],[]))[0]
    ending=db.get((1,7),([],[]))[0]
    done=bool(ending and tracker.surah==1 and tracker.ayah==7 and
        tracker.last_emitted_offset.get((1,7),-1)==len(ending)-1)
    near=tracker.surah==1 and tracker.ayah>=5 and bool(tracker.confirmed.get((1,tracker.ayah)))
    excluded=[]
    for i,w in enumerate(words):
        if normalize(w)!='امين':continue
        prefix=words[:i];tail=words[i+1:]
        full_suffix=len(prefix)>=2 and len(prefix)<=len(flat) and prefix==flat[-len(prefix):]
        openings=[s for s in range(2,115) if (s,1) in db and len(db[s,1][0])>=4
            and tail[:len(db[s,1][0])]==db[s,1][0]] if tail else []
        valid_tail=not tail or len(openings)==1
        confirmed_tail=done and bool(prefix) and prefix==flat[-len(prefix):]
        # Saved FC evidence: a truncated last Quran token followed by an exact
        # Ameen (e.g. "الضال آمين"). Only in an already-complete ending; never
        # use this fragment to confirm Quran or renew the ending's time anchor.
        clipped_tail=(done and len(prefix)==1 and len(prefix[0])>=4 and
            len(prefix[0])<len(ending[-1]) and ending[-1].startswith(prefix[0]))
        supported_prefix=(full_suffix and tracker.surah in (None,1)) or confirmed_tail or clipped_tail or (i==0 and (done or (near and len(openings)==1)))
        if valid_tail and supported_prefix:excluded.append(i)
    return [w for i,w in enumerate(words) if i not in excluded],excluded


class AmeenCoordinator:
    def __init__(self, runtime):
        self.runtime=runtime;self.scope=None;self.context=None;self.emitted=False;self.closed=False;self.log=[]
        self.emitted_occurrences=[]

    def record(self, reason):
        self.log.append(dict(reason=reason,scope=self.scope));self.log=self.log[-128:]

    def current_scope(self, session):
        p=self.runtime;sid=getattr(session,'session_id',None)
        if not sid or getattr(session,'closed',False) or getattr(session,'prayer',None) is not p:return None
        return (sid,session.continuous_audio_context.context_epoch,p.recitation_generation,p.machine.group_index,p.machine.rakah)

    def align(self, session):
        scope=self.current_scope(session)
        if scope!=self.scope:
            occurrence=(scope[0],*scope[2:]) if scope is not None else None
            self.context=None;self.emitted=occurrence in self.emitted_occurrences;self.closed=False;self.scope=scope
        return scope is not None and self.runtime.machine.quran_allowed()

    def ending_supported(self, session):
        t=session.word_progress;last=len(session.environment['AYAH_WORDS'][1,7][0])-1;key=(1,7)
        return (t.last_emitted_offset.get(key,-1)==last and last in t.confirmed.get(key,set()) and
            last not in t.contextual_gap_recovered.get(key,set()) and last not in t.contextual_waw_recovered.get(key,set()))

    def on_quran(self, session, messages):
        if not self.align(session):return []
        p=self.runtime;t=session.word_progress;source=getattr(t,'_source',None);state=session.continuous_audio_context
        if (not source or source['session_id']!=session.session_id or source['audio_context_epoch']!=state.context_epoch
                or source['sequence_number']!=state.next_sequence-1):return []
        # Recognition accounting is preserved before publication dedup. A
        # suppressed display fragment must not erase a fresh ending proof.
        recognition=t.recognition_progress_messages(messages)
        observed=[m for m in list(messages)+list(recognition) if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
        ending=any((m['surah'],m['ayah'])==(1,7) for m in observed)
        later=any(m['surah']!=1 for m in observed)
        last=len(session.environment['AYAH_WORDS'][1,7][0])-1
        ledger=getattr(t,'ledger',None)
        proof=ledger.positions.get((1,7,last),{}).get('latest') if ledger is not None else None
        fresh=bool(proof and proof['sequence_number']==source['sequence_number'] and proof['audio_context_epoch']==source['audio_context_epoch'])
        origin=p.quran_origin
        if origin is None:return []
        base=max(0,p.evidence.total-source['retained_source_length_samples'])
        start=origin+base+source['inference_window_start_sample'];end=origin+base+source['inference_window_end_sample']
        indices=source.get('excluded_non_quran_token_indices',())
        # A current exact ending-word + Ameen query can corroborate an already
        # complete ending even when dedup emits no new Quran words. Ameen alone
        # never renews context or proves the ending.
        ending_anchor=bool(indices and min(indices)>0 and source['original_normalized_tokens'][min(indices)-1]==session.environment['AYAH_WORDS'][1,7][0][-1])
        if ((ending and fresh) or (ending_anchor and self.context is not None)) and self.ending_supported(session):
            self.context=dict(start=start,end=end,sequence=source['sequence_number'])
        events=[]
        # Exclusion can permit following Quran without certifying missing Fatiha.
        if (indices and source.get('source_kind')=='PRIMARY_ASR' and not self.closed and not self.emitted
                and self.context and self.ending_supported(session) and not p.next_occurrence_pending):
            c=self.context
            if (end>=c['end'] and end<=c['end']+SOURCE_SLOP and end>p.evidence.last_cue_end
                    and source['sequence_number']>=c['sequence']):
                e=dict(cue='AMEEN',spokenText='آمين',recognizedText=source['hypothesis'],
                    displayNormalization='CANONICAL_AMEEN',source='PRIMARY_ASR',recognizer='FASTCONFORMER',
                    session_id=session.session_id,sequence_number=source['sequence_number'],
                    audio_context_epoch=source['audio_context_epoch'],sourceSampleStart=start,sourceSampleEnd=end,
                    sourceBoundaryKind='ASR_WINDOW_NOT_WORD_ALIGNMENT',
                    utteranceId='fc:'+source['hypothesis_sha256']+':'+str(source['sequence_number']),
                    hypothesisSHA256=source['hypothesis_sha256'],originalNormalizedTokens=list(source['original_normalized_tokens']),
                    originalNormalizedTokenIndices=list(indices),tokenCoordinates=source['token_coordinates'],
                    fatihaContextGeneration=p.recitation_generation,fatihaConfirmationSequence=c['sequence'])
                event=p.event(session,p.machine.state,e);event.update(text='آمين',eventType='SPOKEN_PHRASE')
                event['_ameen_scope']=self.scope;event['_ameen_batch']=source['sequence_number']
                events=[event];self.emitted=True
                self.emitted_occurrences.append((self.scope[0],*self.scope[2:]));self.emitted_occurrences=self.emitted_occurrences[-128:]
                self.record('AMEEN_PRIMARY_ASR_CONFIRMED')
            else:self.record('AMEEN_SOURCE_WINDOW_EXPIRED')
        if later:self.closed=True;self.record('SUBSEQUENT_QURAN_RETIRES_AMEEN')
        return events

    def can_publish(self, session, event, batch_sequence=None):
        if tuple(event.get('_ameen_scope',()))!=self.current_scope(session):return False
        if not self.runtime.machine.quran_allowed() or not self.ending_supported(session):return False
        if batch_sequence is not None and event.get('_ameen_batch')==batch_sequence:return True
        return not self.closed and session.word_progress.surah==1
