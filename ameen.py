"""FastConformer-only, source-scoped informational Ameen; never Quran authority."""
from prayer_runtime import normalize
import re
import unicodedata

SOURCE_SLOP = 4 * 16000  # bounded source-clock coordination, not word timestamps


def filter_quran_ameen(text, db, tracker, norm):
    """Inspect raw tokens; exclude only a supported non-Quran separator.

    No prolonged-letter fuzzy matching. Canonical Quran أمين is not stripped.
    """
    words=norm(text).split();flat=[]
    # Keep original alif-madda distinction: generic Arabic normalization also
    # maps canonical Quran "أم" to "ام", which is NOT the approved partial.
    raw=''.join(c for c in unicodedata.normalize('NFC',text) if unicodedata.category(c)!='Mn').replace('ـ','')
    raw_words=re.sub(r'[^\w\s]',' ',raw).split()
    for a in range(2,8):flat+=db.get((1,a),([],[]))[0]
    ending=db.get((1,7),([],[]))[0]
    done=bool(ending and tracker.surah==1 and tracker.ayah==7 and
        tracker.last_emitted_offset.get((1,7),-1)==len(ending)-1)
    near=tracker.surah==1 and tracker.ayah>=5 and bool(tracker.confirmed.get((1,tracker.ayah)))
    excluded=[]
    for i,w in enumerate(words):
        partial=normalize(w)=='ام'
        if normalize(w)!='امين' and not partial:continue
        if partial and (len(raw_words)!=len(words) or raw_words[i]!='آم'):continue
        # Partial evidence cannot establish the ending or an opening context.
        if partial and not done:continue
        prefix=words[:i];tail=words[i+1:]
        full_suffix=len(prefix)>=2 and len(prefix)<=len(flat) and prefix==flat[-len(prefix):]
        openings=[s for s in range(2,115) if (s,1) in db and len(db[s,1][0])>=4
            and tail[:len(db[s,1][0])]==db[s,1][0]] if tail else []
        valid_tail=not tail or len(openings)==1
        confirmed_tail=done and bool(prefix) and prefix==flat[-len(prefix):]
        # No partial cue embedded in other recitation, clipped Quran, or a
        # mixed following-surah window. Full-Ameen handling is unchanged.
        if partial and (tail or (prefix and not confirmed_tail)):continue
        # Saved FC evidence: a truncated last Quran token followed by an exact
        # Ameen (e.g. "الضال آمين"). Only in an already-complete ending; never
        # use this fragment to confirm Quran or renew the ending's time anchor.
        clipped_tail=(done and len(prefix)==1 and len(prefix[0])>=4 and
            len(prefix[0])<len(ending[-1]) and ending[-1].startswith(prefix[0]))
        supported_prefix=(full_suffix and tracker.surah in (None,1)) or confirmed_tail or clipped_tail or (i==0 and (done or (near and len(openings)==1)))
        if valid_tail and supported_prefix:excluded.append(i)
    return [w for i,w in enumerate(words) if i not in excluded],excluded


class AmeenCoordinator:
    """Track source-scoped informational Ameen without granting Quran authority.
    
    Publication depends on the supported recitation ending and fresh scope. An
    Ameen observation must not manufacture Quran words or certify a movement."""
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

    def localized_standalone(self, source, start, end):
        # A late rolling-window END is not a word timestamp. Only associate an
        # exact standalone hypothesis with one complete, unambiguous speech
        # island still contained in that same original ASR window. Never move
        # the words to a newer island or resurrect sound outside the window.
        tokens=source.get('original_normalized_tokens',[])
        partial=bool(tokens and tokens[-1]=='ام')
        if (tokens!=['امين'] and not partial) or not self.context:
            return None
        evidence=self.runtime.evidence;floor=self.context['end']
        origin=self.runtime.quran_origin
        if origin is None:return None
        # Evidence islands count admitted Quran samples from zero; the ASR
        # window/context and Azure movement floor use microphone capture time.
        # Translate the SAME islands once, without enlarging their source.
        capture_islands=[dict(r,acousticIslandStart=origin+r['acousticIslandStart'],
            acousticIslandEnd=origin+r['acousticIslandEnd']) for r in evidence.closed_islands]
        islands=[r for r in capture_islands
                 if r['acousticIslandStart']>=floor and r['acousticIslandEnd']-r['acousticIslandStart']>=2880
                 and r['acousticIslandEnd']>start and r['acousticIslandStart']<end]
        if evidence.in_speech and origin+evidence.island_start>=floor and evidence.island_end-evidence.island_start>=2880:
            islands.append(dict(acousticIslandStart=origin+evidence.island_start,acousticIslandEnd=origin+evidence.island_end,open=True))
        if len(islands)!=1:return None
        row=islands[0];left=row['acousticIslandStart'];right=row['acousticIslandEnd']
        if (row.get('open') or not start<=left<right<=end or left>floor+SOURCE_SLOP
                or right-left>72000 or right<=evidence.last_cue_end):return None
        return dict(row)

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
        later=any(m['surah']!=1 for m in observed) or any(m.get('decision')=='BASMALA_DISPLAY' for m in messages)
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
        partial=bool(indices and source['original_normalized_tokens'][min(indices)]=='ام')
        ending_anchor=bool(not partial and indices and min(indices)>0 and source['original_normalized_tokens'][min(indices)-1]==session.environment['AYAH_WORDS'][1,7][0][-1])
        if ((ending and fresh) or (ending_anchor and self.context is not None)) and self.ending_supported(session):
            self.context=dict(start=start,end=end,sequence=source['sequence_number'])
        events=[]
        # Exclusion can permit following Quran without certifying missing Fatiha.
        if (indices and source.get('source_kind')=='PRIMARY_ASR' and not self.closed
                and self.context and self.ending_supported(session) and not p.next_occurrence_pending):
            c=self.context
            localized=self.localized_standalone(source,start,end) if partial or end>c['end']+SOURCE_SLOP else None
            if ((not partial or localized) and end>=c['end'] and (end<=c['end']+SOURCE_SLOP or localized) and end>p.evidence.last_cue_end
                    and source['sequence_number']>=c['sequence']):
                # This accepted non-Quran phrase is not failed Quran progress.
                # Keep the independently confirmed ending; do not certify new
                # Quran words, posture or count. Duplicates still emit nothing.
                p.weak_quran_updates=0
                p.sync.set_sync_status('quran','SUPPORTED','AMEEN_SOURCE_CONFIRMED','FASTCONFORMER')
                if self.emitted:
                    if later:self.closed=True;self.record('SUBSEQUENT_QURAN_RETIRES_AMEEN')
                    return []
                e=dict(cue='AMEEN',spokenText='آمين',recognizedText=source['hypothesis'],
                    displayNormalization='CANONICAL_AMEEN',source='PRIMARY_ASR',recognizer='FASTCONFORMER',
                    session_id=session.session_id,sequence_number=source['sequence_number'],
                    audio_context_epoch=source['audio_context_epoch'],sourceSampleStart=start,sourceSampleEnd=end,
                    sourceBoundaryKind='ASR_WINDOW_NOT_WORD_ALIGNMENT',
                    utteranceId='fc:'+source['hypothesis_sha256']+':'+str(source['sequence_number']),
                    hypothesisSHA256=source['hypothesis_sha256'],originalNormalizedTokens=list(source['original_normalized_tokens']),
                    originalNormalizedTokenIndices=list(indices),tokenCoordinates=source['token_coordinates'],
                    fatihaContextGeneration=p.recitation_generation,fatihaConfirmationSequence=c['sequence'])
                if localized:
                    e.update(sourceSampleStart=localized['acousticIslandStart'],sourceSampleEnd=localized['acousticIslandEnd'],
                        sourceBoundaryKind='CLOSED_SPEECH_ISLAND_WITHIN_PRIMARY_ASR_WINDOW',
                        primaryWindowStart=start,primaryWindowEnd=end,acousticWordTimestamps=None)
                if partial:e['recognitionPolicy']='EXACT_PARTIAL_AM_POST_CONFIRMED_FATIHA_CLOSED_SOURCE'
                event=p.event(session,p.machine.state,e);event.update(text='آمين',eventType='SPOKEN_PHRASE')
                event['_ameen_scope']=self.scope;event['_ameen_batch']=source['sequence_number']
                events=[event];self.emitted=True
                self.emitted_occurrences.append((self.scope[0],*self.scope[2:]));self.emitted_occurrences=self.emitted_occurrences[-128:]
                self.record('AMEEN_PRIMARY_ASR_CONFIRMED')
                if localized:self.record('AMEEN_SOURCE_LOCALIZED_WITHIN_ORIGINAL_WINDOW')
            else:self.record('AMEEN_SOURCE_WINDOW_EXPIRED')
        if later:self.closed=True;self.record('SUBSEQUENT_QURAN_RETIRES_AMEEN')
        return events

    def can_publish(self, session, event, batch_sequence=None):
        # Product policy: retain validated internal evidence and SyncStatus,
        # but never publish an Ameen caption through either existing sender.
        return False
