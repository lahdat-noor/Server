"""Pre-lock evidence recovery installed in each recognition session's tracker.

Location hints are not word confirmation. The baseline still makes every lock
and progression decision. Earlier exact observations are emitted only when a
later baseline lock confirms the hinted surah. Missing positions are not filled.
"""
from difflib import SequenceMatcher
from copy import deepcopy
from hashlib import sha256

def install(env):
    """Return a tracker extension bound to this session's canonical environment.

    Historical exact observations can support a prefix only after the underlying
    tracker confirms location. A provisional hint cannot fill absent positions.
    """
    Base=env['QuranWordProgress']
    words_by_verse=env['AYAH_WORDS']
    token_index=env['QURAN_TOKEN_POSITION_INDEX']
    pairs=[(key,(key[0],key[1]+1)) for key in words_by_verse
           if 3<=len(words_by_verse[key][0])<=6 and (key[0],key[1]+1) in words_by_verse]
    pairs_by_second={second:(first,second) for first,second in pairs}

    def clean(text):
        tokens=env['normalize_arabic'](text).split()
        for phrase in ('بسم الله الرحمن الرحيم','بسم الله الرحمان الرحيم'):
            prefix=env['normalize_arabic'](phrase).split()
            if tokens[:4]==prefix:tokens=tokens[4:]
        remainder,tail,_=env['strip_post_basmala_overlap'](' '.join(tokens))
        return env['normalize_arabic'](remainder).split() if tail else tokens

    def evidence(tokens,first,second):
        left=words_by_verse[first][0];right=words_by_verse[second][0]
        flat=left+right
        blocks=[b for b in SequenceMatcher(None,tokens,flat,autojunk=False).get_matching_blocks() if b.size]
        hits={j for b in blocks for j in range(b.b,b.b+b.size)}
        return flat,blocks,hits,len(left)

    def hint(tokens):
        options=[]
        candidates=set()
        for token in set(tokens):
            positions=token_index.get(token,set())
            if len(positions)==1:
                pair=pairs_by_second.get(next(iter(positions)))
                if pair:candidates.add(pair)
        for first,second in candidates:
            flat,blocks,hits,split=evidence(tokens,first,second)
            left={i for i in hits if i<split};right={i-split for i in hits if i>=split}
            # Near-complete, ordered first verse plus a distinct adjacent anchor.
            # Four different observed positions minimum; no repeated-hit credit.
            if not ({0,1,split-1}<=left and len(left)>=split-1 and len(hits)>=4):continue
            if not any(token_index.get(words_by_verse[second][0][i],set())=={second} for i in right):continue
            # Do not choose by score/database order when multiple pairs qualify.
            options.append((first,second))
        return options[0] if len(options)==1 else None

    class InitialLockEvidenceRecovery(Base):
        def reset(self):
            super().reset()
            self._initial_records={}
            self._location_hint=None
            self._overlay_issued=set()
            self._inside_baseline=False
            self.experiment_diagnostics=[]
            self._current_display_messages=None
            self._current_progress_messages=[]
            self._request_recognition_source=None

        def set_recognition_source(self,source_kind,start_sample,length_samples):
            self._request_recognition_source=dict(source_kind=source_kind,
                inference_window_start_sample=start_sample,
                inference_window_length_samples=length_samples)

        def recognition_progress_messages(self,messages):
            # Preserve baseline accounting even if display deduplication removes
            # a current observation of a previously recovered historical word.
            if (messages is self._current_display_messages or
                    (self._current_display_messages==[] and len(messages)==1 and
                     messages[0].get('decision')=='AUDIO_CONTEXT_NO_CONFIRMED_WORDS')):
                return self._current_progress_messages
            return [m for m in messages if m.get('decision')!='INITIAL_RECORDED_EVIDENCE_RECOVERY']

        def _source_record(self,hypothesis,tokens,fingerprint):
            state=env['continuous_audio_context']
            original=env['normalize_arabic'](str(hypothesis)).split()
            offset=len(original)-len(tokens)
            indices=list(range(offset,len(original))) if original[offset:]==tokens else [None]*len(tokens)
            sequence=getattr(state,'next_sequence',None)
            source=self._request_recognition_source or dict(source_kind='STATE_WINDOW_METADATA',
                inference_window_start_sample=state.inference_window_start_sample,
                inference_window_length_samples=state.inference_window_length_samples)
            return dict(hypothesis=str(hypothesis),matching_tokens=list(tokens),
                original_normalized_tokens=original,original_normalized_token_indices=indices,
                session_id=getattr(state,'session_id',None),
                sequence_number=sequence-1 if sequence is not None else None,
                audio_context_epoch=state.context_epoch,
                source_kind=source['source_kind'],
                inference_window_start_sample=source['inference_window_start_sample'],
                inference_window_length_samples=source['inference_window_length_samples'],
                inference_window_end_sample=source['inference_window_start_sample']+source['inference_window_length_samples'],
                retained_source_length_samples=len(state.samples),
                hypothesis_sha256=sha256(str(hypothesis).encode('utf-8')).hexdigest(),
                evidence_fingerprint=list(fingerprint[:3])+[list(fingerprint[3])],
                available_source_fingerprint=deepcopy(getattr(state,'diagnostic_source_fingerprint',None)),
                token_coordinates='NORMALIZED_TEXT_TOKENS_NOT_AUDIO_TIMESTAMPS',
                acoustic_word_timestamps=None,independent_acoustic_verification=False)

        def _saved_positions(self,pair):
            observed={pair[0]:set(),pair[1]:set()}
            for record in self._initial_records.values():
                tokens=record['matching_tokens']
                flat,blocks,hits,split=evidence(tokens,*pair)
                accepted=hint(tokens)==pair
                for block in blocks:
                    for i in range(block.b,block.b+block.size):
                        key=pair[0] if i<split else pair[1]
                        offset=i if i<split else i-split
                        # A lone common token cannot be reassigned from noise.
                        if accepted or block.size>=2 or token_index.get(flat[i],set())=={key}:
                            observed[key].add(offset)
            return observed

        def _span_evidence(self,pair,key,start,end):
            sources=[]
            for record in self._initial_records.values():
                tokens=record['matching_tokens']
                flat,blocks,hits,split=evidence(tokens,*pair)
                accepted=hint(tokens)==pair
                matches=[]
                for block in blocks:
                    for delta in range(block.size):
                        index=block.b+delta
                        verse=pair[0] if index<split else pair[1]
                        position=index if index<split else index-split
                        if verse!=key or not start<=position<end:continue
                        if not (accepted or block.size>=2 or token_index.get(flat[index],set())=={verse}):continue
                        token_index_in_source=block.a+delta
                        matches.append(dict(matching_token_index=token_index_in_source,
                            original_normalized_token_index=record['original_normalized_token_indices'][token_index_in_source],
                            transcript_token=tokens[token_index_in_source],canonical_token=flat[index],
                            surah=verse[0],ayah=verse[1],canonical_word_index=position))
                if matches:
                    source=deepcopy(record);source['matched_canonical_positions']=matches;sources.append(source)
            return sources

        def _recover_messages(self,pair,before_ayah,transcription):
            output=[]
            for key,positions in self._saved_positions(pair).items():
                if key[1]>=before_ayah:continue
                pending=sorted(i for i in positions if (key[0],key[1],i) not in self._overlay_issued)
                while pending:
                    start=pending.pop(0);end=start+1
                    while pending and pending[0]==end:pending.pop(0);end+=1
                    display=words_by_verse[key][1]
                    text=' '.join(display[start:end])
                    sources=self._span_evidence(pair,key,start,end)
                    confirmation=self._source_record(transcription,clean(transcription),
                        (env['continuous_audio_context'].context_epoch,
                         env['continuous_audio_context'].inference_window_start_sample,
                         len(env['continuous_audio_context'].samples),tuple(clean(transcription))))
                    output.append(dict(mode='QURAN',surah=key[0],ayah=key[1],surah_name=env['AYAH_LOOKUP'][key],
                        text=text,display_text=text,canonical_text=' '.join(display),
                        matched_start_word=start,matched_end_word=end,display_mode='INCREMENTAL_WORDS',
                        decision='INITIAL_RECORDED_EVIDENCE_RECOVERY',safety='SAFE_TO_DISPLAY',
                        score=100.0,overlap_count=end-start,transcription=sources[0]['hypothesis'],
                        evidence_records=sources,location_confirmation=confirmation,
                        recognition_origin='PRELOCK_JOURNAL_ASR',counts_as_current_update_progress=False,
                        context_inferred_word_indices=[],has_unverified_context_words=False,
                        caption_basis='EXACT_ASR_POSITIONS_FROM_PRELOCK_HISTORY',
                        observed_in_asr=True,can_prove_spoken=False,
                        safety_reason='Ordered recorded exact tokens; missing canonical positions remain unshown',
                        tracker_reason='Location corroborated by baseline surah lock; baseline cursor unchanged'))
                    self._overlay_issued.update((key[0],key[1],i) for i in range(start,end))
            return output

        def _dedupe_baseline(self,messages):
            output=[]
            for m in messages:
                key=(m.get('surah'),m.get('ayah'))
                if key not in words_by_verse or m.get('safety')!='SAFE_TO_DISPLAY':output.append(m);continue
                indices=list(range(m.get('matched_start_word') or 0,m.get('matched_end_word') or 0))
                if not any((key[0],key[1],i) in self._overlay_issued for i in indices):output.append(m);continue
                remaining=[i for i in indices if (key[0],key[1],i) not in self._overlay_issued]
                while remaining:
                    start=remaining.pop(0);end=start+1
                    while remaining and remaining[0]==end:remaining.pop(0);end+=1
                    part=dict(m);text=' '.join(words_by_verse[key][1][start:end])
                    inferred=[i for i in m.get('context_inferred_word_indices',[]) if start<=i<end]
                    part.update(text=text,display_text=text,matched_start_word=start,matched_end_word=end,
                        overlap_count=end-start,context_inferred_word_indices=inferred,
                        has_unverified_context_words=bool(inferred))
                    output.append(part)
            return output

        def process(self,hypothesis):
            if self._inside_baseline:return super().process(hypothesis)
            before=self.surah
            tokens=clean(hypothesis)
            if before is None and tokens:
                state=env['continuous_audio_context']
                fingerprint=(state.context_epoch,state.inference_window_start_sample,len(state.samples),tuple(tokens))
                self._initial_records[fingerprint]=self._source_record(hypothesis,tokens,fingerprint)
                location=hint(tokens)
                if self._location_hint is None and location:self._location_hint=location
                self.experiment_diagnostics.append(dict(hint=self._location_hint,record_count=len(self._initial_records),
                    independent_acoustic_votes=0,unique_evidence_positions=sorted(
                        (k[0],k[1],i) for k,v in self._saved_positions(self._location_hint).items() for i in v)
                        if self._location_hint else []))
            self._inside_baseline=True
            try:messages=super().process(hypothesis)
            finally:self._inside_baseline=False
            self._current_progress_messages=messages
            extra=[]
            if before is None and self.surah is not None and self._location_hint:
                if self.surah==self._location_hint[0][0]:
                    safe=[m['ayah'] for m in messages if m.get('surah')==self.surah and m.get('safety')=='SAFE_TO_DISPLAY']
                    if safe:extra=self._recover_messages(self._location_hint,min(safe),str(hypothesis))
            if before is None and self.surah is not None:self._initial_records.clear()
            self._current_display_messages=extra+self._dedupe_baseline(messages)
            self._request_recognition_source=None
            return self._current_display_messages

    return InitialLockEvidenceRecovery
