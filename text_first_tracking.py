"""Isolated publication wrapper. E owns location, cursor and ASR accounting.

No model/audio changes. Early text has no invented verse coordinates. Recovery and
contiguous advancement remain exclusively authorized by working E.
"""
from collections import defaultdict
from copy import deepcopy
import unicodedata


def install(env, WorkingE):
    """Wrap verified tracker emissions without becoming a second location engine.

    The accepted tracker owns evidence, cursor continuity and ASR accounting.
    This layer selects presentation output; early text must not acquire invented
    canonical coordinates or bypass the underlying recovery decision.
    """
    db=env['AYAH_WORDS'];norm=env['normalize_arabic']
    positions=defaultdict(list)
    for key,(tokens,_) in db.items():
        for j,token in enumerate(tokens):positions[token].append((*key,j))

    def occurrences(words):
        return [(s,a,j) for s,a,j in positions.get(words[0],[]) if
                db[(s,a)][0][j:j+len(words)]==words] if words else []

    def lexical(token,attach_pause=False):
        # Preserve canonical letters/diacritics. Located slots also retain
        # their pause marks without treating them as additional word positions.
        parts=token.split()
        words=[p for p in parts if any(unicodedata.category(c).startswith('L') for c in p)]
        if attach_pause and len(words)==1:
            return ''.join(parts) # Retain the pause mark in its ONE canonical slot.
        return ' '.join(words)

    class TextFirstQuranTracker(WorkingE):
        def reset(self):
            super().reset()
            self._publication_active=False
            self._publication_session=None
            self._publication_progress=[]
            self._publication_sequence=None
            self._pre_paths={}
            self._pre_records=[]
            self._pre_resolved=False
            self._publication_counter=0
            self._published=set()
            self._frontiers={}
            self._audio_anchors={}
            self._open_publication_gaps=defaultdict(set)
            self._last_publication_order={}
            self._conflict_until=None
            self._publication_scope_hold=False
            self.publication_events=[]
            self._historical_pending={}
            self._history_waiting_messages=[]
            self._historical_context_gaps={}
            self._pending_opening_basmala=None
            # Publication record of an opening accepted by the EXISTING
            # locator/rakah authority. Never advanced by epochs or repetitions.
            self._accepted_basmala_opening=None
            self._caption_preview=None
            self._caption_probe=None
            self._caption_counter=0

        def _caption_control(self, preview, phase):
            return dict(mode='QURAN',surah=None,ayah=None,text='',
                safety='SAFE_TO_DISPLAY',decision='QURAN_PREVIEW_'+phase,
                quranPreviewVersion=1,quranPreviewId=preview['id'],
                quranPreviewRevision=preview['revision']+1,quranPreviewPhase=phase,
                quranLocationStatus='PENDING',captionEvidence='PRIMARY_ASR_CANONICAL_CONSENSUS',
                recitation_occurrence_id=preview['scope'][2],
                counts_as_current_update_progress=False,current_recognized_word_count=0)


        def _prayer_caption(self, hypothesis, messages):
            """Presentation evidence only; never seeds the locator, ledger or cursor.

            Reuse the historical whole-query occurrence/lexical-consensus rule.
            A corrupt tail can only expose a prefix repeated in a newer primary
            decode, not an invented completion or an independent acoustic vote.
            """
            p=getattr(env.get('recognition_session'),'prayer',None)
            if p is None:return messages
            src=self._source;state=env['continuous_audio_context']
            bridge=getattr(p,'bridge',None)
            identity=getattr(bridge,'identity',None)
            scope=(state.session_id,identity[1] if identity else None,self.occurrence_id,
                p.recitation_generation,p.machine.group_index,p.machine.rakah,
                state.context_epoch,p.evidence.last_cue_end,identity)
            preview=self._caption_preview;control=[]
            located=[m for m in messages if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
            # Existing cross-surah recovery may allocate the next cursor
            # occurrence while confirming this very caption. All OTHER source
            # and prayer scope dimensions must remain identical.
            located_occurrence=bool(preview and located and scope[2]==preview['scope'][2]+1
                and all(a==b for i,(a,b) in enumerate(zip(scope,preview['scope'])) if i!=2))
            if preview and preview['scope']!=scope and not located_occurrence:
                control.append(self._caption_control(preview,'CANCEL'))
                self._caption_preview=None;preview=None;self._caption_probe=None
            if located:
                if preview:
                    winners=[root for root in preview['paths'] if
                        set(range(root[2],root[2]+len(preview['words'])))<=self.confirmed.get(root[:2],set())
                        and not set(range(root[2],root[2]+len(preview['words']))) & self.contextual_gap_recovered.get(root[:2],set())
                        and any((m.get('surah'),m.get('ayah'))==root[:2]
                            and m.get('matched_start_word',0)<root[2]+len(preview['words'])
                            and m.get('matched_end_word',0)>root[2] for m in located)]
                    if len(winners)==1:
                        root=winners[0]
                        for m in located:
                            if (m.get('surah'),m.get('ayah'))==root[:2]:
                                m.update(quranPreviewVersion=1,quranPreviewId=preview['id'],
                                    quranPreviewRevision=preview['revision']+1,quranPreviewPhase='RESOLVE',
                                    quranLocationStatus='CONFIRMED',quranPreviewStartWord=root[2],
                                    quranPreviewEndWord=root[2]+len(preview['words']),
                                    quranPreviewOccurrenceId=preview['scope'][2])
                        self._caption_preview=None
                    else:
                        control.append(self._caption_control(preview,'CANCEL'));self._caption_preview=None
                self._caption_probe=None
                return control+messages
            # Gated/silent packets never reach here with a primary hypothesis.
            from adaptive_recovery import AdaptiveSingleWordRecovery
            healthy=not getattr(p,'external_azure',False) or p.quran_healthy()
            eligible=(p.machine.quran_allowed() and healthy and not p.next_occurrence_pending
                and (self.surah is None or self._completed_fatiha_cursor())
                and not getattr(p,'transport_gap_pending',False)
                and src.get('source_kind')=='PRIMARY_ASR'
                and src.get('session_id')==state.session_id
                and src.get('audio_context_epoch')==state.context_epoch
                and src.get('sequence_number')==state.next_sequence-1
                and AdaptiveSingleWordRecovery.fresh_update(self))
            # Use the already admitted voiced islands and existing 180ms guard.
            shift=p.evidence.total-len(state.samples)
            islands=list(p.evidence.closed_islands)
            if p.evidence.in_speech:
                islands.append(dict(acousticIslandStart=p.evidence.island_start,acousticIslandEnd=p.evidence.island_end))
            floor=src['inference_window_start_sample']
            if self._completed_fatiha_cursor() and self._final_anchor:
                anchor=self._final_anchor
                if anchor.get('audio_context_epoch')==src['audio_context_epoch']:
                    floor=max(floor,anchor['inference_window_end_sample'])
            eligible=eligible and any(
                i['acousticIslandStart']-shift>=floor
                and i['acousticIslandEnd']-shift<=src['inference_window_end_sample']
                and i['acousticIslandEnd']-i['acousticIslandStart']>=2880 for i in islands)
            words=norm(hypothesis).split()
            if not eligible:return control+messages
            if env['contains_basmala'](hypothesis) or not 4<=len(words)<=64:
                self._caption_probe=None
                return control+messages
            options=occurrences(words)
            if not options:
                # No arbitrary substring rescue: only an ordered leading prefix
                # that remains identical in two fresh decodes of this scope.
                prefix=[];hits=[]
                for count in range(len(words)-1,3,-1):
                    hits=occurrences(words[:count])
                    if hits:prefix=words[:count];break
                prior=self._caption_probe
                self._caption_probe=dict(scope=scope,words=prefix,source=deepcopy(src)) if prefix else None
                if not prefix and preview:
                    control.append(self._caption_control(preview,'CANCEL'));self._caption_preview=None
                if (not prefix or not prior or prior['scope']!=scope
                        or prior['source']['sequence_number']>=src['sequence_number']
                        or prior['source']['inference_window_end_sample']>=src['inference_window_end_sample']):
                    return control+messages
                count=0
                for a,b in zip(prior['words'],prefix):
                    if a!=b:break
                    count+=1
                if count<4:return control+messages
                words=prefix[:count];options=occurrences(words)
            else:self._caption_probe=None
            if not options or len(options)>8:return control+messages
            paths={root for root in options}
            if preview:
                # Same adjacency rule as the historical _early frontier: new
                # windows may start at a different word, but cannot skip a gap
                # or reinterpret the previously supported canonical suffix.
                extensions={}
                for root in preview['paths']:
                    frontier=root[2]+len(preview['words'])
                    compatible=[q for q in options if q[:2]==root[:2]
                        and q[2]<frontier and q[2]+len(words)>=frontier]
                    if len(compatible)==1:
                        end=compatible[0][2]+len(words)
                        extensions[root]=db[root[:2]][0][root[2]:end]
                paths=set(extensions)
                if not paths:
                    # A shorter overlapping revision supplies no new suffix,
                    # but is not contradictory evidence against the retained
                    # caption. Never cancel merely because a window shortened.
                    if any(q[:2]==root[:2] and q[2]<root[2]+len(preview['words'])
                            and q[2]+len(words)>root[2] for root in preview['paths'] for q in options):
                        return control+messages
                    control.append(self._caption_control(preview,'CANCEL'))
                    self._caption_preview=None;self._caption_probe=None
                    return control+messages
                values=list(extensions.values())
                if any(v!=values[0] for v in values[1:]):return control+messages
                words=values[0]
                if words==preview['words']:return control+messages
            if len(words)>64:return control+messages
            displays=[[lexical(w) for w in db[root[:2]][1][root[2]:root[2]+len(words)]] for root in paths]
            if any(d!=displays[0] for d in displays[1:]):return control+messages
            if preview is None:
                self._caption_counter+=1
                preview=dict(id=f'{state.session_id}:caption:{self.occurrence_id}:{self._caption_counter}',
                    revision=0,scope=scope)
            preview.update(paths=paths,words=words,revision=preview['revision']+1,source=deepcopy(src))
            self._caption_preview=preview
            text=' '.join(displays[0])
            return control+messages+[dict(mode='QURAN',surah=None,ayah=None,text=text,display_text=text,
                safety='SAFE_TO_DISPLAY',decision='E_TEXT_CONFIRMED_LOCATION_PENDING',
                quranPreviewVersion=1,quranPreviewId=preview['id'],quranPreviewRevision=preview['revision'],
                quranPreviewPhase='UPDATE',quranLocationStatus='PENDING',
                captionEvidence='PRIMARY_ASR_CANONICAL_CONSENSUS',
                recitation_occurrence_id=self.occurrence_id,
                caption_basis='ORDERED_ASR_CANONICAL_TEXT_CONSENSUS',
                original_recognition_source=deepcopy(src),independent_acoustic_verification=False,
                context_inferred_word_indices=[],has_unverified_context_words=False,
                counts_as_current_update_progress=False,current_recognized_word_count=0)]


        def _pub_log(self,event,**data):
            self.publication_events.append(dict(event=event,**deepcopy(data)))

        def recognition_progress_messages(self,messages):
            # Return E's ORIGINAL accounting view even after display dedup or
            # extra publication. Preview/forward display never changes windows.
            state=env['continuous_audio_context']
            return self._publication_progress if self._publication_sequence==(state.session_id,state.next_sequence-1) else []

        def _identity(self,key):return (self.occurrence_id,*key)

        def _commit(self,key,start,stop,source=None):
            identity=self._identity(key)
            self._published.update((*identity,j) for j in range(start,stop))
            self._frontiers[identity]=max(stop-1,self._frontiers.get(identity,-1))
            self._last_publication_order[self.occurrence_id]=(*key,stop-1)
            if source:
                self._audio_anchors[identity]=(source['sequence_number'],source['audio_context_epoch'],source['inference_window_end_sample'])

        def _early(self,hypothesis):
            if getattr(self,'_require_located_publication',False):
                self._pub_log('EARLY_HOLD',reason='ADMITTED_PRAYER_REQUIRES_VERSE_CONTEXT')
                return []
            words=norm(hypothesis).split()
            if self._pre_resolved:
                self._pub_log('EARLY_HOLD',reason='OLD_PREVIEW_SCOPE_ENDED');return []
            if self._pre_records:
                last=self._pre_records[-1]['source']
                if (last['audio_context_epoch']!=self._source['audio_context_epoch'] or
                        last['sequence_number']>=self._source['sequence_number'] or
                        last['inference_window_end_sample']>=self._source['inference_window_end_sample']):
                    self._pub_log('EARLY_HOLD',reason='NO_FRESH_SAME_EPOCH_SOURCE');return []
            if env['contains_basmala'](hypothesis):
                self._pub_log('EARLY_HOLD',reason='BASMALA_REMAINS_E_OWNED');return []
            options=occurrences(words)
            if not options:
                self._pub_log('EARLY_HOLD',reason='NO_WHOLE_QUERY_ORDERED_QURAN_SPAN');return []
            if not self._pre_paths:
                if len(words)<4 or len(options)>8:
                    self._pub_log('EARLY_HOLD',reason='INITIAL_TEXT_GATE',words=len(words),candidates=len(options));return []
                paths={p:dict(frontier=p[2],published=[]) for p in options}
            else:
                paths={};repeats=False
                for root,path in self._pre_paths.items():
                    compatible=[p for p in options if p[:2]==root[:2] and p[2]<=path['frontier'] and
                                p[2]+len(words)>=path['frontier']]
                    if len(compatible)!=1:continue
                    match=compatible[0];end=match[2]+len(words)
                    if end<=path['frontier']:repeats=True;continue
                    paths[root]=deepcopy(path)
                    paths[root]['query_start']=match[2]
                if repeats or not paths:
                    self._pub_log('EARLY_HOLD',reason='REPEAT_CONFLICT_OR_NO_ADJACENT_EXTENSION');return []
            # Every surviving path must agree on the lexical display text.
            extensions={}
            for root,path in paths.items():
                start=path['frontier'];query_start=path.get('query_start',root[2]);end=query_start+len(words)
                extensions[root]=[lexical(w) for w in db[root[:2]][1][start:end]]
            values=list(extensions.values())
            if not values or not values[0] or any(v!=values[0] for v in values[1:]):
                self._pub_log('EARLY_HOLD',reason='CANDIDATES_DISAGREE_ON_DISPLAY');return []
            count=len(values[0]);text=' '.join(values[0]);mapping=[]
            for root,path in paths.items():
                begin=path['frontier'];end=begin+count
                path['published']+=list(range(begin,end));path['frontier']=end
                path.pop('query_start',None)
                mapping.append(dict(surah=root[0],ayah=root[1],root_start=root[2],start_word=begin,end_word=end))
            self._pre_paths=paths;self._publication_counter+=1
            publication_id=f"{self._scope}:{self._publication_counter}"
            record=dict(publication_id=publication_id,source=deepcopy(self._source),candidate_positions=mapping,text=text)
            self._pre_records.append(record)
            self._pub_log('EARLY_TEXT_PUBLISHED',**record)
            return [dict(mode='QURAN',surah=None,ayah=None,surah_name=None,text=text,display_text=text,canonical_text=text,
                matched_start_word=0,matched_end_word=count,display_mode='FULL_PHRASE',
                decision='E_TEXT_CONFIRMED_LOCATION_PENDING',safety='SAFE_TO_DISPLAY',score=100.0,overlap_count=count,
                transcription=hypothesis,safety_reason='Ordered ASR phrase with canonical display consensus; location unconfirmed, not calibrated acoustic confidence',
                tracker_reason='Text published without committing a Quran location',location_status='PENDING',
                word_span_scope='STANDALONE_PHRASE_NOT_VERSE_OFFSETS',publication_id=publication_id,
                candidate_word_positions=mapping,original_recognition_source=deepcopy(self._source),
                context_inferred_word_indices=[],has_unverified_context_words=False,caption_basis='ORDERED_ASR_CANONICAL_TEXT_CONSENSUS',
                counts_as_current_update_progress=False,current_recognized_word_count=0,
                acoustic_word_timestamps=None,independent_acoustic_verification=False)]

        def _reconcile(self,messages):
            if self._pre_resolved or not self._pre_records:return
            keys={(m.get('surah'),m.get('ayah')) for m in messages if m.get('safety')=='SAFE_TO_DISPLAY' and m.get('surah')}
            winners=[(root,path) for root,path in self._pre_paths.items() if root[:2] in keys]
            if len(winners)!=1:
                self._pub_log('PRELOCK_MAPPING_CONFLICT',confirmed_location=[self.surah,self.ayah],
                    candidate_roots=[list(k) for k in self._pre_paths],reason='NO_UNIQUE_CANONICAL_MAPPING; NEVER_RELABEL_PREVIOUS_TEXT')
                last=self._pre_records[-1]['source']
                self._conflict_until=(last['audio_context_epoch'],last['inference_window_end_sample'])
                self._pre_resolved=True
                return
            root,path=winners[0]
            for record in self._pre_records:
                supported=[m for m in record['candidate_positions'] if (m['surah'],m['ayah'],m['root_start'])==root]
                if len(supported)!=1:raise AssertionError('missing preview reconciliation proof')
                span=supported[0]
                # An unlocated preview is not a numbered canonical delivery.
                # Do not seed canonical offsets from legacy preview accounting.
                if not getattr(self,'_require_located_publication',False):
                    self._commit(root[:2],span['start_word'],span['end_word'],record['source'])
                self._pub_log('PRELOCK_TEXT_MAPPED_CANONICAL_STILL_REQUIRED',publication_id=record['publication_id'],
                    location=list(root[:2]),start=span['start_word'],stop=span['end_word'],
                    original_source=record['source'],location_confirmation=self._source)
            self._pre_resolved=True

        def _trim(self,message,start,stop):
            m=deepcopy(message);key=(m['surah'],m['ayah'])
            m.update(matched_start_word=start,matched_end_word=stop,
                text=' '.join(db[key][1][start:stop]),display_text=' '.join(db[key][1][start:stop]),overlap_count=stop-start)
            for field in ['context_inferred_word_indices','historically_recovered_word_indices','orthographic_variant_word_indices']:
                m[field]=[j for j in m.get(field,[]) if start<=j<stop]
            m['evidence_records']=[s for s in m.get('evidence_records',[]) if any(start<=p['canonical_word_index']<stop for p in s['matched_canonical_positions'])]
            current={p['canonical_word_index'] for s in m['evidence_records']
                if s['sequence_number']==self._source['sequence_number'] and s['audio_context_epoch']==self._source['audio_context_epoch']
                for p in s['matched_canonical_positions'] if start<=p['canonical_word_index']<stop}
            m['current_recognized_word_count']=0 if m.get('decision')=='INITIAL_RECORDED_EVIDENCE_RECOVERY' else len(current)
            m['counts_as_current_update_progress']=False # display copy; accounting is kept separately
            m['has_unverified_context_words']=bool(m['context_inferred_word_indices'])
            if message.get('context_inferred_word_indices') and not m['context_inferred_word_indices']:
                m['safety_reason']='Only ASR-supported words in this published span; older context-inferred offsets were suppressed'
                m['tracker_reason']='No late insertion after newer publication; underlying E recovery decision retained separately'
                m['source_tracking_decision']=message['decision']
            m['caption_basis']=('QURAN_REFERENCE_WITH_CONTEXT_RECOVERY' if m['context_inferred_word_indices'] else
                'ASR_ORTHOGRAPHIC_VARIANT_WITH_EXACT_NEIGHBORS' if m['orthographic_variant_word_indices'] else 'EXACT_ASR_CANONICAL_WORDS')
            m['publication_kind']='LOCATED_INCREMENTAL_SPAN'
            # E alone authorizes recovery. Canonical inference is display
            # policy, never an additional acoustic observation or progress vote.
            inferred=set(m['context_inferred_word_indices'])
            conjunction=set(self.contextual_waw_recovered.get(key,set()))
            m['word_evidence_labels']=[dict(canonical_word_index=j,
                label='CONTEXT_INFERRED' if j in inferred else
                    'CONTEXTUAL_CONJUNCTION_RECOVERY' if j in conjunction else
                    'ASR_ORTHOGRAPHIC_VARIANT' if j in m['orthographic_variant_word_indices'] else 'ASR_OBSERVED',
                directly_asr_observed=j not in inferred|conjunction,
                independent_acoustic_verification=False) for j in range(start,stop)]
            m['context_recovery_records']=[dict(canonical_word_index=j,label='CONTEXT_INFERRED',
                canonical_word=db[key][1][j],observed_in_asr=False,can_prove_spoken=False,
                authority='UNIFIED_BOUNDED_CONTEXT_RECOVERY',
                rules=deepcopy([r for r in self.last_context_gap_candidates
                    if (r['surah'],r['ayah'])==key and j in r.get('missing_word_indices',[r['missing_word_index']])]),
                context_confirmation=deepcopy(self._source)) for j in sorted(inferred)]
            m['publication_diagnostics']=deepcopy(self.publication_events)
            return m

        def _reconcile_historical_spans(self,messages):
            # Reuse E-authorized locations and ORIGINAL source records. This
            # does not manufacture acoustic observations or mutate E's cursor.
            groups={key:deepcopy(ms) for key,ms in self._historical_pending.items()}
            regular=[]
            for m in messages:
                key=(m.get('surah'),m.get('ayah'))
                if m.get('decision')=='INITIAL_RECORDED_EVIDENCE_RECOVERY':groups.setdefault(key,[]).append(m)
                else:regular.append(m)
            if not groups:return messages
            proofs={pos:item['latest'] for pos,item in self.ledger.positions.items()}
            options={pos:[item['first'],item['latest']] for pos,item in self.ledger.positions.items()}
            for ms in groups.values():
                for m in ms:
                    for src in m.get('evidence_records',[]):
                        for pos in src['matched_canonical_positions']:
                            proofs[(pos['surah'],pos['ayah'],pos['canonical_word_index'])]=src
                            options.setdefault((pos['surah'],pos['ayah'],pos['canonical_word_index']),[]).append(src)
            output=[]
            for key,ms in sorted(groups.items()):
                observed={j for m in ms for j in range(m['matched_start_word'],m['matched_end_word'])}
                # A later full EXACT hypothesis may resolve a held historical
                # gap. Never concatenate overlapping partial queries to do so.
                query=norm(self._source['hypothesis']).split()
                if key in self._historical_pending and query==db[key][0]:
                    ledger=type(self.ledger)();obs=ledger.observe(query,self._source)
                    ledger.record(key,db[key][0],obs)
                    for pos,item in ledger.positions.items():
                        proofs[pos]=item['first'];options.setdefault(pos,[]).append(item['first'])
                    observed=set(range(len(query)))
                if not observed:continue
                missing=set(range(len(db[key][0])))-observed
                # Publisher orders exact historical spans; it cannot infer gaps.
                if missing:
                    self._historical_pending[key]=deepcopy(ms)
                    self._pub_log('HISTORICAL_CONTEXT_HOLD',location=list(key),missing=sorted(missing),reason='MISSING_OBSERVED_HISTORY')
                    continue
                self._historical_pending.pop(key,None)
                stop=max(observed)+1
                m=deepcopy(ms[0]);inf=[]
                self._historical_context_gaps[key]=set(inf)
                records=[]
                recorded=set()
                for j in sorted(observed):
                    for src in options.get((*key,j),[]):
                        identity=(j,src['session_id'],src['sequence_number'],src['audio_context_epoch'],
                            src['inference_window_start_sample'],src['inference_window_end_sample'],src['hypothesis_sha256'])
                        if identity in recorded:continue
                        recorded.add(identity)
                        # Keep a separate proof per word; preserve the original
                        # hypothesis and token coordinates without relabeling it.
                        src=deepcopy(src)
                        src['matched_canonical_positions']=[p for p in src['matched_canonical_positions']
                            if (p['surah'],p['ayah'],p['canonical_word_index'])==(*key,j)]
                        records.append(src)
                m.update(matched_start_word=0,matched_end_word=stop,text=' '.join(db[key][1][:stop]),display_text=' '.join(db[key][1][:stop]),
                    overlap_count=stop,evidence_records=records,context_inferred_word_indices=inf,
                    historically_recovered_word_indices=sorted(observed),counts_as_current_update_progress=False,
                    current_recognized_word_count=0,has_unverified_context_words=bool(inf),
                    adaptive_context_recovery_rules=[],location_confirmation=deepcopy(self._source))
                output.append(m)
            quran=[m for m in regular if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
            other=[m for m in regular if m not in quran]
            ordered=sorted(self._history_waiting_messages+output+quran,key=lambda m:(m['surah'],m['ayah'],m['matched_start_word']))
            self._history_waiting_messages=[]
            # Historical gaps remain diagnostic; never hold current recitation
            # behind an old incomplete caption or a backlog of repaired text.
            if self._historical_pending:
                self._pub_log('HISTORICAL_GAP_RETAINED_CURRENT_RELEASED',locations=[list(k) for k in self._historical_pending])
            if len(self._historical_pending)>128:
                for key in sorted(self._historical_pending)[:-128]:self._historical_pending.pop(key)
            return other+ordered

        def _filter_and_commit(self,messages):
            output=[]
            for m in messages:
                # An explicit Ameen separator may finish the old Fatiha and
                # start another surah in one primary query. Commit its ending
                # to the SAME occurrence as its previously published prefix.
                previous_occurrence=m.pop('_ameen_previous_occurrence',None)
                if previous_occurrence is not None and previous_occurrence!=self.occurrence_id:
                    current=self.occurrence_id
                    try:
                        self.occurrence_id=previous_occurrence
                        output.extend(self._filter_and_commit([m]))
                    finally:self.occurrence_id=current
                    continue
                if m.get('safety')!='SAFE_TO_DISPLAY' or not m.get('surah'):
                    output.append(m);continue
                key=(m['surah'],m['ayah']);identity=self._identity(key)
                previous=self._last_publication_order.get(self.occurrence_id)
                offsets=[j for j in range(m['matched_start_word'],m['matched_end_word']) if
                    (*identity,j) not in self._published and (previous is None or (*key,j)>previous)]
                suppressed=sorted(set(range(m['matched_start_word'],m['matched_end_word']))-set(offsets))
                if suppressed:self._pub_log('OLD_OR_ALREADY_PUBLISHED_SUPPRESSED',location=list(key),positions=suppressed)
                while offsets:
                    start=offsets.pop(0);stop=start+1
                    while offsets and offsets[0]==stop:offsets.pop(0);stop+=1
                    part=self._trim(m,start,stop);output.append(part)
                    if part.get('decision')=='INITIAL_RECORDED_EVIDENCE_RECOVERY':
                        # Native fields count accepted canonical positions, not
                        # acoustic proofs. Register the inferred classification
                        # consistently; leave the ASR ledger and audio cache alone.
                        inferred=set(part.get('context_inferred_word_indices',[]))
                        self.contextual_gap_recovered.setdefault(key,set()).update(inferred)
                        self.confirmed.setdefault(key,set()).update(inferred)
                        self._overlay_issued.update((*key,j) for j in inferred)
                    self._commit(key,start,stop,self._source)
            return output

        def publication_text(self,message):
            # Wire projection only. Keep matching/recovery response text exact.
            key=(message.get('surah'),message.get('ayah'))
            start,stop=message.get('matched_start_word'),message.get('matched_end_word')
            if key in db and type(start) is int and type(stop) is int and 0<=start<stop<=len(db[key][0]):
                span=db[key][1][start:stop]
                if message.get('text')==' '.join(span):
                    return ' '.join(lexical(w,attach_pause=True) for w in span)
            return message.get('text')

        def _completed_fatiha_opening(self):
            p=getattr(env.get('recognition_session'),'prayer',None)
            opening=self._accepted_basmala_opening
            return bool(p and p.machine.quran_allowed() and opening and opening['surah']==1
                and opening['generation']==p.recitation_generation
                and (self.surah,self.ayah)==(1,7) and self._final_anchor
                and self.last_emitted_offset.get((1,7),-1)==len(db[1,7][0])-1)

        def _azure_short_opening_receipt(self, p, source):
            """Convert a validated final, never a displayed packet, to this buffer."""
            session=env.get('recognition_session');state=env['continuous_audio_context']
            if not getattr(p,'external_azure',False):return None
            with p.state_lock:
                slot=p.post_fatiha_basmala
                receipt=slot.get('azure_receipt') if slot else None
                if (not receipt or slot['following'] or not p.quran_healthy()
                        or getattr(p,'transport_gap_pending',False)
                        or receipt['scope']!=p._basmala_scope(session)
                        or receipt['cue_end']!=p.evidence.last_cue_end
                        or receipt['audio_context_epoch']!=state.context_epoch
                        or source.get('session_id')!=session.session_id
                        or source.get('audio_context_epoch')!=state.context_epoch
                        or source.get('source_kind')!='PRIMARY_ASR'
                        or source['sequence_number']<=receipt['sequence_number']
                        or self._final_anchor['audio_context_epoch']!=state.context_epoch
                        or not receipt['fatiha_end']<receipt['start']<receipt['end']):return None
                base=p.quran_origin+p.evidence.total-len(state.samples)
                start,end=receipt['start']-base,receipt['end']-base
                if not 0<=start<end<=len(state.samples):return None
                if start<self._final_anchor['inference_window_end_sample']:return None
                return dict(generation=p.recitation_generation,surah=None,basmala=True,
                    sequence=receipt['sequence_number'],source=dict(
                        session_id=session.session_id,audio_context_epoch=state.context_epoch,
                        sequence_number=receipt['sequence_number'],
                        inference_window_start_sample=start,inference_window_end_sample=end,
                        source_kind='AZURE_VALIDATED_POST_FATIHA_BASMALA',
                        result_id=receipt['result_id'],scope=receipt['scope']))

        def _short_opening_transition(self, hypothesis):
            from integrated_tracking import Observation
            # The ordinary three-word guard remains intact. A short whole
            # opening additionally needs an already independently accepted
            # post-Fatiha Basmala and fresh separated acoustic source.
            opening=self._accepted_basmala_opening
            p=getattr(env.get('recognition_session'),'prayer',None)
            src=self._source;words=norm(hypothesis).split()
            if (p and 1<=len(words)<3 and self._completed_fatiha_cursor()
                    and (not opening or opening.get('surah') is not None)):
                opening=self._azure_short_opening_receipt(p,src) or opening
            if (not p or not p.machine.quran_allowed() or not opening
                    or opening.get('surah') is not None or not opening.get('basmala')
                    or opening['generation']!=p.recitation_generation
                    or not 1<=len(words)<3 or not self._completed_fatiha_cursor()):return []
            prior=opening.get('source')
            if (not prior or any(src.get(k)!=prior.get(k) for k in ('session_id','audio_context_epoch'))
                    or src['sequence_number']<=prior['sequence_number']
                    or src['inference_window_end_sample']<=prior['inference_window_end_sample']):return []
            if src['inference_window_start_sample']<prior['inference_window_end_sample']:
                # A final hypothesis may arrive during the following pause.
                # Reuse retained voiced intervals, not the Basmala retry ROI's
                # one-second recency cutoff. All intervals must still be inside
                # this exact ASR source, wholly after the accepted Basmala.
                state=env['continuous_audio_context'];evidence=p.evidence
                shift=evidence.total-len(state.samples)
                islands=list(evidence.closed_islands)
                if evidence.in_speech:
                    islands.append(dict(acousticIslandStart=evidence.island_start,acousticIslandEnd=evidence.island_end))
                fresh=[i for i in islands if
                    max(prior['inference_window_end_sample'],src['inference_window_start_sample'])<=i['acousticIslandStart']-shift
                    and i['acousticIslandEnd']-shift<=src['inference_window_end_sample']
                    and i['acousticIslandEnd']-i['acousticIslandStart']>=2880]
                if len(fresh)!=1:return []
            # Whole-query uniqueness includes mid-ayah competitors, not just
            # openings. An ambiguous token never becomes location authority.
            hits=[(s,a,j) for (s,a),(tokens,_) in db.items()
                  for j in range(len(tokens)-len(words)+1) if tokens[j:j+len(words)]==words]
            if len(hits)!=1:return []
            s,a,j=hits[0]
            if s==1 or a!=1 or j or words!=db[s,a][0]:return []
            self._accepted_basmala_opening=opening
            old=self.surah;self.surah,self.ayah=s,a
            obs=Observation(tuple(words),deepcopy(src),tuple(range(len(words))))
            self.ledger.record((s,a),db[s,a][0],obs,allowed=set(range(len(words))))
            self.confirmed[s,a]=set(range(len(words)));self.last_emitted_offset[s,a]=len(words)-1
            self.last_full_ayah=(s,a)
            self.phrase_acoustic_anchor[self._phrase_identity((s,a))]=((s,a),src['audio_context_epoch'],src['inference_window_end_sample'])
            message=self._message_for((s,a),0,len(words),hypothesis,'SUPPORTED_SHORT_SURAH_OPENING')
            legacy=env['tracker'];legacy.last_surah,legacy.last_ayah=s,a
            legacy.last_word_end_index=len(words);legacy.last_display_text=message['text']
            self._current_progress_messages=self._current_progress_messages+[message]
            self._log('SHORT_OPENING_SOURCE_CONFIRMED',previous_surah=old,surah=s)
            return [message]

        def _completed_fatiha_cursor(self):
            return ((self.surah,self.ayah)==(1,7) and self._final_anchor is not None
                    and self.last_emitted_offset.get((1,7),-1)==len(db[1,7][0])-1)

        def _queue_opening_basmala(self,hypothesis):
            p=env['recognition_session'].prayer
            self._basmala_held_in_current_query=True
            previous=self._pending_opening_basmala
            # A rolling view can overlap the completed Fatiha while a newer
            # isolated decode proves the same Basmala wholly after its anchor.
            # Keep the opening identity, but do not let that older source veto
            # the newer, complete source at the immediate-publication gate.
            newer_opening_source=bool(previous and self._completed_fatiha_opening() and
                previous['generation']==p.recitation_generation and
                previous['source']['session_id']==self._source['session_id'] and
                previous['source']['audio_context_epoch']==self._source['audio_context_epoch'] and
                previous['source']['sequence_number']<self._source['sequence_number'] and
                previous['source']['inference_window_start_sample']<
                    self._final_anchor['inference_window_end_sample']<=self._source['inference_window_start_sample'] and
                env['contains_basmala'](hypothesis))
            if not (previous and previous['generation']==p.recitation_generation and
                    previous['source']['audio_context_epoch']==self._source['audio_context_epoch'] and
                    self._source['inference_window_start_sample']<previous['source']['inference_window_end_sample']) or newer_opening_source:
                self._pending_opening_basmala=dict(source=deepcopy(self._source),hypothesis=hypothesis,
                    generation=p.recitation_generation,opening=deepcopy(self._accepted_basmala_opening))
            self._pub_log('BASMALA_OPENING_PENDING',reason='AWAIT_EXISTING_ACCEPTED_OPENING')
            return []

        def _resolve_opening_basmala(self,messages):
            session=env.get('recognition_session');p=getattr(session,'prayer',None)
            if p is None:return messages
            located=[m for m in messages if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
            old=self._accepted_basmala_opening
            fresh=self._source.get('prayer_occurrence_authorization')
            cross=any(r['event']=='ACCEPTED_CROSS_SURAH_TRANSITION' for r in self.trace)
            if located and cross and old and old['surah'] is None and old['generation']==p.recitation_generation:
                # Bind an already displayed post-Fatiha opening; do not reopen it.
                old['surah']=self.surah
            elif located and (old is None or cross or (old['generation']!=p.recitation_generation and
                    (fresh or p.recitation_phase=='EXPECTING_FATIHA'))):
                self._accepted_basmala_opening=dict(generation=p.recitation_generation,
                    sequence=self._source['sequence_number'],surah=self.surah,basmala=False)
            opening=self._accepted_basmala_opening
            if located and any((m.get('surah'),m.get('ayah'))==(1,1) for m in located):
                opening['basmala']=True
            pending=self._pending_opening_basmala
            if not pending:return messages
            src=pending['source']
            if (not p.machine.quran_allowed() or pending['generation']!=p.recitation_generation or
                    src['session_id']!=self._source['session_id'] or
                    src['audio_context_epoch']!=self._source['audio_context_epoch'] or
                    src['inference_window_end_sample']<self._source['inference_window_start_sample']):
                self._pending_opening_basmala=None
                self._pub_log('BASMALA_PENDING_RETIRED',reason='SOURCE_OR_OPENING_SCOPE_ENDED')
                return messages
            immediate=(self._completed_fatiha_opening() and
                src['inference_window_start_sample']>=self._final_anchor['inference_window_end_sample'])
            if immediate:
                opening=self._accepted_basmala_opening=dict(generation=p.recitation_generation,
                    sequence=self._source['sequence_number'],surah=None,basmala=False)
            if (not located and not immediate) or not opening or opening['generation']!=p.recitation_generation:return messages
            # Occurrence increments from an ordinary verse repeat do not qualify.
            if pending['opening'] is not None and pending['opening']['sequence']==opening['sequence']:
                if self._source['sequence_number']>src['sequence_number']:
                    self._pending_opening_basmala=None
                    self._pub_log('BASMALA_PENDING_RETIRED',reason='CONFIRMED_CONTINUATION_OF_EXISTING_SURAH')
                return messages
            self._pending_opening_basmala=None
            if opening['basmala']:return messages
            canonical=' '.join(db[1,1][1])
            m=dict(mode='QURAN',surah=None,ayah=None,text=canonical,display_text=canonical,
                matched_start_word=0,matched_end_word=4,decision='BASMALA_DISPLAY',
                safety='SAFE_TO_DISPLAY',display_mode='FULL_PHRASE',overlap_count=4,
                transcription=pending['hypothesis'],original_recognition_source=deepcopy(src))
            if located and located[0]['surah']==1 and located[0]['ayah'] in (1,2,3):
                from integrated_tracking import EvidenceLedger
                ledger=EvidenceLedger();obs=ledger.observe(norm(pending['hypothesis']).split(),src)
                ledger.record((1,1),db[1,1][0],obs)
                m.update(surah=1,ayah=1,decision='FATIHA_BASMALA_CONFIRMED',
                    recitation_occurrence_id=self.occurrence_id,
                    evidence_records=[v['first'] for v in ledger.positions.values()])
            opening['basmala']=True
            opening['source']=deepcopy(src)
            self._pub_log('BASMALA_ACCEPTED_OPENING',opening=opening,original_source=src)
            return [m]+messages

        def process(self,hypothesis):
            if self._publication_active:return super().process(hypothesis)
            state=env['continuous_audio_context']
            if self._publication_session is not None and self._publication_session!=state.session_id:
                self.reset();env['tracker'].reset()
            self._publication_session=state.session_id
            self.publication_events=[];self._publication_active=True
            try:
                messages=super().process(hypothesis)
                self._publication_progress=deepcopy(super().recognition_progress_messages(messages))
                self._publication_sequence=(state.session_id,state.next_sequence-1)
                if self._pre_records and not self._pre_resolved and self._pre_records[-1]['source']['audio_context_epoch']!=self._source['audio_context_epoch']:
                    self._pre_resolved=True
                    self._publication_scope_hold=True
                    self._pub_log('PRELOCK_EPOCH_HOLD',reason='OLD_UNLOCATED_TEXT_NOT_MAPPED_ACROSS_AUDIO_CLOCKS')
                if self._publication_scope_hold:
                    return [m for m in messages if not m.get('surah')]
                if self.surah is None:
                    return (self._prayer_caption(hypothesis,messages) if getattr(self,'_require_located_publication',False)
                            else messages+self._early(hypothesis))
                self._reconcile(messages)
                if self._conflict_until:
                    epoch,end=self._conflict_until
                    if self._source['audio_context_epoch']==epoch and self._source['inference_window_start_sample']<end:
                        self._pub_log('CONFLICT_OVERLAP_HOLD',reason='CANNOT_DISTINGUISH_REVISION_FROM_NEW_PHRASE')
                        return [m for m in messages if not m.get('surah')]
                    self._conflict_until=None
                output=self._filter_and_commit(self._resolve_opening_basmala(self._reconcile_historical_spans(messages)))
                for message in output:
                    message['publication_open_gaps']={f'{occ}:{s}:{a}':sorted(js) for (occ,s,a),js in self._open_publication_gaps.items() if js}
                    message['publication_underlying_cursor']=[self.surah,self.ayah]
                return self._prayer_caption(hypothesis,output) if getattr(self,'_require_located_publication',False) else output
            finally:self._publication_active=False

    return TextFirstQuranTracker
