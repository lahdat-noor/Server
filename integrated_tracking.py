"""Version E: shared location/cursor evidence around the protected A engine.

No audio/model imports. Location authority remains A's exact current-query
decision. The journal NEVER votes, concatenates hypotheses, or timestamps words.
It can seed an already confirmed location's earlier exact prefix, and supplies
original recognition provenance to the sequential cursor's emissions.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from adaptive_recovery import AdaptiveSingleWordRecovery


@dataclass
class Observation:
    tokens: tuple
    source: dict
    original_indices: tuple


class EvidenceLedger:
    """Bounded pre-location journal + per-occurrence canonical-position support."""
    def __init__(self):
        self.journal = OrderedDict()
        self.positions = {}

    def observe(self, tokens, source):
        original = source['original_normalized_tokens']
        starts = [i for i in range(len(original)-len(tokens)+1)
                  if original[i:i+len(tokens)] == list(tokens)]
        indices = tuple(range(starts[0], starts[0]+len(tokens))) if len(starts) == 1 else (None,)*len(tokens)
        key = (source['session_id'], source['audio_context_epoch'],
               source['inference_window_start_sample'], source['inference_window_end_sample'], tuple(tokens))
        obs = Observation(tuple(tokens), deepcopy(source), indices)
        # An identical view/text gets no additional confirmation weight.
        if key not in self.journal:
            self.journal[key] = obs
            if len(self.journal) > 64:
                self.journal.popitem(last=False)
        return obs

    def record(self, key, canonical, observation, allowed=None, variants=None):
        hits = {}
        for block in SequenceMatcher(None, observation.tokens, canonical, autojunk=False).get_matching_blocks():
            for d in range(block.size):
                hits[block.b+d] = (block.a+d, 'EXACT_NORMALIZED_ASR_TOKEN')
        for j, i in (variants or {}).items():
            hits[j] = (i, 'ORTHOGRAPHIC_VARIANT_WITH_TWO_EXACT_NEIGHBORS')
        for j, (i, kind) in hits.items():
            if allowed is not None and j not in allowed:
                continue
            source = deepcopy(observation.source)
            source['matching_tokens'] = list(observation.tokens)
            source['original_normalized_token_indices'] = list(observation.original_indices)
            source['matched_canonical_positions'] = [dict(surah=key[0], ayah=key[1], canonical_word_index=j,
                canonical_token=canonical[j], transcript_token=observation.tokens[i], matching_token_index=i,
                original_normalized_token_index=observation.original_indices[i], support_kind=kind)]
            pos = (*key, j)
            if pos not in self.positions:
                self.positions[pos] = dict(first=source, latest=source)
            else:
                self.positions[pos]['latest'] = source

    def prefix_for_lock(self, key, canonical, current, current_source):
        """Only whole, contiguous prior queries compatible with this SAME ayah.

        No recovery across gaps, epochs, session changes or later-to-earlier
        source order. Shared/overlapping views remain text support, not votes.
        """
        if not current:
            return set()
        first_current = min(current)
        found = set()
        frontier = 0
        compatible = []
        for obs in self.journal.values():
            src = obs.source
            if (src['session_id'] != current_source['session_id']
                    or src['audio_context_epoch'] != current_source['audio_context_epoch']
                    or src['sequence_number'] >= current_source['sequence_number']
                    or src['inference_window_end_sample'] > current_source['inference_window_end_sample']
                    or len(obs.tokens) < 2):
                continue
            starts = [j for j in range(len(canonical)-len(obs.tokens)+1)
                      if tuple(canonical[j:j+len(obs.tokens)]) == obs.tokens]
            if len(starts) != 1:
                continue
            a = starts[0]
            positions = set(range(a, a+len(obs.tokens)))
            if max(positions) >= first_current:
                continue
            # Do not assemble reversed earlier chunks into an invented prefix.
            # Overlap is compatible support, never an extra independent vote.
            if a > frontier or a+len(obs.tokens) <= frontier:
                continue
            frontier = a+len(obs.tokens)
            compatible.append((obs, positions))
            found.update(positions)
        # A long-ayah prefix must be contiguous from its first canonical word;
        # absence is not converted into canonical evidence.
        if not set(range(first_current)) <= found:
            return set()
        for obs, positions in compatible:
            self.record(key, canonical, obs, allowed=positions)
        return found


def install(env, Accepted):
    db = env['AYAH_WORDS']
    norm = env['normalize_arabic']
    index = env['QURAN_TOKEN_POSITION_INDEX']
    Core = env['QuranWordProgress']
    adaptive = AdaptiveSingleWordRecovery(env)
    last_ayah = {}
    for s, a in db:
        last_ayah[s] = max(last_ayah.get(s, 0), a)

    class IntegratedQuranTracker(Accepted):
        def reset(self):
            super().reset()
            self.ledger = EvidenceLedger()
            self.location_candidates = []
            self.trace = []
            self.occurrence_id = 0
            self._scope = None
            self._outer = False
            self._source = None
            self._locking_key = None
            self._candidate_cache = OrderedDict()
            self._final_anchor = None
            self._pending_cross_source = None
            self._emit_step = None
            self.adaptive_recovery = adaptive
            self._adaptive_authorization = None
            self._recovery_previous_source = None

        def _log(self, event, **details):
            self.trace.append(dict(event=event, **details))

        def _source_record_E(self, hypothesis):
            state = env['continuous_audio_context']
            support = self._request_recognition_source or dict(source_kind='STATE_WINDOW_METADATA',
                inference_window_start_sample=state.inference_window_start_sample,
                inference_window_length_samples=state.inference_window_length_samples)
            return dict(hypothesis=str(hypothesis), original_normalized_tokens=norm(hypothesis).split(),
                session_id=getattr(state, 'session_id', None), sequence_number=state.next_sequence-1,
                audio_context_epoch=state.context_epoch, **support,
                inference_window_end_sample=support['inference_window_start_sample']+support['inference_window_length_samples'],
                retained_source_length_samples=len(state.samples),
                available_source_fingerprint=deepcopy(getattr(state, 'diagnostic_source_fingerprint', None)),
                hypothesis_sha256=sha256(str(hypothesis).encode('utf-8')).hexdigest(),
                token_coordinates='NORMALIZED_TEXT_TOKENS_NOT_AUDIO_TIMESTAMPS',
                acoustic_word_timestamps=None, independent_acoustic_verification=False)

        def _observe_candidates(self, words):
            token_key = tuple(words)
            if token_key not in self._candidate_cache:
                ranked = []
                for key in Core._candidate_keys(self, words):
                    ev = env['ayah_evidence'](words, key)
                    if ev and (ev['longest'] >= 2 or ev['unique']):
                        ranked.append(dict(location=list(key), longest=ev['longest'], count=ev['count'],
                            observed_indices=sorted(ev['matched']), unique_word=ev['unique'],
                            accepted_credible=bool(Core._credible_first(self, ev)),
                            rank=ev['longest']*5+ev['count']+2*ev['unique']))
                ranked.sort(key=lambda c: (-c['rank'], c['location']))
                self._candidate_cache[token_key] = ranked[:12]
                if len(self._candidate_cache) > 128:
                    self._candidate_cache.popitem(last=False)
            self.location_candidates = deepcopy(self._candidate_cache[token_key])

        def _find_first(self, words):
            self.ledger.observe(words, self._source)
            self._observe_candidates(words)
            first = super()._find_first(words)
            self._locking_key = first
            self._log('LOCATION_CONFIRMED' if first else 'LOCATION_HOLD',
                location=list(first) if first else None, candidates=self.location_candidates,
                journal_views=len(self.ledger.journal), independent_acoustic_votes=0,
                authority='UNCHANGED_ACCEPTED_CURRENT_QUERY_RULE')
            return first

        def _candidate_keys(self, words):
            # Preserve A's already accepted mid-recitation cross-surah policy.
            # The extra completed-surah occurrence rule never replaces it.
            return super()._candidate_keys(words)

        def recognition_progress_messages(self, messages):
            """Only this update's acknowledged ASR-backed offsets affect A windows.

            Historical display and inferred/variant labels remain on the original
            message. This separate accounting view never rewrites display spans.
            """
            progress = []
            for m in super().recognition_progress_messages(messages):
                if m.get('decision') == 'E_HISTORICAL_LOCATION_RECOVERY':
                    continue
                if m.get('recognition_origin') != 'INTEGRATED_POSITION_LEDGER':
                    progress.append(m)
                    continue
                current = sorted({p['canonical_word_index'] for s in m.get('evidence_records', [])
                    if s['sequence_number'] == self._source['sequence_number']
                    and s['audio_context_epoch'] == self._source['audio_context_epoch']
                    for p in s['matched_canonical_positions']})
                spans = []
                for j in current:
                    if spans and spans[-1][-1]+1 == j:
                        spans[-1].append(j)
                    else:
                        spans.append([j])
                for span in spans:
                    part = dict(m, matched_start_word=span[0], matched_end_word=span[-1]+1,
                        context_inferred_word_indices=[], current_recognized_word_count=len(span),
                        counts_as_current_update_progress=True)
                    progress.append(part)
            return progress

        def _single_missing_word_candidate(self, key, pending, floor, transcript):
            if not adaptive.fresh_update(self):return None
            future={j for j in pending if j>floor}
            if future and floor+1 not in pending and len(set(range(floor+1,max(future)+1))-future)>1:
                return None
            if self._adaptive_authorization is not None:
                candidate=self._adaptive_authorization
                if (candidate['surah'],candidate['ayah'],candidate['missing_word_index'])==(*key,floor+1):
                    return deepcopy(candidate)
            candidate = super()._single_missing_word_candidate(key, pending, floor, transcript)
            if not candidate:
                candidate = self._forward_supported_gap(key, pending, floor)
            if candidate and candidate['evidence_mode']=='SAME_ASR_HYPOTHESIS':
                # The literal adjacent pair and the aligned right position
                # must be the SAME occurrence, not two repeated right words.
                li=floor if floor>=0 else len(db[(key[0],key[1]-1)][0])-1
                lk=key if floor>=0 else (key[0],key[1]-1)
                left=self.ledger.positions.get((*lk,li))
                right=self.ledger.positions.get((*key,floor+2))
                if left and right and adaptive.same(left['latest'],right['latest']):
                    lp=adaptive.point(left['latest'],lk,li);rp=adaptive.point(right['latest'],key,floor+2)
                    if lp and rp:
                        li=lp.get('original_normalized_token_index');ri=rp.get('original_normalized_token_index')
                        if li is None or ri is None:
                            if left['latest']['matching_tokens']!=right['latest']['matching_tokens']:candidate=None
                            li=lp['matching_token_index'];ri=rp['matching_token_index']
                        if ri!=li+1:candidate=None
            if (candidate and candidate['gap_kind'] == 'NEXT_AYAH_FIRST_WORD'
                    and candidate['evidence_mode'] != 'SAME_ASR_HYPOTHESIS'
                    and not candidate['second_right_anchor']):
                words = norm(transcript).split()
                forward = env['ayah_evidence'](words, (key[0], key[1]+1))
                if not (forward and (forward['longest'] >= 2 or forward['unique'])):
                    self._log('GAP_HOLD', position=[*key, candidate['missing_word_index']],
                        reason='LONE_RIGHT_ANCHOR_WAIT_FOR_CORRECTION_OR_FORWARD_PROGRESS')
                    candidate = None
            if not candidate:
                candidate=adaptive.rule(self,key,pending,floor,transcript)
            if not candidate:return None
            self._log('GAP_RECOVERY', position=[*key, candidate['missing_word_index']],
                rule=candidate, acoustic_word_verified=False)
            return candidate

        def _forward_supported_gap(self, key, pending, floor):
            """One same-ayah gap: prior right evidence + NEW ordered progress.

            This is explicitly canonical inference, never missing-word ASR
            confirmation. No completion on repeats, initial lock, inferred-left
            chains, multiple gaps, or an unchanged acoustic end coordinate.
            """
            step = self._emit_step
            if (not step or step['key'] != key or step['initial'] or floor < 0
                    or floor in self.contextual_gap_recovered.get(key, set())):
                return None
            expected = floor+1
            if expected in pending or expected+1 not in step['prior_pending']:
                return None
            old_max = max(step['prior_pending'], default=floor)
            new = step['current_matched']-set(range(old_max+1))
            if not new or not (step['longest'] >= 2 or step['unique']):
                return None
            end = max(pending)
            if not set(range(expected+1,end+1)) <= pending:
                return None
            anchor = self.phrase_acoustic_anchor.get(self._phrase_identity(key))
            source = self._source
            if not anchor or (source['audio_context_epoch'] != anchor[1]
                              or source['inference_window_end_sample'] <= anchor[2]):
                return None
            if (*key, floor) not in self.ledger.positions or (*key, expected+1) not in self.ledger.positions:
                return None
            candidate = dict(surah=key[0],ayah=key[1],missing_word_index=expected,
                missing_word=db[key][1][expected],gap_kind='WITHIN_AYAH',
                evidence_mode='PRIOR_PENDING_RIGHT_PLUS_NEW_FORWARD_EXACT_POSITIONS',
                second_right_anchor=True, observed_in_asr=False,can_prove_spoken=False,
                action='CANONICAL_BACKFILL',new_current_positions=sorted(new),
                left_anchor=db[key][0][floor],right_anchor=db[key][0][expected+1])
            return candidate

        def _resume_pending_ayah(self, hypothesis):
            """Revisit one retained first-word gap on fresh adjacent progress.

            This does not recognize the absent word. It releases an explicitly
            inferred canonical first word plus already observed remaining words,
            before reprocessing the CURRENT query through the unchanged cursor.
            Sample-end advancement is a freshness gate, not word alignment.
            """
            if not (env['ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS'] and
                    env['ENABLE_SINGLE_WORD_CONTEXT_BACKFILL']) or self.surah is None:
                return []
            resumed=self._resume_internal_adaptive(hypothesis)
            if resumed:return resumed
            left = (self.surah, self.ayah)
            key = (self.surah, self.ayah+1)
            following = (self.surah, self.ayah+2)
            if any(k not in db for k in (left, key, following)):
                return []
            last = len(db[left][0])-1
            canonical = db[key][0]
            # Exactly ONE absent word; every other target word was observed.
            if (len(canonical) < 2 or self.last_emitted_offset.get(left, -1) != last
                    or last in self.contextual_gap_recovered.get(left, set())
                    or self.last_emitted_offset.get(key, -1) != -1
                    or self.pending_observed.get(key, set()) != set(range(1, len(canonical)))):
                return []
            words = norm(hypothesis).split()
            forward = db[following][0]
            if len(forward) < 2 or words[:2] != forward[:2]:
                return []
            if any(obs.tokens == tuple(words)
                   and obs.source['session_id'] == self._source['session_id']
                   and obs.source['audio_context_epoch'] == self._source['audio_context_epoch']
                   and obs.source['sequence_number'] < self._source['sequence_number']
                   for obs in self.ledger.journal.values()):
                return []  # A repeated interpretation is not NEW forward support.
            ev = env['ayah_evidence'](words, following)
            if not (ev and {0, 1} <= ev['matched'] and ev['longest'] >= 2
                    and self._is_fresh_acoustic_evidence(following)):
                return []
            left_item = self.ledger.positions.get((*left, last))
            right_items = [self.ledger.positions.get((*key, j)) for j in range(1, len(canonical))]
            if not left_item or not all(right_items):
                return []
            left_source = left_item['first']
            rights = [item['first'] for item in right_items]
            source = self._source
            for original in [left_source]+rights:
                if (original['session_id'] != source['session_id']
                        or original['audio_context_epoch'] != source['audio_context_epoch']
                        or original['sequence_number'] >= source['sequence_number']
                        or original['inference_window_end_sample'] >= source['inference_window_end_sample']
                        or original['matched_canonical_positions'][0]['support_kind'] != 'EXACT_NORMALIZED_ASR_TOKEN'):
                    return []
            right = rights[0]
            if (right['sequence_number'] <= left_source['sequence_number']
                    or right['inference_window_end_sample'] <= left_source['inference_window_end_sample']
                    or right['matching_tokens'][:len(canonical)-1] != canonical[1:]
                    or db[left][0][-1] in right['matching_tokens']):
                return []
            # Common right anchors need two consecutive positions supported by
            # the SAME original query, never a concatenation of rolling texts.
            unique = index.get(canonical[1], set()) == {key}
            second_right = (len(canonical) >= 3 and
                all(r['hypothesis_sha256'] == right['hypothesis_sha256']
                    and r['sequence_number'] == right['sequence_number'] for r in rights[:2]))
            if not (unique or second_right):
                return []
            rule = dict(surah=key[0], ayah=key[1], missing_word_index=0,
                missing_word=db[key][1][0], gap_kind='NEXT_AYAH_FIRST_WORD',
                evidence_mode='RETAINED_RIGHT_PLUS_NEW_ADJACENT_AYAH_PREFIX',
                observed_in_asr=False, can_prove_spoken=False, action='CANONICAL_BACKFILL',
                left_source=deepcopy(left_source), right_sources=deepcopy(rights),
                forward_source=deepcopy(source), forward_location=list(following),
                forward_observed_positions=sorted(ev['matched']))
            self.last_context_gap_candidates.append(rule)
            self.contextual_gap_recovered.setdefault(key, set()).add(0)
            self.pending_observed[key].add(0)
            self._log('PENDING_AYAH_RESYNCHRONIZED', rule=rule, acoustic_word_verified=False)
            messages = self._emit(key, dict(matched=set(), recovered=set()), hypothesis,
                                  'E_PENDING_AYAH_CONTEXT_RECOVERY')
            for message in messages:
                message['pending_ayah_recovery'] = deepcopy(rule)
            if messages:
                self.ayah = key[1]
            return messages

        def _resume_internal_adaptive(self,hypothesis):
            key=(self.surah,self.ayah)
            if key not in db:return []
            floor=self.last_emitted_offset.get(key,-1)
            pending=self.pending_observed.get(key,set())
            if floor<0 or not pending or max(pending)!=len(db[key][0])-1:return []
            words=norm(hypothesis).split()
            if any(obs.tokens==tuple(words) and obs.source['sequence_number']<self._source['sequence_number']
                and obs.source['session_id']==self._scope and obs.source['audio_context_epoch']==self._source['audio_context_epoch']
                for obs in self.ledger.journal.values()):return []
            rule=adaptive.rule(self,key,pending,floor,hypothesis,forward=self._source)
            if not rule:return []
            self.last_context_gap_candidates.append(rule)
            self.contextual_gap_recovered.setdefault(key,set()).add(rule['missing_word_index'])
            self.pending_observed[key].add(rule['missing_word_index'])
            messages=self._emit(key,dict(matched=set(),recovered=set()),hypothesis,'E_ADAPTIVE_PENDING_CONTEXT_RECOVERY')
            for m in messages:m['adaptive_context_recovery_rules']=[deepcopy(rule)]
            self._log('ADAPTIVE_PENDING_RESYNCHRONIZED',rule=rule,acoustic_word_verified=False)
            return messages

        def _emit(self, key, ev, original_transcript, decision, evidence_transcript=None):
            words = norm(original_transcript if evidence_transcript is None else evidence_transcript).split()
            support = (self._pending_cross_source
                       if decision == 'WORD_CROSS_SURAH_DELAYED_EVIDENCE' and self._pending_cross_source
                       else self._source)
            observation = self.ledger.observe(words, support)
            self.ledger.record(key, db[key][0], observation, allowed=set(ev['matched']))
            selected = deepcopy(ev)
            initial = self._locking_key == key
            if self._locking_key == key:
                prefix = self.ledger.prefix_for_lock(key, db[key][0], selected['matched'], self._source)
                if prefix:
                    selected['matched'].update(prefix)
                    self._log('CURSOR_SEEDED_FROM_CONFIRMED_LOCATION', location=list(key),
                        historical_prefix=sorted(prefix), acoustic_votes_added=0)
                self._locking_key = None
            # Narrow lexical spelling alias only AFTER location confirmation.
            # No fuzzy edit distance, unknown-token deletion or location votes.
            variants = {}
            canonical = db[key][0]
            for j in range(1, len(canonical)-1):
                if canonical[j] != 'السموات' or j in selected['matched']:
                    continue
                triple = [canonical[j-1], 'السماوات', canonical[j+1]]
                matches = [i for i in range(len(words)-2) if words[i:i+3] == triple]
                if len(matches) == 1 and {j-1, j+1} <= selected['matched']:
                    variants[j] = matches[0]+1
                    selected['matched'].add(j)
                    self._log('ORTHOGRAPHIC_SUPPORT', position=[*key, j],
                        asr_token='السماوات', canonical_token='السموات')
            self.ledger.record(key, canonical, observation, variants=variants, allowed=set(variants))
            self._emit_step = dict(key=key, initial=initial,
                prior_pending=set(self.pending_observed.get(key, set())), current_matched=set(ev['matched']),
                longest=ev.get('longest',0), unique=ev.get('unique',False))
            try:
                messages = super()._emit(key, selected, original_transcript, decision, evidence_transcript)
                # The first native emit may commit a genuine prefix before
                # reaching a gap. Re-evaluate that gap in this SAME query.
                # Native _emit still owns inference flags, cursor and ordering.
                floor=self.last_emitted_offset.get(key,-1)
                pending=self.pending_observed.get(key,set())
                rule=adaptive.rule(self,key,pending,floor,original_transcript if evidence_transcript is None else evidence_transcript)
                if rule:
                    self._adaptive_authorization=rule
                    try:
                        extra=super()._emit(key,dict(matched=set(),recovered=set()),original_transcript,decision,evidence_transcript)
                        if extra and messages:
                            messages=[self._message_for(key,messages[0]['matched_start_word'],extra[-1]['matched_end_word'],original_transcript,decision)]
                            self._log('SAME_UPDATE_CONTIGUOUS_GROUP',location=list(key),acoustic_votes_added=0)
                        else:messages+=extra
                    finally:self._adaptive_authorization=None
            finally:
                self._emit_step = None
            if not messages and self.pending_observed.get(key):
                self._log('CURSOR_HOLD', location=list(key), expected=self.last_emitted_offset.get(key, -1)+1,
                    pending=sorted(self.pending_observed[key]))
            return messages

        def _message_for(self, key, start, stop, full_transcription, decision):
            m = super()._message_for(key, start, stop, full_transcription, decision)
            sources = []
            historical = []
            variants = []
            current = 0
            inferred = set(m.get('context_inferred_word_indices', []))
            for j in range(start, stop):
                if j in inferred:
                    continue
                item = self.ledger.positions.get((*key, j))
                if not item:
                    continue  # Existing contextual-waw policy is not exact support.
                latest = item['latest']
                src = latest if latest['sequence_number'] == self._source['sequence_number'] else item['first']
                sources.append(deepcopy(src))
                if src['sequence_number'] == self._source['sequence_number']:
                    current += 1
                else:
                    historical.append(j)
                if src['matched_canonical_positions'][0]['support_kind'] != 'EXACT_NORMALIZED_ASR_TOKEN':
                    variants.append(j)
            m.update(evidence_records=sources, historically_recovered_word_indices=historical,
                orthographic_variant_word_indices=variants, current_recognized_word_count=current,
                counts_as_current_update_progress=bool(current), recognition_origin='INTEGRATED_POSITION_LEDGER',
                location_confirmation=deepcopy(self._source) if historical else None,
                acoustic_word_timestamps=None, independent_acoustic_verification=False,
                recitation_occurrence_id=self.occurrence_id)
            if variants:
                m['caption_basis'] = 'ASR_ORTHOGRAPHIC_VARIANT_WITH_EXACT_NEIGHBORS'
            self._log('EMIT', location=list(key), positions=list(range(start, stop)), historical=historical,
                inferred=sorted(inferred), variants=variants, current_supported=current)
            return m

        def _new_occurrence_candidate(self, hypothesis):
            """No automatic same-broadcast restart without independent authority.

            Neither disjoint windows nor a full Quran opening distinguish a
            real repeat from a fabricated ASR restart. The existing protocol
            supplies only an explicit broadcast/session reset, handled by
            reset(), not an in-session recitation occurrence authorization.
            A's accepted cross-surah decisions still run in super().process().
            """
            if self.surah is None or self._final_anchor is None:
                return None
            current = (self.surah, self.ayah)
            if (self.ayah != last_ayah[self.surah] or
                    self.last_emitted_offset.get(current, -1) != len(db[current][0])-1):
                return None
            self._log('RELOCATION_HOLD', reason='AUTOMATIC_COMPLETED_SURAH_RESTART_DISABLED',
                independent_restart_authority=None, existing_reset_required_for_same_surah_restart=True)
            return None

        def _recover_prior_observed(self, locked, messages):
            """Retain compatible earlier verses at the SAME confirmed transition.

            Whole-query exact segments only, at most three preceding ayahs.
            No generated intermediate verse, no post-emission backward patch.
            """
            keys = [(locked[0], a) for a in range(max(1, locked[1]-3), locked[1]) if (locked[0], a) in db]
            proposals = {}
            last_historical_key = None
            for obs in self.ledger.journal.values():
                if (len(obs.tokens) < 2 or obs.source['session_id'] != self._scope
                        or obs.source['audio_context_epoch'] != self._source['audio_context_epoch']
                        or obs.source['sequence_number'] >= self._source['sequence_number']):
                    continue
                hits = []
                for key in keys:
                    canonical = db[key][0]
                    for start in range(len(canonical)-len(obs.tokens)+1):
                        if tuple(canonical[start:start+len(obs.tokens)]) == obs.tokens:
                            hits.append((key, start))
                if len(hits) != 1:
                    continue
                key, start = hits[0]
                if last_historical_key is not None and key < last_historical_key:
                    self._log('HISTORY_HOLD', reason='REVERSED_PRELOCK_VERSE_ORDER')
                    return messages
                last_historical_key = key
                positions = set(range(start, start+len(obs.tokens)))
                self.ledger.record(key, db[key][0], obs, allowed=positions)
                proposals.setdefault(key, set()).update(positions)
            present = {(m['surah'], m['ayah'], j) for m in messages
                if m.get('surah') and m.get('safety') == 'SAFE_TO_DISPLAY'
                for j in range(m['matched_start_word'], m['matched_end_word'])}
            extra = []
            for key, positions in sorted(proposals.items()):
                pending = sorted(j for j in positions if (*key, j) not in present
                    and j not in self.confirmed.get(key, set())
                    and (*key, j) not in self._overlay_issued)
                while pending:
                    a = pending.pop(0)
                    b = a+1
                    while pending and pending[0] == b:
                        pending.pop(0)
                        b += 1
                    msg = self._message_for(key, a, b, self._source['hypothesis'], 'E_HISTORICAL_LOCATION_RECOVERY')
                    msg.update(counts_as_current_update_progress=False, current_recognized_word_count=0,
                        decision='INITIAL_RECORDED_EVIDENCE_RECOVERY', tracking_rule='E_HISTORICAL_LOCATION_RECOVERY',
                        historically_recovered_word_indices=list(range(a,b)), location_confirmation=deepcopy(self._source),
                        transcription=msg['evidence_records'][0]['hypothesis'],
                        caption_basis='EXACT_ASR_POSITIONS_FROM_PRELOCK_HISTORY')
                    extra.append(msg)
                    self.confirmed.setdefault(key, set()).update(range(a,b))
                    self._overlay_issued.update((*key,j) for j in range(a,b))
            if extra:
                self._log('EARLIER_VERSE_EVIDENCE_RECOVERED', positions=sum(m['matched_end_word']-m['matched_start_word'] for m in extra))
                # Interleave historical spans with accepted recoveries in Quran
                # order within this transition, preserving Basmala separately.
                quran = [m for m in messages if m.get('surah') and m.get('safety') == 'SAFE_TO_DISPLAY']
                other = [m for m in messages if m not in quran]
                messages = other+sorted(extra+quran, key=lambda m: (m['surah'],m['ayah'],m['matched_start_word']))
            return messages

        def process(self, hypothesis):
            if self._outer:
                return super().process(hypothesis)
            state = env['continuous_audio_context']
            if self._scope is not None and self._scope != state.session_id:
                self.reset()
                env['tracker'].reset()
            self._scope = state.session_id
            self.trace = []
            self._recovery_previous_source = deepcopy(self._source)
            self._source = self._source_record_E(hypothesis)
            before_location = self.surah
            # Pending relocation observes complete queries without ever using
            # revisions as independent confirmations. Exclude Basmala text.
            if self._final_anchor is not None:
                pending_words = norm(hypothesis).split()
                for spelling in ('بسم الله الرحمن الرحيم','بسم الله الرحمان الرحيم'):
                    if pending_words[:4] == norm(spelling).split():
                        pending_words = pending_words[4:]
                if pending_words:
                    self.ledger.observe(pending_words, self._source)
            self._new_occurrence_candidate(hypothesis)
            self._outer = True
            previous_cross_pending = self.pending_cross_surah
            try:
                messages = super().process(hypothesis)
                if (self.surah == before_location and
                        not any(m.get('surah') for m in messages)):
                    resumed = self._resume_pending_ayah(hypothesis)
                    if resumed:
                        messages += resumed + super().process(hypothesis)
            finally:
                self._outer = False
            if self.pending_cross_surah is not None and self.pending_cross_surah is not previous_cross_pending:
                self._pending_cross_source = deepcopy(self._source)
            if before_location is not None and self.surah is not None and self.surah != before_location:
                self.occurrence_id += 1
                for m in messages:
                    m['recitation_occurrence_id'] = self.occurrence_id
                self._log('ACCEPTED_CROSS_SURAH_TRANSITION', previous_surah=before_location,
                    surah=self.surah, occurrence=self.occurrence_id,
                    authority='UNCHANGED_ACCEPTED_CROSS_SURAH_RULE')
            if before_location is None and self.surah is not None:
                messages = self._recover_prior_observed((self.surah, self.ayah), messages)
            if before_location is not None:
                self.ledger.observe(norm(hypothesis).split(), self._source)
            for m in messages:
                m.setdefault('recitation_occurrence_id', self.occurrence_id)
            key = (self.surah, self.ayah)
            if (self.surah is not None and self.ayah == last_ayah[self.surah]
                    and self.last_emitted_offset.get(key, -1) == len(db[key][0])-1
                    and any(m.get('surah') for m in messages)):
                self._final_anchor = deepcopy(self._source)
            return messages

    return IntegratedQuranTracker
