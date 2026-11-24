"""Session-bound Quran location, cursor provenance and contextual display.

No audio/model imports. Accepted tracking and exact canonical-span mechanisms
own location admission. The journal never votes, concatenates hypotheses or
timestamps words; earlier observed prefixes need later location confirmation.
Verified pause edges preserve comparable source coordinates across buffer epochs.
Contextual prefix display after standing recovery is separately authorized and
must not enter the journal as acoustic evidence.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from adaptive_recovery import AdaptiveSingleWordRecovery


def exact_canonical_span(words, db, index):
    """Return one exact distinctive span; never select among competing locations.

    Shared by relocation and posture confirmation: 4-64 contiguous normalized
    tokens must identify one position globally, including mid-ayah competitors.
    This read-only query establishes neither source freshness nor permission to
    publish, infer missing words or advance a prayer count; callers enforce those.
    """
    if not 4 <= len(words) <= 64 or len(index.get(words[0], ())) > 4096:
        return None
    hits = []
    for key in index.get(words[0], ()):
        if key not in db:
            return None
        canonical = db[key][0]
        for offset in range(len(canonical)-len(words)+1):
            if canonical[offset:offset+len(words)] == words:
                hits.append((*key, offset))
                if len(hits) > 1:
                    return None
    return hits[0] if len(hits) == 1 else None


def source_window_from(anchor, source):
    """Express a source window in the anchor's buffer clock, or fail closed.

    Sum discarded buffer lengths only along a complete verified-pause chain.
    The result is comparable window provenance, not acoustic word alignment.
    A transport reset has no such edge: session identity and increasing epochs
    alone cannot bridge it. Transport-gap reacquisition remains a separate path.
    """
    if not anchor or not source or anchor.get('session_id') != source.get('session_id'):
        return None
    fields = ('audio_context_epoch', 'inference_window_start_sample',
              'inference_window_end_sample', 'retained_source_length_samples')
    if any(type(row.get(k)) is not int for row in (anchor, source) for k in fields):
        return None
    if any(not 0 <= row['inference_window_start_sample'] < row['inference_window_end_sample'] <= row['retained_source_length_samples']
           for row in (anchor, source)):
        return None
    epoch = anchor['audio_context_epoch']; target = source['audio_context_epoch']
    if target < epoch:
        return None
    shift = 0
    edges = {e['from_epoch']: e for e in source.get('verified_pause_boundaries', ())}
    while epoch < target:
        edge = edges.get(epoch)
        if (not edge or type(edge.get('discarded_samples')) is not int
                or edge['discarded_samples'] <= 0 or edge.get('to_epoch') != epoch+1
                or (epoch == anchor['audio_context_epoch']
                    and edge['discarded_samples'] < anchor['retained_source_length_samples'])):
            return None
        shift += edge['discarded_samples']; epoch += 1
    return (shift+source['inference_window_start_sample'],
            shift+source['inference_window_end_sample'])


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
        removed=set(source.get('excluded_non_quran_token_indices',()))
        mapping=[i for i in range(len(original)) if i not in removed]
        matching=[original[i] for i in mapping]
        starts = [i for i in range(len(matching)-len(tokens)+1)
                  if matching[i:i+len(tokens)] == list(tokens)]
        authority = source.get('prayer_occurrence_authorization')
        if authority:
            starts = [i for i in starts if not tokens or mapping[i] >= authority['fresh_token_start']]
        indices = tuple(mapping[starts[0]:starts[0]+len(tokens)]) if len(starts) == 1 else (None,)*len(tokens)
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
    """Layer source-provenance and cursor safeguards onto the accepted tracker.

    env supplies canonical references and session-bound helper functions; the
    returned class retains those bindings. Ledger observations preserve evidence
    provenance rather than contributing independent location votes. Recovery and
    repetition decisions remain bounded to their current occurrence and source.
    """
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
            self.skipped_ayah_transitions = []
            self.gap_history = []
            self.repetition_history = []
            self._forward_candidate = None
            self._two_word_observed_scope = {}

        def begin_prayer_occurrence(self, hypothesis, primary, boundary, recovery_authorization=None):
            """Initialize an admitted recitation occurrence with exact location guards.

            Only occurrence-local cursor/evidence is retired. Audio, locator,
            session ownership, publication ordinals and prior publication IDs stay.
            A recovered posture does not establish a new rakah count. The optional
            internal recovery authorization permits checking a same-ayah display
            prefix later; it neither selects location nor opens ASR admission.
            """
            words = norm(hypothesis).split()
            opening = words
            basmala_only = False
            for spelling in ('بسم الله الرحمن الرحيم', 'بسم الله الرحمان الرحيم'):
                if words[:4] == norm(spelling).split():
                    opening = words[4:]
                    basmala_only = not opening
                    break
            # Basmala is a standalone display phrase, not a Quran-location prefix.
            # Preserve the full fresh query below for the existing phrase emitter.
            expected = self._expected_fatiha_reference(opening)
            if basmala_only:
                expected=self._expected_fatiha_reference(words)
            elif expected is not None and words[:4]==db[1,1][0] and self._credible_first(env['ayah_evidence'](words,(1,1))):
                expected=((1,1),True)
            exact_span = exact_canonical_span(opening, db, index)
            key = expected[0] if expected is not None else (self._exact_adjacent_path(opening)
                or (exact_span[:2] if exact_span is not None else None) or Core._find_first(self, opening))
            if key is None and not basmala_only:
                return False
            self.occurrence_id += 1
            self.surah, self.ayah = key if key is not None else (None,None)
            if key is None:
                # A fresh standalone Basmala authorizes no Quran location.
                env['tracker'].reset()
            for field in ('confirmed', 'last_emitted_offset', 'pending_observed',
                          'contextual_waw_recovered', 'contextual_gap_recovered',
                          'phrase_acoustic_anchor', '_two_word_observed_scope'):
                setattr(self, field, {})
            self.last_full_ayah = None
            self.pending_cross_surah = None
            self.ledger = EvidenceLedger()
            self._final_anchor = None
            self._pending_cross_source = None
            self._forward_candidate = None
            self._recovery_previous_source = None
            self._source = None
            self._adaptive_authorization = None
            self.skipped_ayah_transitions = []
            self._initial_records = {}
            self._location_hint = None
            self._overlay_issued = set()
            original = norm(primary).split()
            self._prayer_primary_source = dict(primary=primary,
                fresh_token_start=len(original)-len(words),
                boundary_sample=boundary, occurrence_id=self.occurrence_id,
                canonical_span=exact_span,
                standing_recovery=deepcopy(recovery_authorization))
            self._log('PRAYER_RAKAH_OCCURRENCE', occurrence=self.occurrence_id,
                      authority='VERIFIED_NEXT_RAKAH_AND_FRESH_PRIMARY_ASR')
            return True

        def _log(self, event, **details):
            self.trace.append(dict(event=event, **details))

        def _source_record_E(self, hypothesis):
            excluded=self.__dict__.pop('_ameen_excluded',())
            original=self.__dict__.pop('_ameen_original',None)
            if original is not None:hypothesis=original
            authority = self.__dict__.pop('_prayer_primary_source', None)
            if authority:
                hypothesis = authority['primary']
                if original is not None and excluded:
                    raw_words=norm(hypothesis).split();part=norm(original).split()
                    starts=[i for i in range(len(raw_words)-len(part)+1) if raw_words[i:i+len(part)]==part]
                    excluded=[starts[0]+i for i in excluded] if len(starts)==1 else ()
            state = env['continuous_audio_context']
            support = self._request_recognition_source or dict(source_kind='STATE_WINDOW_METADATA',
                inference_window_start_sample=state.inference_window_start_sample,
                inference_window_length_samples=state.inference_window_length_samples)
            return dict(hypothesis=str(hypothesis), original_normalized_tokens=norm(hypothesis).split(),
                session_id=getattr(state, 'session_id', None), sequence_number=state.next_sequence-1,
                audio_context_epoch=state.context_epoch, **support,
                verified_pause_boundaries=deepcopy(getattr(state, 'verified_pause_boundaries', ())),
                inference_window_end_sample=support['inference_window_start_sample']+support['inference_window_length_samples'],
                retained_source_length_samples=len(state.samples),
                available_source_fingerprint=deepcopy(getattr(state, 'diagnostic_source_fingerprint', None)),
                hypothesis_sha256=sha256(str(hypothesis).encode('utf-8')).hexdigest(),
                token_coordinates='NORMALIZED_TEXT_TOKENS_NOT_AUDIO_TIMESTAMPS',
                acoustic_word_timestamps=None, independent_acoustic_verification=False,
                **({'excluded_non_quran_token_indices':list(excluded)} if excluded else {}),
                **({'prayer_occurrence_authorization': authority} if authority else {}))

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

        def _exact_adjacent_path(self, words, expected_surah=None):
            # A complete, unique multi-ayah query can retain its TRUE beginning
            # instead of locking only the highest-scoring later ayah.
            if len(words)<6:return None
            hits=[]
            keys=([(expected_surah,a) for a in range(1,last_ayah[expected_surah]+1)]
                  if expected_surah is not None else index.get(words[0],()))
            for key in keys:
                if key not in db or db[key][0][0]!=words[0]:continue
                flat=[];count=0
                for a in range(key[1],key[1]+4):
                    if (key[0],a) not in db:break
                    flat+=db[key[0],a][0];count+=1
                    if len(flat)>=len(words):break
                if flat==words and count>=2:hits.append(key)
            return hits[0] if len(hits)==1 else None

        def _reliable_expected_fatiha(self):
            session=env.get('recognition_session');p=getattr(session,'prayer',None)
            return bool(p is not None and p.machine.quran_allowed() and
                p.recitation_phase=='EXPECTING_FATIHA' and
                p.standing_confidence=='SUPPORTED' and p.rakah_confidence=='SUPPORTED' and
                p.expected_recitation()!='UNKNOWN')

        def _expected_fatiha_reference(self, words):
            """Same initial acoustic/text gates, restricted to the expected surah.

            None means conflicting/non-Fatiha evidence uses the existing locator.
            (None, True) means compatible but insufficient evidence: hold.
            Neither outcome creates confirmation or recovered words.
            """
            if not words or not self._reliable_expected_fatiha():return None
            # Do not force an embedded Fatiha-like substring out of a clearly
            # different recitation/prose hypothesis. Only an ordered compatible
            # query uses this reference; conflicting tokens retain A's fallback.
            flat=[w for a in range(1,8) for w in db[1,a][0]]
            if sum(b.size for b in SequenceMatcher(None,words,flat,autojunk=False).get_matching_blocks())!=len(words):
                return None
            adjacent=self._exact_adjacent_path(words,expected_surah=1)
            if adjacent is not None:return adjacent,True
            candidates=[];longest=0
            for a in range(1,8):
                key=(1,a);ev=env['ayah_evidence'](words,key)
                if not ev:continue
                longest=max(longest,ev['longest'])
                if self._credible_first(ev):
                    candidates.append((ev['longest']*5+ev['count']+(2 if ev['unique'] else 0),key))
            if longest<2:
                if len(words)==1 and any(words[0] in db[1,a][0] for a in range(1,8)):
                    return None,True
                return None
            candidates.sort(reverse=True)
            key=(candidates[0][1] if candidates and
                (len(candidates)==1 or candidates[0][0]!=candidates[1][0]) else None)
            return key,True

        def _expected_fatiha_basmala(self, words):
            fresh=(getattr(self,'_source',None) or {}).get('prayer_occurrence_authorization')
            if (self.surah is not None and not (self.surah==1 and fresh)) or not self._reliable_expected_fatiha():return False
            basmala=db[1,1][0]
            if words[:len(basmala)]!=basmala:return False
            tail=words[len(basmala):]
            # An explicit different-surah continuation is a conflict, not
            # authority to force the preceding Basmala into Fatiha 1:1.
            return not tail or self._expected_fatiha_reference(tail) is not None

        def _schedule_scope(self):
            session=env.get('recognition_session');p=getattr(session,'prayer',None)
            state=env['continuous_audio_context'];src=getattr(self,'_source',None) or {}
            if (p is None or not p.machine.quran_allowed() or p.rakah_confidence!='SUPPORTED'
                    or p.standing_confidence!='SUPPORTED'
                    or p.recitation_phase not in ('AFTER_FATIHA','SUBSEQUENT_RECITATION')
                    or src.get('session_id')!=state.session_id
                    or src.get('audio_context_epoch')!=state.context_epoch
                    or src.get('sequence_number')!=state.next_sequence-1
                    or src.get('source_kind')!='PRIMARY_ASR'):
                return None
            if not 0<=p.machine.group_index<len(p.context.groups):return None
            group=p.machine.group
            if not 1<=p.machine.rakah<=group.count:return None
            return (state.session_id,state.context_epoch,p.recitation_generation,
                    group.identity,p.machine.rakah,p.recitation_phase)

        def _scheduled_exact_location(self, words, path):
            # A real first search, not a score bonus or a source of Quran words.
            # Full exact >=4-token uniqueness is the existing wide-location proof.
            scope=self._schedule_scope()
            if scope is None or scope!=getattr(self,'_scheduled_query_scope',None):return None
            p=env['recognition_session'].prayer
            readings=p.context.scheduled_readings(scope[3],scope[4])
            if not readings:return None
            self._log('SCHEDULED_SEARCH',path=path,scope=list(scope),
                readings=[dict(recitation_id=r.recitation_id,surah=r.surah_id,
                    start_ayah=r.start_ayah,end_ayah=r.end_ayah,order=r.order) for r in readings])
            if not words or len(words)>64 or not adaptive.fresh_update(self):
                self._log('SCHEDULED_UNCONFIRMED',reason='EXACT_QUERY_OR_FRESHNESS_REQUIRED')
                return None
            first_positions=index.get(words[0],())
            if len(first_positions)>4096:return None
            matches=[];seen=set()
            for reading in readings:
                for key in sorted(first_positions):
                    if key in seen or key[0]!=reading.surah_id or not reading.start_ayah<=key[1]<=reading.end_ayah:continue
                    seen.add(key)
                    for j in range(len(db[key][0])-len(words)+1):
                        if db[key][0][j:j+len(words)]==words:matches.append((*key,j))
            if len(matches)!=1:
                self._log('SCHEDULED_UNCONFIRMED',reason='NO_SINGLE_EXACT_PLANNED_LOCATION')
                return None
            if ((path=='INITIAL_LOCATION' and not self._credible_first(env['ayah_evidence'](words,matches[0][:2])))
                    or (path!='INITIAL_LOCATION' and len(words)<4)):
                self._log('SCHEDULED_UNCONFIRMED',reason='EXISTING_LOCATION_CONFIRMATION_REQUIRED')
                return None
            # Checking canonical competitors is an ambiguity safeguard, not a
            # fallback ranking pass. A schedule cannot resolve repeated speech.
            competitors=[(s,a,j) for s,a in first_positions if (s,a) in db
                for j in range(len(db[s,a][0])-len(words)+1) if db[s,a][0][j:j+len(words)]==words]
            if competitors!=matches:
                self._log('SCHEDULED_UNCONFIRMED',reason='GLOBAL_EXACT_AMBIGUITY')
                return None
            self._log('SCHEDULED_EXACT_CANDIDATE',path=path,location=list(matches[0]))
            return matches[0]

        def _find_first(self, words):
            self.ledger.observe(words, self._source)
            expected=self._expected_fatiha_reference(words)
            if expected is not None:
                first=expected[0]
                self.location_candidates=[]
                self._log('EXPECTED_FATIHA_REFERENCE',location=list(first) if first else None,
                    authority='SUPPORTED_PRAYER_PHASE_PLUS_EXISTING_WORD_MATCH_GATES',global_search=False)
            else:
                planned=self._scheduled_exact_location(words,'INITIAL_LOCATION')
                if planned is not None:
                    first=planned[:2]
                    self.location_candidates=[]
                    self._log('SCHEDULED_CONFIRMED',path='INITIAL_LOCATION',location=list(first))
                else:
                    self._log('GLOBAL_SEARCH',path='INITIAL_LOCATION')
                    self._observe_candidates(words)
                    first = self._exact_adjacent_path(words) or super()._find_first(words)
            self._locking_key = first
            self._log('LOCATION_CONFIRMED' if first else 'LOCATION_HOLD',
                location=list(first) if first else None, candidates=self.location_candidates,
                journal_views=len(self.ledger.journal), independent_acoustic_votes=0,
                authority='UNCHANGED_ACCEPTED_CURRENT_QUERY_RULE')
            return first

        def _candidate_keys(self, words):
            # This is the actual global candidate-generation stage.
            self._log('GLOBAL_SEARCH',path='CANONICAL_TOKEN_INDEX')
            return super()._candidate_keys(words)

        def _allow_local(self, key, ev):
            if not super()._allow_local(key, ev):
                return False
            # A shared PARTIAL opening cannot establish which following ayah
            # was heard. In particular, "ومن شر" must not become an anchor in
            # 113:3 when the same query belongs to 113:2 or 113:4. Let the
            # existing forward resolver use the next distinguishing evidence.
            # A complete repeated ayah still uses the nearest forward slot.
            if (self.surah is not None and key==(self.surah,self.ayah+1)
                    and not self.confirmed.get(key)):
                matched=set(ev['matched']);n=max(matched,default=-1)+1
                canonical=db[key][0]
                if (0<n<len(canonical) and matched==set(range(n)) and
                        any(s==key[0] and a!=key[1] and
                            tokens[:n]==canonical[:n]
                            for (s,a),(tokens,_) in db.items())):
                    self._log('AMBIGUOUS_NEXT_AYAH_PREFIX_HOLD',location=list(key),
                        positions=sorted(matched),reason='SHARED_PARTIAL_OPENING_NOT_LOCATION_AUTHORITY')
                    return False
            return True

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
            # The unified authority below commits all authorized gaps together.
            return None





        def _emit(self, key, ev, original_transcript, decision, evidence_transcript=None):
            words = norm(original_transcript if evidence_transcript is None else evidence_transcript).split()
            support = (self._pending_cross_source
                       if decision == 'WORD_CROSS_SURAH_DELAYED_EVIDENCE' and self._pending_cross_source
                       else self._source)
            observation = self.ledger.observe(words, support)
            self.ledger.record(key, db[key][0], observation, allowed=set(ev['matched']))
            for j in set(ev['matched'])-set(ev.get('recovered',())):
                self._two_word_observed_scope[(*key,j)]=(support['session_id'],self.occurrence_id,support['audio_context_epoch'])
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
                # One authority; no native/adaptive/two-word competing decisions.
                floor=self.last_emitted_offset.get(key,-1)
                pending=self.pending_observed.get(key,set())
                future=sorted(j for j in pending if j>floor)
                if future and floor+1 not in pending:
                    start=future[0]
                    rules=adaptive.authorize(self,key,floor,key,start,pending)
                    if rules:
                        for rule in rules:
                            offsets=set(rule['missing_word_indices'])
                            self.contextual_gap_recovered.setdefault(key,set()).update(offsets)
                            self.pending_observed[key].update(offsets)
                            self.last_context_gap_candidates.append(rule)
                        extra=super()._emit(key,dict(matched=set(),recovered=set()),original_transcript,decision,evidence_transcript)
                        if extra and messages:
                            messages=[self._message_for(key,messages[0]['matched_start_word'],extra[-1]['matched_end_word'],original_transcript,decision)]
                        else:messages+=extra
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
            two_rules=[r for r in self.last_context_gap_candidates
                       if r.get('gap_kind')=='WITHIN_AYAH_TWO_WORDS' and (r['surah'],r['ayah'])==key
                       and r['missing_word_index'] in inferred]
            if two_rules:
                m.update(adaptive_context_recovery_rules=deepcopy(two_rules),
                         safety_reason='Two canonical words context-inferred from unique ordered exact anchors; not acoustically verified',
                         tracker_reason='Contiguous canonical publication with two explicitly inferred words')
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

        def _recover_final_word_at_boundary(self, next_key, next_ev, transcript):
            return self._resume_forward_evidence(transcript)

        def _record_observed_next_prefix(self, current, floor, key, start, prior):
            """Carry exact ASR tokens adjacent to an already confirmed ayah end.

            A later distinct anchor selects the next ayah. Never infer a missing
            canonical word, search another verse, or count rolling views as votes.
            """
            if (key != (current[0], current[1]+1) or start <= 0
                    or floor != len(db[current][0])-1
                    or self.confirmed.get(current,set()) != set(range(len(db[current][0])))
                    or self._two_word_observed_scope.get((*current,floor)) !=
                       (self._source['session_id'],self.occurrence_id,self._source['audio_context_epoch'])):
                return set()
            point = adaptive.point(prior,current,floor)
            raw = prior.get('original_normalized_tokens',[])
            i = point.get('original_normalized_token_index') if point else None
            if (not isinstance(i,int) or i < 0 or i >= len(raw)
                    or raw != norm(prior.get('hypothesis','')).split()
                    or sha256(prior.get('hypothesis','').encode('utf-8')).hexdigest() != prior.get('hypothesis_sha256')
                    or raw[i] != db[current][0][floor]
                    or raw[i+1:i+1+start] != db[key][0][:start]):
                return set()
            fresh = prior.get('prayer_occurrence_authorization',{}).get('fresh_token_start',0)
            if i < fresh:
                return set()
            for j in range(start):
                proof = deepcopy(prior)
                proof.update(matching_tokens=raw[i+1:i+1+start],
                    original_normalized_token_indices=list(range(i+1,i+1+start)),
                    matched_canonical_positions=[dict(surah=key[0],ayah=key[1],canonical_word_index=j,
                        canonical_token=db[key][0][j],transcript_token=raw[i+1+j],matching_token_index=j,
                        original_normalized_token_index=i+1+j,support_kind='EXACT_NORMALIZED_ASR_TOKEN')])
                self.ledger.positions[(*key,j)] = dict(first=proof,latest=proof)
            self._log('OBSERVED_NEXT_PREFIX_RETAINED',location=list(key),positions=list(range(start)),
                source_sequence=prior['sequence_number'],acoustic_votes_added=0)
            return set(range(start))

        def _resume_forward_evidence(self, hypothesis):
            """Bounded exact-position resync using the existing source ledger.

            Existing contextual gates can admit a distinctive partial query,
            including a qualifying single token. Ambiguous consecutive evidence
            may constrain an adjacent span, but repeats never vote. A complete
            verified-pause chain can bridge local buffer epochs without forgetting
            the last canonical position. Relocation does not claim missing words
            were heard; optional ordinary compensation has its own bounded gate.
            """
            if self.surah is None or not adaptive.fresh_update(self):
                return []
            current = (self.surah, self.ayah)
            floor = self.last_emitted_offset.get(current, -1)
            source = self._source
            if self._transport_recovery_source():
                recovered=self._reacquire_transport_target(hypothesis)
                if recovered:return recovered
            words = norm(hypothesis).split()
            if floor < 0 or not words or source['session_id'] != self._scope:
                return []
            left = self.ledger.positions.get((*current, floor))
            if not left or not adaptive.exact(left['latest'], current, floor):
                return []
            prior = left['latest']
            window = source_window_from(prior, source)
            if (prior['session_id'] != source['session_id']
                    or window is None
                    or prior['sequence_number'] >= source['sequence_number']
                    or prior['inference_window_end_sample'] >= window[1]
                    or window[0] < prior['inference_window_start_sample']):
                return []
            if any(obs.tokens == tuple(words)
                    and obs.source['session_id'] == source['session_id']
                    and obs.source['audio_context_epoch'] == source['audio_context_epoch']
                    and obs.source['sequence_number'] < source['sequence_number']
                    for obs in self.ledger.journal.values()):
                return []
            # The established Surah bounds location; gap length never delays an
            # otherwise exact unambiguous forward position.
            def forward_window():
                positions = []
                for a in range(self.ayah, last_ayah[self.surah]+1):
                    key = (self.surah, a)
                    if key not in db:
                        break
                    first = floor + 1 if key == current else 0
                    positions.extend((*key, j) for j in range(first, len(db[key][0])))
                return set(positions)
            def locations(tokens):
                matches = []
                for s,a in index.get(tokens[0], ()):
                    entry = db.get((s,a))
                    if entry is None:
                        # Unknown index keys remain ambiguity, never crash or
                        # become an authorized canonical cursor position.
                        matches.append((s,a,None))
                        continue
                    canonical = entry[0]
                    matches.extend((s,a,j) for j in range(len(canonical)-len(tokens)+1)
                        if canonical[j:j+len(tokens)] == tokens)
                return matches
            def choose(hits, all_hits, tokens):
                if len(all_hits) == 1 and len(hits) == 1:
                    return hits[0]
                same_surah = [p for p in all_hits if p[0] == self.surah]
                # A generic token is not distinctive merely because a window
                # excludes its competing occurrences. Reuse the locator's
                # existing informative-token gate; do not introduce a fuzzy vote.
                if (len(original_words) != 1 or len(tokens) != 1
                        or len(hits) != 1 or same_surah != hits):
                    return None
                older = self.ledger.positions.get((*current, floor - 1))
                if (floor < 1 or not older or not adaptive.exact(older['latest'], current, floor - 1)
                        or floor in self.contextual_gap_recovered.get(current, set())
                        or floor - 1 in self.contextual_gap_recovered.get(current, set())):
                    return None
                proof = older['latest']
                if (proof['session_id'] != source['session_id']
                        or proof['audio_context_epoch'] != source['audio_context_epoch']
                        or proof['sequence_number'] >= source['sequence_number']):
                    return None
                informative = env['get_informative_exact_tokens'](tokens[0],
                    dict(plain_text=' '.join(db[hits[0][:2]][0])))
                return hits[0] if informative else None
            original_words = words
            def scan(allowed):
                for offset in range(len(original_words)):
                    suffix = original_words[offset:]
                    all_matches = locations(suffix)
                    matches = [p for p in all_matches if p in allowed
                        and (*p[:2], p[2] + len(suffix) - 1) in allowed]
                    if matches:
                        return offset, suffix, all_matches, matches
                return 0, original_words, [], []
            adjacent=(db[current][0][floor+1:floor+1+len(words)]==words)
            if adjacent:
                # This is the known NEXT cursor slot, not a position jump.
                # Repeated words elsewhere in the ayah must not steal its match.
                raw_start=0;selected=(*current,floor+1);hits=[selected];all_hits=hits
            else:
                raw_start, words, all_hits, hits = scan(forward_window())
                selected = choose(hits, all_hits, words)
            if not hits:
                return []
            # Additional observations constrain location, never synthesize ASR
            # text. Only the CURRENT span will be published. An adjacent exact
            # pair must itself be globally unambiguous; no frequency voting.
            if selected is None:
                previous = self._forward_candidate
                viable = []
                if (previous and previous['scope'] == (self._scope, self.occurrence_id,
                        source['audio_context_epoch'])
                        and previous['frontier'] == (*current, floor)
                        and previous['source']['sequence_number'] < source['sequence_number']
                        and previous['source']['inference_window_end_sample'] < source['inference_window_end_sample']
                        and source['inference_window_start_sample'] >= previous['source']['inference_window_end_sample']
                        and previous['words'] != words):
                    combined = previous['words'] + words
                    combined_hits = locations(combined)
                    for p in hits:
                        preceding = (*p[:2], p[2] - len(previous['words']))
                        if preceding in previous['hits'] and combined_hits == [preceding]:
                            viable.append(p)
                if len(viable) == 1:
                    selected = viable[0]
                else:
                    self._forward_candidate = dict(scope=(self._scope,self.occurrence_id,
                        source['audio_context_epoch']), frontier=(*current,floor),
                        words=words, hits=hits, source=deepcopy(source))
                    self._log('FORWARD_SYNC_UNCERTAIN', candidate_positions=hits,
                        reason='AMBIGUOUS_EXACT_QUERY_NO_INDEPENDENT_LOCATION')
                    return []
            key = selected[:2]
            start = selected[2]
            stop = start + len(words)
            if not self._is_fresh_acoustic_evidence(key):
                return []
            # Never reuse a span observed in an older rolling hypothesis as new
            # forward authority, even if its current query is shorter.
            if any(obs.source['session_id'] == source['session_id']
                    and obs.source['audio_context_epoch'] == source['audio_context_epoch']
                    and obs.source['sequence_number'] < source['sequence_number']
                    and any(list(obs.tokens[i:i+len(words)]) == words
                        for i in range(len(obs.tokens)-len(words)+1))
                    for obs in self.ledger.journal.values()):
                return []
            if all((*key,j) in self.ledger.positions
                    and self.ledger.positions[(*key,j)]['first']['sequence_number'] < source['sequence_number']
                    for j in range(start,stop)):
                return []
            # Do not call actually transcribed contiguous words "inferred".
            # Let the unchanged native emitter consume its exact current/next
            # ayah evidence before using canonical compensation for omissions.
            if key[1]<=current[1]+1:
                path=[(*current,j) for j in range(floor+1,len(db[current][0]))]
                if key==current:path=[(*key,j) for j in range(floor+1,start)]
                else:path += [(*key,j) for j in range(start)]
                tokens=[db[p[:2]][0][p[2]] for p in path]
                if tokens and raw_start>=len(tokens) and original_words[raw_start-len(tokens):raw_start]==tokens:
                    evidence={k:env['ayah_evidence'](original_words,k) for k in {current,key}}
                    if (all(evidence[p[:2]] and p[2] in evidence[p[:2]]['matched'] for p in path)
                            and all(self._allow_local(k,ev) for k,ev in evidence.items())):
                        return []
            # Keep the distinction between display frontier and observed words.
            # No fake contiguous prefix is inserted into pending/confirmed.
            gaps = []
            for a in range(current[1], key[1] + 1):
                gap_key = (self.surah, a)
                end = start if gap_key == key else len(db[gap_key][0])
                first = floor+1 if gap_key==current else 0
                missing = [j for j in range(first,end)
                    if j not in self.confirmed.get(gap_key, set())]
                if missing:
                    gaps.append(dict(surah=gap_key[0],ayah=a,ayahComplete=False,
                        missingWordIndices=missing,canonicalWordCount=len(db[gap_key][0]),
                        observedInAsr=False,contextInferred=False))
            if not gaps and not adjacent:
                return []
            observation = self.ledger.observe(words, source)
            # Record exact token coordinates explicitly: SequenceMatcher alone
            # could choose another occurrence of a repeated word in this ayah.
            for j in range(start, stop):
                proof = deepcopy(source)
                i = j - start
                proof.update(matching_tokens=words,
                    original_normalized_token_indices=list(range(raw_start, raw_start + len(words))),
                    matched_canonical_positions=[dict(surah=key[0],ayah=key[1],
                        canonical_word_index=j,canonical_token=db[key][0][j],
                        transcript_token=words[i],matching_token_index=i,
                        original_normalized_token_index=raw_start+i,support_kind='EXACT_NORMALIZED_ASR_TOKEN')])
                self.ledger.positions[(*key,j)] = dict(first=proof,latest=proof)
                self._two_word_observed_scope[(*key,j)]=(source['session_id'],self.occurrence_id,source['audio_context_epoch'])
            prefix = self._record_observed_next_prefix(current,floor,key,start,prior)
            if prefix:
                self.confirmed.setdefault(key,set()).update(prefix)
                start = 0
                for gap in gaps:
                    if (gap['surah'],gap['ayah']) == key:
                        gap['missingWordIndices'] = [j for j in gap['missingWordIndices'] if j not in prefix]
                gaps = [gap for gap in gaps if gap['missingWordIndices']]
            recovered=[]
            if gaps:
                rules=adaptive.authorize(self,current,floor,key,selected[2],set(range(selected[2],stop)),forward_confirmed=True)
                if not rules:
                    self.gap_history.append(dict(gaps=deepcopy(gaps),confirmedLocation=[*key,start],
                        source=deepcopy(source),reason='CURRENT_POSITION_REACQUIRED_WITH_UNRESOLVED_HISTORY'))
                    self.gap_history=self.gap_history[-128:]
                    self._log('CURRENT_POSITION_REACQUIRED',gaps=gaps,position=[*key,start],
                        compensation=False,historical_gap_is_current_uncertainty=False)
                else:
                    # At most the configured ceiling, immediately adjacent to
                    # current evidence: no historical replay queue or ayah fill.
                    for rule in rules:
                        rk=(rule['surah'],rule['ayah']); offsets=set(rule['missing_word_indices'])
                        self.contextual_gap_recovered.setdefault(rk,set()).update(offsets)
                        self.confirmed.setdefault(rk,set()).update(offsets)
                        self.last_context_gap_candidates.append(rule)
                        if rk != key:
                            recovered.append(self._message_for(rk,min(offsets),max(offsets)+1,hypothesis,'UNIFIED_CONTEXT_RECOVERY'))
                            self.last_emitted_offset[rk]=max(offsets)
                    if key in [(r['surah'],r['ayah']) for r in rules]:
                        start=min([start]+[j for r in rules if (r['surah'],r['ayah'])==key for j in r['missing_word_indices']])
                    gaps=[]
            self.confirmed.setdefault(key,set()).update(range(start,stop))
            self.pending_observed.setdefault(key,set()).difference_update(range(start,stop))
            self.last_emitted_offset[key] = stop - 1
            self.surah, self.ayah = key
            self.phrase_acoustic_anchor[self._phrase_identity(key)] = (
                key,source['audio_context_epoch'],source['inference_window_end_sample'])
            if self.confirmed[key] == set(range(len(db[key][0]))):
                self.last_full_ayah = key
            tracker = env['tracker']
            tracker.last_surah,tracker.last_ayah = key
            tracker.last_word_end_index = stop
            tracker.last_display_text = ' '.join(db[key][1][start:stop])
            message = self._message_for(key,start,stop,hypothesis,'WORD_PROGRESS' if adjacent else 'WORD_FORWARD_EVIDENCE_RESYNC')
            message.update(safety_reason='Exact observed span; skipped positions remain unconfirmed',
                tracker_reason='Bounded source-backed resynchronization; no gap words emitted')
            if prefix:
                message.update(safety_reason='Current exact span plus earlier ASR-observed adjacent prefix',
                    tracker_reason='Bounded resynchronization retained exact prior token provenance; no inferred words')
            if message.get('context_inferred_word_indices'):
                message.update(safety_reason='Unique bounded context recovery; inferred words are not acoustically verified',
                    tracker_reason='Unified recovery committed ordered positions before forward publication')
            message['unobservedQuranGaps'] = gaps
            if key != current and gaps and (gaps[0]['surah'],gaps[0]['ayah']) == current:
                message['previousAyahIncomplete'] = deepcopy(gaps[0])
            self._current_progress_messages = [message]
            self._forward_candidate = None
            self._log('FORWARD_EVIDENCE_RESYNCHRONIZED',location=list(key),
                positions=list(range(start,stop)),unobserved_gaps=gaps,
                recognition_source=deepcopy(source),missing_words_emitted=bool(message.get('context_inferred_word_indices') or recovered))
            return recovered+[message]

        def _record_repeat(self, hypothesis):
            key=(self.surah,self.ayah);source=self._source
            if key not in db:return
            anchor=self.phrase_acoustic_anchor.get(self._phrase_identity(key))
            words=norm(hypothesis).split();floor=self.last_emitted_offset.get(key,-1)
            if (not words or not anchor or source['audio_context_epoch']!=anchor[1]
                    or source['inference_window_start_sample']<anchor[2]):return
            hits=[j for j in range(max(0,floor-len(words)+2)) if db[key][0][j:j+len(words)]==words]
            if len(hits)!=1:return
            identity=(source['audio_context_epoch'],source['inference_window_start_sample'],source['inference_window_end_sample'],tuple(words))
            if any(r['identity']==identity for r in self.repetition_history):return
            self.repetition_history.append(dict(identity=identity,location=list(key),wordStart=hits[0],wordEnd=hits[0]+len(words),
                classification='EXACT_NEW_AUDIO_REPEAT' if len(words)>=2 else 'CONTEXTUAL_WORD_REPEAT_CANDIDATE',source=deepcopy(source)))
            self.repetition_history=self.repetition_history[-128:]
            self._log('NEW_AUDIO_REPETITION_RECORDED',location=list(key),words=len(words),cursor_advanced=False)

        def _repeat_current_ayah(self, hypothesis):
            key=(self.surah,self.ayah);source=self._source
            if key not in db or not adaptive.fresh_update(self):return []
            words=norm(hypothesis).split();canonical=db[key][0]
            anchor=self.phrase_acoustic_anchor.get(self._phrase_identity(key))
            if (len(words)<4 or words!=canonical or self.confirmed.get(key)!=set(range(len(canonical)))
                    or self.contextual_gap_recovered.get(key) or not anchor
                    or source['audio_context_epoch']!=anchor[1] or source['inference_window_start_sample']<anchor[2]):return []
            hits=[(s,a,j) for s,a in index.get(words[0],()) if (s,a) in db
                for j in range(len(db[s,a][0])-len(words)+1) if db[s,a][0][j:j+len(words)]==words]
            if hits!=[(*key,0)]:return []
            # New source occurrence, not a backward patch to an old display.
            self.occurrence_id+=1
            for field in ('confirmed','pending_observed','last_emitted_offset','contextual_gap_recovered','contextual_waw_recovered'):
                getattr(self,field).pop(key,None)
            self._overlay_issued={p for p in self._overlay_issued if p[:2]!=key}
            messages=self._emit(key,env['ayah_evidence'](words,key),hypothesis,'EXACT_DISJOINT_AYAH_REPETITION')
            self._current_progress_messages=messages
            return messages

        def _advance_over_unobserved_ayah(self, hypothesis):
            """One wholly unobserved ayah, never a completion/backfill rule.

            The current ayah must be completely ASR-backed. A fresh original
            query must contain the complete, globally unambiguous later ayah,
            alone or after an exact >=2-word tail of the current ayah. Short,
            partial, reordered or unrelated-prefix queries cannot authorize it.
            """
            if self.surah is None or not adaptive.fresh_update(self):
                return []
            if self._transport_recovery_source():
                recovered=self._reacquire_transport_target(hypothesis)
                if recovered:return recovered
            current = (self.surah,self.ayah)
            skipped = (self.surah,self.ayah+1)
            target = (self.surah,self.ayah+2)
            if any(k not in db for k in (current,skipped,target)):
                return []
            if (self.last_emitted_offset.get(current,-1) != len(db[current][0])-1
                    or self.contextual_gap_recovered.get(current)
                    or self.contextual_waw_recovered.get(current)):
                return []
            # Retained or partially displayed intervening text is a barrier.
            if (self.confirmed.get(skipped) or self.pending_observed.get(skipped)
                    or self.last_emitted_offset.get(skipped,-1) >= 0
                    or self.contextual_gap_recovered.get(skipped)
                    or any(pos[:2] == skipped for pos in self.ledger.positions)):
                return []
            source = self._source
            anchor = self.phrase_acoustic_anchor.get(self._phrase_identity(current))
            left = self.ledger.positions.get((*current,len(db[current][0])-1))
            if (not anchor or anchor[0] != current
                    or anchor[1] != source['audio_context_epoch']
                    or source['inference_window_end_sample'] <= anchor[2]
                    or not left):
                return []
            prior = left['latest']
            if (prior['session_id'] != source['session_id']
                    or prior['audio_context_epoch'] != source['audio_context_epoch']
                    or prior['sequence_number'] >= source['sequence_number']
                    or prior['inference_window_end_sample'] >= source['inference_window_end_sample']
                    or not adaptive.exact(prior,current,len(db[current][0])-1)):
                return []
            canonical = db[target][0]
            if len(canonical) < 4:
                return []
            words = norm(hypothesis).split()
            if words != canonical:
                prefix = words[:-len(canonical)] if len(words)>len(canonical) else []
                if (len(prefix)<2 or prefix != db[current][0][-len(prefix):]
                        or words[-len(canonical):] != canonical):
                    return []
            hits = [(s,a,j) for s,a in index.get(canonical[0],())
                    for j in range(len(db[(s,a)][0])-len(canonical)+1)
                    if db[(s,a)][0][j:j+len(canonical)] == canonical]
            if hits != [(*target,0)] or not self._is_fresh_acoustic_evidence(target):
                return []
            observation = self.ledger.observe(canonical,source)
            if any(i is None for i in observation.original_indices):
                return []
            metadata = dict(from_location=list(current),to_location=list(target),
                skipped_ayahs=[dict(surah=skipped[0],ayah=skipped[1],status='UNOBSERVED_SKIPPED',
                    observed_in_asr=False,context_inferred=False,recognized_word_count=0)],
                authority='FRESH_COMPLETE_UNAMBIGUOUS_SAME_SURAH_QUERY',
                recognition_source=deepcopy(source),recitation_occurrence_id=self.occurrence_id)
            messages = self._emit(target,env['ayah_evidence'](canonical,target),hypothesis,
                                  'WORD_SAME_SURAH_SKIPPED_AYAH_TRANSITION',
                                  evidence_transcript=' '.join(canonical))
            if not messages:
                return []
            self.ayah = target[1]
            self.skipped_ayah_transitions.append(deepcopy(metadata))
            for message in messages:
                message['same_surah_forward_transition'] = deepcopy(metadata)
            # InitialLockEvidenceRecovery saved its accounting view before
            # this fallback emitted anything. These are NEW observed target
            # positions, unlike historical reconciliation; include them in
            # that view without crediting any skipped canonical position.
            self._current_progress_messages = self._current_progress_messages + messages
            self._log('SAME_SURAH_UNOBSERVED_AYAH_SKIPPED',transition=metadata)
            return messages

        def _reconcile_cross_surah_history(self, locked, messages, anchor):
            """Exact complete ayahs only, AFTER the existing cross-surah decision.

            History never selects a location or claims independent acoustic votes.
            One original query may cover up to three adjacent complete ayahs.
            No partial completion, inferred words, merged ASR strings or earlier
            occurrence proofs are used. Recovered messages precede current ones.
            A one-word opening such as Ad-Duha may be retained as an observation,
            not an independent location vote. Cross-buffer ordering must be proven
            through verified pause edges before history can precede the new lock.
            """
            current = self._source
            anchor_window = source_window_from(anchor, current)
            if (anchor is None or anchor['session_id'] != current['session_id']
                    or anchor_window is None):
                return messages
            first = max(1, locked[1]-3)
            keys = [(locked[0], a) for a in range(first, locked[1])]
            if not keys or any(self.confirmed.get(k) or
                    any(p[:2] == k for p in self._overlay_issued) for k in keys):
                return messages  # Prior occurrence state is not fresh evidence.
            proposals = {}
            last_end = anchor['inference_window_end_sample']
            last_sequence = anchor['sequence_number']
            last_ayah = first-1
            for obs in self.ledger.journal.values():
                src = obs.source
                window = source_window_from(anchor, src)
                if (src['session_id'] != current['session_id']
                        or src['audio_context_epoch'] != current['audio_context_epoch']
                        or not anchor['sequence_number'] < src['sequence_number'] < current['sequence_number']
                        or window is None
                        or not anchor['inference_window_end_sample'] < window[1] < anchor_window[1]
                        or src['inference_window_start_sample'] < 0
                        or src['inference_window_start_sample'] >= src['inference_window_end_sample']
                        or any(i is None for i in obs.original_indices)):
                    continue
                # Uniqueness is checked against complete-ayah paths throughout
                # the Quran, not chosen by database order within the target.
                hits = []
                if not obs.tokens:
                    continue
                for start in index.get(obs.tokens[0], ()):
                    if db[start][0][0] != obs.tokens[0]:
                        continue
                    flat = []; path = []
                    for a in range(start[1], start[1]+3):
                        key = (start[0], a)
                        if key not in db:
                            break
                        flat.extend(db[key][0]); path.append(key)
                        if tuple(flat) == obs.tokens:
                            hits.append(tuple(path))
                        if len(flat) >= len(obs.tokens):
                            break
                if len(hits) != 1 or any(k not in keys for k in hits[0]):
                    continue
                path = hits[0]
                # Ordered overlapping revisions may extend/repeat the same span;
                # a backward ayah endpoint or non-fresh source invalidates this
                # transition's recovery transaction before anything is committed.
                if (path[-1][1] < last_ayah or src['sequence_number'] <= last_sequence
                        or window[1] <= last_end):
                    return messages
                last_ayah = path[-1][1]
                last_sequence = src['sequence_number']
                last_end = window[1]
                offset = 0
                for key in path:
                    for j, token in enumerate(db[key][0]):
                        i = offset+j
                        original_i = obs.original_indices[i]
                        if (original_i >= len(src['original_normalized_tokens'])
                                or src['original_normalized_tokens'][original_i] != token):
                            return messages
                        proof = deepcopy(src)
                        proof.update(matching_tokens=list(obs.tokens),
                                     original_normalized_token_indices=list(obs.original_indices),
                                     matched_canonical_positions=[dict(surah=key[0],ayah=key[1],
                                         canonical_word_index=j,canonical_token=token,transcript_token=token,
                                         matching_token_index=i,original_normalized_token_index=original_i,
                                         support_kind='EXACT_NORMALIZED_ASR_TOKEN')])
                        proposals.setdefault((*key,j), proof)
                    offset += len(db[key][0])
            extra = []
            for key in keys:
                positions = [(*key,j) for j in range(len(db[key][0]))]
                if not all(p in proposals for p in positions):
                    break  # Never synthesize a missing ayah or incomplete prefix.
                for pos in positions:
                    proof = proposals[pos]
                    self.ledger.positions[pos] = dict(first=proof,latest=proof)
                m = self._message_for(key,0,len(positions),current['hypothesis'],
                                      'E_CROSS_SURAH_HISTORICAL_RECOVERY')
                m.update(decision='INITIAL_RECORDED_EVIDENCE_RECOVERY',
                         tracking_rule='E_CROSS_SURAH_HISTORICAL_RECOVERY',
                         counts_as_current_update_progress=False,current_recognized_word_count=0,
                         historically_recovered_word_indices=list(range(len(positions))),
                         location_confirmation=deepcopy(current),
                         transcription=proposals[positions[0]]['hypothesis'],
                         caption_basis='EXACT_ASR_POSITIONS_FROM_PRELOCK_HISTORY')
                extra.append(m)
                self.confirmed.setdefault(key,set()).update(range(len(positions)))
                self._overlay_issued.update(positions)
            if not extra:
                return messages
            self._log('CROSS_SURAH_HISTORY_RECONCILED',surah=locked[0],
                      ayahs=[m['ayah'] for m in extra],acoustic_votes_added=0)
            quran = [m for m in messages if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
            other = [m for m in messages if m not in quran]
            return other+extra+quran

        def _exact_opening_transition(self, hypothesis, anchor):
            """One original query, 2–3 whole opening ayahs; no journal votes.

            Optional independent authority after the native policy holds. Require
            a completed prior surah and disjoint, monotonic source provenance.
            No inferred positions or spelling/gap recovery authorize this path.
            One-word first ayahs can qualify only as part of this stronger whole
            opening path. Verified pause edges connect buffer clocks; Basmalah
            is optional and cannot substitute for canonical path uniqueness.
            """
            if not env.get('ENABLE_EXACT_OPENING_TRANSITION', True) or anchor is None:
                return []
            source = self._source
            prior = (self.surah,self.ayah)
            if (prior not in db or self.ayah != last_ayah[self.surah]
                    or self.last_emitted_offset.get(prior,-1) != len(db[prior][0])-1
                    or self.contextual_gap_recovered.get(prior) or self.contextual_waw_recovered.get(prior)):
                return []
            required = ('session_id','audio_context_epoch','sequence_number',
                        'inference_window_start_sample','inference_window_end_sample',
                        'inference_window_length_samples','retained_source_length_samples')
            if not source or any(source.get(k) is None or anchor.get(k) is None for k in required):
                return []
            if any(type(record[k]) is not int for record in (source,anchor) for k in required[1:]):
                return []
            window = source_window_from(anchor, source)
            if (source.get('source_kind') not in ('PRIMARY_ASR','SYNTHETIC_TRANSCRIPT','OFFLINE_TEST')
                    or window is None
                    or source['sequence_number'] <= anchor['sequence_number']
                    or not 0 <= source['inference_window_start_sample'] < source['inference_window_end_sample'] <= source['retained_source_length_samples']
                    or source['inference_window_end_sample']-source['inference_window_start_sample'] != source['inference_window_length_samples']
                    or window[0] < anchor['inference_window_end_sample']
                    or source.get('hypothesis_sha256') != sha256(source['hypothesis'].encode('utf-8')).hexdigest()
                    or source.get('original_normalized_tokens') != norm(source['hypothesis']).split()
                    or any(type(i) is not int or i<0 or i>=len(source['original_normalized_tokens']) or source['original_normalized_tokens'][i]!='امين'
                        for i in source.get('excluded_non_quran_token_indices',()))
                    or [w for i,w in enumerate(source['original_normalized_tokens']) if i not in source.get('excluded_non_quran_token_indices',())] != norm(hypothesis).split()):
                return []
            previous = self._recovery_previous_source
            previous_window = source_window_from(previous, source) if previous else None
            if (previous and (previous_window is None
                    or previous['sequence_number'] >= source['sequence_number']
                    or previous['inference_window_end_sample'] >= previous_window[1]
                    or previous['inference_window_start_sample'] > previous_window[0])):
                return []
            original = source['original_normalized_tokens']; words = original[:]; prefix = 0
            for spelling in ('بسم الله الرحمن الرحيم','بسم الله الرحمان الرحيم'):
                if words[:4] == norm(spelling).split():
                    words=words[4:];prefix=4;break
            # Canonical short openings can contain fewer than six words.
            # The exact, globally unique 2–3 WHOLE-ayah proof below remains
            # authoritative; a fixed token floor must not veto that proof.
            if not words:
                return []
            # Global exact substring uniqueness, including mid-ayah competitors.
            hits=[]
            for start in index.get(words[0],()):
                for offset,token in enumerate(db[start][0]):
                    if token != words[0]:continue
                    flat=[];path=[]
                    for a in range(start[1],start[1]+len(words)):
                        key=(start[0],a)
                        if key not in db:break
                        flat+=db[key][0][offset if a==start[1] else 0:];path.append(key)
                        if len(flat)>=len(words):break
                    if flat[:len(words)]==words:
                        hits.append((start,offset,path,len(flat)==len(words)))
                        if len(hits)>1:return []
            if len(hits)!=1:return []
            first,offset,path,whole=hits[0]
            # Additional authority ONLY after completed Fatiha: one whole first
            # ayah plus >=2 exact words of ayah 2, >=5 words overall. The entire
            # original query must still have exactly one global occurrence.
            partial_count=len(words)-len(db[path[0]][0])
            session=env.get('recognition_session');prayer=getattr(session,'prayer',None)
            partial_opening=(not whole and prior==(1,7) and len(path)==2
                and prayer is not None and prayer.machine.quran_allowed()
                and not getattr(prayer,'transport_gap_pending',False)
                and len(words)>=5 and 2<=partial_count<len(db[path[1]][0]))
            if (first[0]==self.surah or first[1]!=1 or offset!=0 or not (whole or partial_opening)
                    or len(path) not in (2,3)):
                return []
            if any(self.confirmed.get(k) or self.pending_observed.get(k)
                   or self.contextual_gap_recovered.get(k) or self.contextual_waw_recovered.get(k)
                   or self.last_emitted_offset.get(k,-1)>=0
                   or any(p[:2]==k for p in self._overlay_issued)
                   or any(p[:2]==k for p in self.ledger.positions) for k in path):
                return []
            # Fully checked transaction: emit only exact canonical ASR positions.
            self.surah,self.ayah=path[-1]
            self.pending_cross_surah=None
            messages=[];position=prefix
            for key in path:
                n=min(len(db[key][0]),len(words)-(position-prefix))
                indices=tuple(range(position,position+n))
                obs=Observation(tuple(db[key][0][:n]),deepcopy(source),indices)
                self.ledger.record(key,db[key][0],obs,allowed=set(range(n)))
                message=self._message_for(key,0,n,hypothesis,'EXACT_OPENING_CROSS_SURAH')
                proof=dict(complete_ayahs=[list(k) for k in (path[:-1] if partial_opening else path)],
                    independent_acoustic_votes=0,source_sequence=source['sequence_number'])
                if partial_opening:
                    proof['partial_ayah']=dict(surah=path[-1][0],ayah=path[-1][1],observed_word_count=partial_count)
                message.update(tracking_rule='EXACT_SINGLE_QUERY_OPENING_PATH',transition_proof=proof)
                messages.append(message)
                self.confirmed[key]=set(range(n));self.last_emitted_offset[key]=n-1
                self.phrase_acoustic_anchor[self._phrase_identity(key)]=(key,source['audio_context_epoch'],source['inference_window_end_sample'])
                position+=n
            self.last_full_ayah=path[-2] if partial_opening else path[-1]
            # Match native _emit's legacy mirror after the validated full path.
            # Hold diagnostics and legacy endpoints must see the committed lock.
            legacy = env['tracker']
            legacy.last_surah, legacy.last_ayah = path[-1]
            legacy.last_word_end_index = n
            legacy.last_display_text = ' '.join(db[path[-1]][1][:n])
            self._current_progress_messages=self._current_progress_messages+messages
            self._log('EXACT_OPENING_PATH_TRANSITION',path=[list(k) for k in path],source_sequence=source['sequence_number'],independent_acoustic_votes=0)
            return messages

        def _transport_recovery_source(self):
            # The last verified location is a preference, not acoustic proof
            # in a newly admitted source clock. Only an actual authenticated
            # transport gap may replace the old same-epoch anchor requirement.
            src=self._source
            if (self.surah is None or not adaptive.fresh_update(self)
                    or src.get('session_id')!=self._scope
                    or src.get('source_kind')!='PRIMARY_ASR'):return False
            session=env.get('recognition_session')
            gaps=getattr(session,'transport_gaps',())
            anchor=self.phrase_acoustic_anchor.get(self._phrase_identity((self.surah,self.ayah)))
            return bool(anchor and anchor[1]<src['audio_context_epoch']
                and any(g.get('context_epoch')==src['audio_context_epoch'] for g in gaps))

        def _reacquire_transport_target(self,hypothesis):
            if not self._transport_recovery_source():return []
            src=self._source;words=norm(hypothesis).split()
            if not 3<=len(words)<=64:return []
            # One original exact ordered query, including cross-ayah spans.
            # Do not stitch rolling results or use an old word as a new vote.
            hits=[]
            for s,a in index.get(words[0],()):
                if (s,a) not in db:continue
                for start,token in enumerate(db[s,a][0]):
                    if token!=words[0]:continue
                    path=[];tokens=[]
                    for ayah in range(a,a+len(words)):
                        key=(s,ayah)
                        if key not in db:break
                        first=start if ayah==a else 0
                        for j in range(first,len(db[key][0])):
                            path.append((*key,j));tokens.append(db[key][0][j])
                            if len(tokens)==len(words):break
                        if len(tokens)==len(words):break
                    if tokens==words:hits.append(path)
                    if len(hits)>1:return []
            if len(hits)!=1:return []
            path=hits[0];first=path[0];old=(self.surah,self.ayah)
            old_floor=self.last_emitted_offset.get(old,-1)
            same=first[0]==self.surah
            if same and (first[:2]<old or (first[:2]==old and path[-1][:2]==old
                    and path[-1][2]<=self.last_emitted_offset.get(old,-1))):return []
            # A three-word exception is a whole distinctive same-surah ayah,
            # never a partial phrase or a broad cross-surah short-word guess.
            if len(words)<4 and not (same and first[2]==0 and path[-1][:2]==first[:2]
                    and len(words)==len(db[first[:2]][0])):return []
            if any(obs.source['session_id']==src['session_id'] and obs.source['audio_context_epoch']==src['audio_context_epoch']
                   and obs.source['sequence_number']<src['sequence_number'] and tuple(words)==obs.tokens
                   for obs in self.ledger.journal.values()):return []
            messages=[];offset=0;rules=[]
            while offset<len(path):
                key=path[offset][:2];stop=offset+1
                while stop<len(path) and path[stop][:2]==key:stop+=1
                start=path[offset][2];end=path[stop-1][2]+1
                obs=Observation(tuple(words[offset:stop]),deepcopy(src),tuple(range(offset,stop)))
                self.ledger.record(key,db[key][0],obs,allowed=set(range(start,end)))
                observed_start=start
                if offset==0 and same:
                    # The authenticated gap changes the audio clock, not the
                    # established recitation occurrence. Reuse Candidate17's
                    # bounded DISPLAY authorizer after exact location proof.
                    left=self.ledger.positions.get((*old,old_floor),{}).get('latest')
                    if (left and adaptive.exact(left,old,old_floor)
                            and left['session_id']==src['session_id']
                            and left['sequence_number']<src['sequence_number']
                            and left['audio_context_epoch']<=src['audio_context_epoch']
                            and self._two_word_observed_scope.get((*old,old_floor))==
                                (self._scope,self.occurrence_id,left['audio_context_epoch'])):
                        rules=adaptive.authorize(self,old,old_floor,key,start,
                            set(range(start,end)),forward_confirmed=True)
                    for rule in rules:
                        rk=(rule['surah'],rule['ayah']);offsets=set(rule['missing_word_indices'])
                        self.contextual_gap_recovered.setdefault(rk,set()).update(offsets)
                        self.confirmed.setdefault(rk,set()).update(offsets)
                        self.last_context_gap_candidates.append(rule)
                        if rk!=key:
                            messages.append(self._message_for(rk,min(offsets),max(offsets)+1,
                                hypothesis,'UNIFIED_CONTEXT_RECOVERY'))
                            self.last_emitted_offset[rk]=max(self.last_emitted_offset.get(rk,-1),max(offsets))
                        else:
                            start=min(start,min(offsets))
                self.confirmed.setdefault(key,set()).update(range(start,end))
                self.last_emitted_offset[key]=end-1
                # Never give inferred positions acoustic source membership.
                for j in range(observed_start,end):self._two_word_observed_scope[(*key,j)]=(self._scope,self.occurrence_id,src['audio_context_epoch'])
                self.phrase_acoustic_anchor[self._phrase_identity(key)]=(key,src['audio_context_epoch'],src['inference_window_end_sample'])
                message=self._message_for(key,start,end,hypothesis,'TRANSPORT_GAP_EXACT_FORWARD_REACQUISITION')
                missing=[j for j in range(start) if j not in self.confirmed.get(key,set())]
                if missing:message['unobservedQuranGaps']=[dict(surah=key[0],ayah=key[1],missingWordIndices=missing,ayahComplete=False)]
                messages.append(message);offset=stop
            skipped=[]
            if same:
                for a in range(old[1]+1,first[1]):
                    if not set(range(len(db[old[0],a][0])))<=self.confirmed.get((old[0],a),set()):
                        skipped.append(dict(surah=old[0],ayah=a,status='UNOBSERVED_SKIPPED',observed_in_asr=False,context_inferred=False,recognized_word_count=0))
            transition=dict(from_location=list(old),to_location=list(first[:2]),skipped_ayahs=skipped,
                            authority='FRESH_EXACT_UNIQUE_POST_TRANSPORT_QUERY',recognition_source=deepcopy(src),recitation_occurrence_id=self.occurrence_id)
            if same and first[:2]!=old:
                tail=list(range(self.last_emitted_offset.get(old,-1)+1,len(db[old][0])))
                if tail:transition['unobserved_word_spans']=[dict(surah=old[0],ayah=old[1],missingWordIndices=tail)]
            messages[0]['same_surah_forward_transition' if same else 'forward_reacquisition']=transition
            self.gap_history.append(dict(transition=transition,compensation_rules=deepcopy(rules),
                reason='TRANSPORT_GAP_BOUNDED_CONTEXT_RECOVERY' if rules else 'TRANSPORT_GAP_NO_BACKFILL'));self.gap_history=self.gap_history[-128:]
            self.surah,self.ayah=path[-1][:2]
            self.last_full_ayah=((self.surah,self.ayah) if path[-1][2]+1==len(db[self.surah,self.ayah][0])
                                 and len(self.confirmed[self.surah,self.ayah])==len(db[self.surah,self.ayah][0]) else None)
            legacy=env['tracker'];legacy.last_surah,legacy.last_ayah=self.surah,self.ayah
            legacy.last_word_end_index=path[-1][2]+1;legacy.last_display_text=messages[-1]['text']
            self.pending_cross_surah=None;self._pending_cross_source=None;self._final_anchor=None
            self._current_progress_messages=self._current_progress_messages+messages
            self._log('TRANSPORT_GAP_FORWARD_REACQUIRED',position=list(first),skipped_ayahs=skipped)
            return messages

        def _relocate_current_exact(self, hypothesis, scheduled_only=False):
            # Consider a decisive current exact span without waiting indefinitely
            # for the old lock. ONE exact globally unique >=4-word query is
            # convincing location evidence, not two votes from rolling repeats.
            if self.surah is None or not adaptive.fresh_update(self):return []
            if not scheduled_only:
                recovered=self._reacquire_transport_target(hypothesis)
                if recovered:return recovered
            source=self._source;words=norm(hypothesis).split();offset=0
            for spelling in ('بسم الله الرحمن الرحيم','بسم الله الرحمان الرحيم'):
                if words[:4]==norm(spelling).split():words=words[4:];offset=4;break
            if not words or len(words)>64 or len(index.get(words[0],()))>4096 or (not scheduled_only and len(words)<4):return []
            if scheduled_only:
                planned=self._scheduled_exact_location(words,'REACQUISITION')
                if planned is None:return []
                if planned[0]==self.surah and not self._transport_recovery_source():
                    # An established cursor owns ordinary bounded compensation.
                    # A plan must not preempt its local word/recovery decisions.
                    self._log('SCHEDULED_CURSOR_CONTINUATION',location=list(planned))
                    return []
                # Preserve the original Basmala-before-location handoff even
                # when the scheduled fast path avoids the global matcher.
                if offset:self._emit_standalone_basmala(hypothesis)
                # Keep authenticated transport compensation BEFORE any cursor
                # relocation, so planned search cannot bypass bounded recovery.
                recovered=self._reacquire_transport_target(hypothesis)
                if recovered:
                    self._log('SCHEDULED_CONFIRMED',path='TRANSPORT_REACQUISITION',location=list(planned))
                    return recovered
                hits=[planned]
            else:
                exact = exact_canonical_span(words, db, index)
                hits = [exact] if exact is not None else []
            if len(hits)!=1:return []
            same_surah=hits[0][0]==self.surah
            authority=source.get('prayer_occurrence_authorization') or {}
            # An admitted fresh occurrence can begin mid-ayah. Reuse the exact
            # relocation commit rather than making its cursor hear an absent
            # prefix. Only the same primary query's unique span earns this entry.
            occurrence_start=bool(not scheduled_only and authority
                and authority.get('occurrence_id')==self.occurrence_id
                and authority.get('canonical_span')==hits[0]
                and self._recovery_previous_source is None
                and self.last_emitted_offset.get(hits[0][:2],-1)<0
                and not self.confirmed.get(hits[0][:2]))
            if same_surah and not occurrence_start:
                # Wide forward fallback only after failed bounded searches.
                # Require a disjoint fresh query, not elapsed-time advancement.
                prior=getattr(self,'_recovery_previous_source',None)
                anchor=self.phrase_acoustic_anchor.get(self._phrase_identity((self.surah,self.ayah)))
                proof=self.ledger.positions.get((self.surah,self.ayah,self.last_emitted_offset.get((self.surah,self.ayah),-1)),{}).get('latest')
                window=source_window_from(proof,source) if proof else None
                cross_pause=bool(anchor and anchor[1]!=source['audio_context_epoch'] and window is not None
                    and window[0]>=anchor[2])
                if (env['continuous_audio_context'].no_new_word_updates<4 or
                        hits[0][:2]<(self.surah,self.ayah) or
                        (hits[0][:2]==(self.surah,self.ayah) and hits[0][2]<=self.last_emitted_offset.get(hits[0][:2],-1)) or
                        not prior or prior['audio_context_epoch']!=source['audio_context_epoch'] or
                        not anchor or (anchor[1]!=source['audio_context_epoch'] and not cross_pause) or
                        (not cross_pause and source['inference_window_start_sample']<anchor[2])):return []
            if any(obs.source['session_id']==source['session_id'] and obs.source['audio_context_epoch']==source['audio_context_epoch']
                and obs.source['sequence_number']<source['sequence_number'] and list(obs.tokens)==words for obs in self.ledger.journal.values()):return []
            if scheduled_only:self._log('SCHEDULED_CONFIRMED',path='REACQUISITION',location=list(hits[0]))
            key=hits[0][:2];start=hits[0][2]
            old_key=(self.surah,self.ayah)
            for field in ('confirmed','pending_observed','last_emitted_offset','contextual_gap_recovered','contextual_waw_recovered'):
                getattr(self,field).pop(key,None)
            self._overlay_issued={p for p in self._overlay_issued if p[:2]!=key}
            # Commit only recognized offsets first. Ordinary relocation leaves
            # the prefix unobserved; a recovered occurrence may separately earn
            # 1-4 display-only prefix words below. No earlier ayah is generated.
            ev=env['ayah_evidence'](words,key)
            self.surah,self.ayah=key
            observation=self.ledger.observe(words,source);self.ledger.record(key,db[key][0],observation,allowed=ev['matched'])
            stop=start+len(words)
            self.confirmed[key]=set(range(start,stop));self.last_emitted_offset[key]=stop-1
            for j in range(start,stop):
                self._two_word_observed_scope[(*key,j)]=(self._scope,self.occurrence_id,source['audio_context_epoch'])
            legacy=env['tracker']
            legacy.last_surah,legacy.last_ayah=key
            legacy.last_word_end_index=stop;legacy.last_display_text=' '.join(db[key][1][start:stop])
            self.phrase_acoustic_anchor[self._phrase_identity(key)]=(key,source['audio_context_epoch'],source['inference_window_end_sample'])
            display_start=start
            if occurrence_start:
                rules=adaptive.authorize_recovered_prefix(self,key,start,stop)
                for rule in rules:
                    self.contextual_gap_recovered.setdefault(key,set()).update(rule['missing_word_indices'])
                    self.last_context_gap_candidates.append(rule)
                    display_start=0
                # Keep inferred prefix offsets out of confirmed as well as the
                # acoustic ledger: they cannot certify complete recitation.
            message=self._message_for(key,display_start,stop,hypothesis,'DISTINCTIVE_WIDE_SAME_SURAH_REACQUISITION' if same_surah else 'DISTINCTIVE_CURRENT_SURAH_REACQUISITION')
            if display_start < start:
                message.update(safety_reason='Canonical ayah prefix inferred after standing recovery; only the suffix was recognized',
                               tracker_reason='Recovery-scoped contextual display; no acoustic or prayer-history credit')
            if same_surah and key[1]>old_key[1]+1:
                self.gap_history.append(dict(missingAyahRange=[old_key[1]+1,key[1]-1],surah=key[0],source=deepcopy(source),reason='WIDE_REACQUISITION_NO_BACKLOG'))
                self.gap_history=self.gap_history[-128:]
            if start:
                gap=dict(surah=key[0],ayah=key[1],missingWordIndices=list(range(start)),ayahComplete=False)
                self.gap_history.append(dict(gaps=[gap],confirmedLocation=[*key,start],source=deepcopy(source),reason='NEW_SURAH_PREFIX_UNRESOLVED'))
                self.gap_history=self.gap_history[-128:];message['unobservedQuranGaps']=[gap]
            self.pending_cross_surah=None;self._pending_cross_source=None;self._final_anchor=None
            self._current_progress_messages=[message]
            self._log('DISTINCTIVE_CURRENT_SURAH_REACQUISITION',position=[*key,start],independent_acoustic_votes=0)
            return [message]

        def _after_ameen_boundary(self):
            # A non-Quran separator in THIS primary query must not strand the
            # following exact recitation behind a completed Fatiha cursor.
            source=self._source;removed=source.get('excluded_non_quran_token_indices',())
            if not removed or (self.surah,self.ayah)!=(1,7):return []
            last=len(db[1,7][0])-1
            if last not in self.confirmed.get((1,7),set()) or last in self.contextual_gap_recovered.get((1,7),set()):return []
            tail=source['original_normalized_tokens'][max(removed)+1:]
            if len(tail)<4:return []
            candidates=[key for key in index.get(tail[0],()) if key in db and key[0]!=1
                and len(db[key][0])>=4 and tail[:len(db[key][0])]==db[key][0]]
            if len(candidates)!=1:return []
            count=len(db[candidates[0]][0])
            first=self._relocate_current_exact(' '.join(tail[:count]))
            if first and tail[count:]:first+=self._resume_forward_evidence(' '.join(tail[count:]))
            return first

        def process(self, hypothesis):
            if self._outer:
                return super().process(hypothesis)
            state = env['continuous_audio_context']
            if self._scope is not None and self._scope != state.session_id:
                self.reset()
                env['tracker'].reset()
            self._scope = state.session_id
            from ameen import filter_quran_ameen
            matching,excluded=filter_quran_ameen(hypothesis,db,self,norm)
            if excluded:
                self._ameen_original=hypothesis;self._ameen_excluded=excluded
                hypothesis=' '.join(matching)
            self.trace = []
            self._recovery_previous_source = deepcopy(self._source)
            self._source = self._source_record_E(hypothesis)
            self._scheduled_query_scope = self._schedule_scope()
            before_location = self.surah
            before_key = (self.surah,self.ayah)
            completed_before = (self.surah is not None and self.ayah == last_ayah[self.surah]
                and self.last_emitted_offset.get(before_key,-1) == len(db[before_key][0])-1)
            cross_anchor = deepcopy(self._final_anchor) if completed_before else None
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
            self._basmala_held_in_current_query=False
            self._record_repeat(hypothesis)
            previous_cross_pending = self.pending_cross_surah
            try:
                messages = self._relocate_current_exact(hypothesis,scheduled_only=True) if self.surah is not None else []
                if not messages:
                    if self.surah is not None:self._log('CURSOR_TRACKING_FALLBACK',path='EXISTING_EVIDENCE_PIPELINE')
                    messages = self._resume_forward_evidence(hypothesis)
                if not messages:
                    messages = super().process(hypothesis)
                if (self.surah == before_location and
                        not any(m.get('surah') for m in messages)):
                    messages += self._resume_forward_evidence(hypothesis)
                    if not any(m.get('surah') for m in messages):
                        messages += self._advance_over_unobserved_ayah(hypothesis)
                if self.surah == before_location and not any(m.get('surah') for m in messages) and not self._basmala_held_in_current_query:
                    messages += self._repeat_current_ayah(hypothesis)
                if self.surah == before_location and not any(m.get('surah') for m in messages):
                    messages += self._relocate_current_exact(hypothesis)
                if self.surah == before_location and not any(m.get('surah') for m in messages):
                    messages += self._exact_opening_transition(hypothesis,cross_anchor)
                if self.surah == before_location and not any(m.get('surah') for m in messages):
                    short_opening=getattr(self,'_short_opening_transition',None)
                    if short_opening:messages+=short_opening(hypothesis)
                messages += self._after_ameen_boundary()
            finally:
                self._outer = False
            if self.pending_cross_surah is not None and self.pending_cross_surah is not previous_cross_pending:
                self._pending_cross_source = deepcopy(self._source)
            if before_location is not None and self.surah is not None and self.surah != before_location:
                ameen_split=(before_location==1 and bool(self._source.get('excluded_non_quran_token_indices'))
                    and any(m.get('surah')==before_location for m in messages))
                self.occurrence_id += 1
                for pos,item in self.ledger.positions.items():
                    if item['latest']['sequence_number']==self._source['sequence_number']:
                        occurrence=self.occurrence_id-1 if ameen_split and pos[0]==before_location else self.occurrence_id
                        self._two_word_observed_scope[pos]=(self._scope,occurrence,self._source['audio_context_epoch'])
                for m in messages:
                    if ameen_split and m.get('surah')==before_location:
                        m['recitation_occurrence_id']=self.occurrence_id-1
                        m['_ameen_previous_occurrence']=self.occurrence_id-1
                    else:m['recitation_occurrence_id'] = self.occurrence_id
                self._log('ACCEPTED_CROSS_SURAH_TRANSITION', previous_surah=before_location,
                    surah=self.surah, occurrence=self.occurrence_id,
                    authority=('EXACT_SINGLE_QUERY_OPENING_PATH' if any(m.get('tracking_rule')=='EXACT_SINGLE_QUERY_OPENING_PATH' for m in messages)
                               else 'UNCHANGED_ACCEPTED_CROSS_SURAH_RULE'))
                earliest = min((m['ayah'] for m in messages if m.get('surah')==self.surah
                    and m.get('safety')=='SAFE_TO_DISPLAY'), default=self.ayah)
                messages = self._reconcile_cross_surah_history((self.surah,earliest),messages,cross_anchor)
                self._final_anchor = None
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
