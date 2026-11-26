"""Session-owned prayer tracking and source-qualified recitation recovery.

Azure cues and bounded hints do not verify Quran. Fresh FastConformer evidence
uses canonical references/shared exact-span matching for posture confirmation;
Locator/Word Cursor publication remains independent. Raw rolling evidence is
held when a new utterance cannot be distinguished from old audio.
"""
from sync_status import SyncStatus
from dataclasses import dataclass
import re
import unicodedata
import logging
import numpy as np
from integrated_tracking import exact_canonical_span
from prayer_core import PrayerSession as GP1Session, State as GP1State, Cue as GP1Cue
from prayer_utterance import UtteranceAudio


def normalize(text):
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    text = text.translate(str.maketrans('أإآٱ', 'اااا')).replace('ـ', '')
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())


def azure_caption_text(text):
    """Presentation only. Never feed this value back into cue classification."""
    return text.rstrip('؟?. \t\r\n')


def tasleem_phrase_count(text):
    """Only complete endings, optionally a pair; never a greeting/substring."""
    value = normalize(text)
    endings = ('السلام عليكم ورحمة الله', 'السلام عليكم ورحمة الله وبركاته')
    if value in endings:
        return 1
    return 2 if any(value == a + ' ' + b for a in endings for b in endings) else 0


PHRASES = (
    ('سمع الله لمن حمده ربنا ولك الحمد', 'TASMI'),
    ('السلام عليكم ورحمة الله وبركاته', 'TASLEEM'),
    ('السلام عليكم ورحمة الله', 'TASLEEM'), ('السلام عليكم', 'TASLEEM'),
    ('سمع الله لمن حمده', 'TASMI'), ('الله اكبر', 'TAKBIR'),
    ('ربنا ولك الحمد', 'TAHMID'), ('ربنا لك الحمد', 'TAHMID'),
    ('سبحان ربي الاعلى', 'SUJUD_DHIKR'),
    ('اللهم اهدنا فيمن هديت', 'DUA'), ('اللهم انا نستعينك', 'DUA'),
    ('اللهم اهدني فيمن هديت', 'DUA'), ('اللهم اني استعينك', 'DUA'),
    ('استووا', 'ALIGN'), ('استقيموا', 'ALIGN'), ('اعتدلوا', 'ALIGN'),
)


def commands(text):
    words = normalize(text).split()
    hits, i = [], 0
    while i < len(words):
        for phrase, cue in PHRASES:
            tokens = phrase.split()
            if words[i:i + len(tokens)] == tokens:
                hits.append((i, i + len(tokens), cue))
                i += len(tokens)
                break
        else:
            i += 1
    return words, hits


class RollingEvidence:
    """Token-overlap + acoustic speech islands; no fabricated word timestamps.

    Accept at most one movement per fresh island. A rolling transcript containing
    only previously observed words remains ambiguous until its old window has
    passed. An ASR correction of already-overlapping text never authorizes a cue.
    """
    def __init__(self):
        self.total = 0
        self.island = 0
        self.in_speech = False
        self.quiet = 0
        self.island_start = 0
        self.island_end = 0
        self.used_islands = set()
        self.used_phrases = set()
        self.previous_words = []
        self.previous_end = 0
        self.last_cue_end = 0
        self.last_cue = None
        self.observation = 0
        self.closed_islands = []
        self.speech_threshold = .007

    def append(self, samples):
        # RMS frames classify speech availability only, never a prayer movement.
        frames = [samples[i:i+320] for i in range(0,len(samples),320)]
        energies = [float(np.sqrt(np.mean(np.square(frame)))) for frame in frames]
        # Reuse the bounded noise rejection used by existing server speech ROI.
        self.speech_threshold = max(.007, min(.015, float(np.percentile(energies,95))*.13)) if energies else .007
        for offset in range(0, len(samples), 320):
            frame = samples[offset:offset + 320]
            if float(np.sqrt(np.mean(np.square(frame)))) >= self.speech_threshold:
                if not self.in_speech:
                    self.island += 1
                    self.island_start = self.total + offset
                    self.in_speech = True
                self.quiet = 0
                self.island_end = self.total + offset + len(frame)
            else:
                self.quiet += len(frame)
                if self.quiet >= 4000 and self.in_speech:
                    self.in_speech = False
                    self.closed_islands.append(dict(utteranceId=f'island-{self.island}',
                        island=self.island, acousticIslandStart=self.island_start,
                        acousticIslandEnd=self.island_end))
                    self.closed_islands = self.closed_islands[-16:]
        self.total += len(samples)

    def observe(self, raw, window_start, window_end):
        self.observation += 1
        words, hits = commands(raw)
        if not words:
            return [], 'EMPTY_OR_SILENT_HOLD'
        overlap = 0
        if window_start < self.previous_end:
            for n in range(min(len(words), len(self.previous_words)), 0, -1):
                if self.previous_words[-n:] == words[:n]:
                    overlap = n
                    break
        previous_end = self.previous_end
        self.previous_words, self.previous_end = words, window_end
        candidates = [h for h in hits if h[0] >= overlap]
        if self.last_cue and window_start >= self.last_cue_end and overlap == 0:
            candidates = hits
        # Corrections with no stable text overlap in an overlapping window are
        # not evidence for another movement after the first accepted cue.
        if (self.last_cue and window_start < previous_end and overlap == 0
                and window_start < self.last_cue_end):
            candidates = []
        if not hits:
            return [], 'NO_MOVEMENT_PHRASE'
        if self.island == 0:
            return [], 'NO_FRESH_SPEECH_ISLAND'
        if len(candidates) != 1:
            return [], 'AMBIGUOUS_ROLLING_CUE'
        start, end, cue = candidates[0]
        if (self.island in self.used_islands and cue != 'TAHMID') or (self.island, cue) in self.used_phrases:
            return [], 'NO_FRESH_SPEECH_ISLAND'
        if cue == 'TAKBIR' and start != overlap:
            return [], 'TAKBIR_UTTERANCE_INDEPENDENCE_UNCONFIRMED'
        if cue == 'TASMI' and start != overlap:
            return [], 'CUE_UTTERANCE_INDEPENDENCE_UNCONFIRMED'
        if end != len(words):
            return [], 'CUE_NOT_AT_FRESH_TAIL'
        # A candidate starting inside older speech cannot be assigned to newest
        # island merely because a new packet arrived.
        if self.island_end <= self.last_cue_end:
            return [], 'STALE_ACOUSTIC_EVIDENCE'
        self.used_islands.add(self.island)
        self.used_phrases.add((self.island, cue))
        self.last_cue_end, self.last_cue = self.island_end, cue
        # Preserve the recognized surface phrase, never derive text from state.
        spans = []
        for token in re.finditer(r'\S+', raw):
            spans.extend([(token.start(), token.end())] * len(normalize(token.group()).split()))
        spoken = raw[spans[start][0]:spans[end-1][1]] if len(spans) == len(words) else ' '.join(words[start:end])
        return [dict(cue=cue, source='PRIMARY_ASR', utteranceId=f'island-{self.island}',
                     spokenText=spoken,
                     windowStartSample=window_start, windowEndSample=window_end,
                     acousticIslandStart=self.island_start,
                     acousticIslandEnd=self.island_end, observation=self.observation)], 'ACCEPTED'


@dataclass
class PrayerMachine:
    context: object
    state: str = 'OFFLINE'
    group_index: int = 0
    rakah: int = 0
    marker: object = None
    completed_rakahs: int = 0 # Current open group, not an assumed target length.
    next_group_index: object = None # Reserved exactly once by night-prayer Tasleem.

    @property
    def group(self):
        if self.context.open_ended:
            from prayer_context import Group
            return Group(f'open-{self.group_index+1}', 'unclassified', None)
        if self.context.event_driven and self.group_index >= len(self.context.groups):
            from prayer_context import Group
            return Group(f'night-{self.group_index+1}', 'unclassified', None)
        return self.context.groups[self.group_index]

    def quran_allowed(self):
        return self.state in ('PRAYER_START', 'STANDING_RECITATION')

    def apply(self, cue):
        old = self.state
        if cue == 'ALIGN' and old in ('OFFLINE', 'ALIGNING_ROWS'):
            self.state = 'ALIGNING_ROWS'
        elif cue == 'TAHMID' and old == 'STANDING_UP':
            return 'STATE_HOLD'
        elif cue == 'RECITATION' and old == 'PRAYER_START':
            self.state = 'STANDING_RECITATION'
        elif cue == 'TASMI' and old in ('BOWING', 'TILAWAH_PENDING', 'PRAYER_START', 'STANDING_RECITATION'):
            self.state, self.marker = 'STANDING_UP', None
        elif (cue == 'DUA' and old == 'STANDING_UP' and self.context.event_driven
                and self.context.dua_policy=='CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE'):
            self.state = 'DUA'
        elif cue == 'SUJUD_DHIKR' and old == 'TILAWAH_PENDING':
            self.state = 'TILAWAH_SUJUD'
        elif cue == 'TASLEEM' and old == 'FINAL_TASHAHHUD':
            self.state = 'PRAYER_COMPLETE' if not self.context.event_driven and self.group_index + 1 == len(self.context.groups) else 'GROUP_COMPLETE'
            if self.context.event_driven:self.next_group_index=self.group_index+1
        elif cue == 'TAKBIR':
            if old in ('OFFLINE', 'ALIGNING_ROWS'):
                self.rakah, self.state = 1, 'PRAYER_START'
            elif old == 'GROUP_COMPLETE':
                self.group_index = self.next_group_index if self.next_group_index is not None else self.group_index + 1
                self.next_group_index = None
                self.completed_rakahs = 0
                self.rakah, self.state = 1, 'PRAYER_START'
            elif old in ('PRAYER_START', 'STANDING_RECITATION'):
                if self.marker and self.context.tilawah_policy != 'DISABLED':
                    self.state = 'TILAWAH_PENDING'
                else:
                    self.state = 'BOWING'
            elif old == 'DUA':
                self.state = 'SUJUD_FIRST'
            elif old in ('STANDING_UP', 'SUJUD_FIRST', 'SITTING_BETWEEN'):
                # Execute the tested GP1/M1 movement kernel, then map its more
                # generic prostrating/sitting names to the explicit new states.
                mapping = {'STANDING_UP': GP1State.STANDING_UP,
                           'SUJUD_FIRST': GP1State.SUJUD_FIRST,
                           'SITTING_BETWEEN': GP1State.SITTING_BETWEEN}
                kernel = object.__new__(GP1Session)
                kernel.state = mapping[old]
                kernel._advance(GP1Cue.TAKBIR)
                self.state = kernel.state.value
            elif old == 'SUJUD_SECOND':
                if self.group.count is None:
                    # This Takbir does not distinguish sitting from rising.
                    self.state = 'POST_SUJUD_UNCERTAIN'
                elif self.rakah == self.group.count:
                    self.state = 'FINAL_TASHAHHUD'
                elif self.rakah == 2 and self.context.prayer_name in ('Dhuhr', 'Asr', 'Maghrib', 'Isha'):
                    self.state = 'MIDDLE_TASHAHHUD'
                else:
                    self.rakah += 1
                    self.state = 'PRAYER_START'
            elif old == 'MIDDLE_TASHAHHUD':
                self.rakah += 1
                self.state = 'PRAYER_START'
            elif old == 'FINAL_TASHAHHUD' and self.context.event_driven:
                # The plan predicts sitting, but only a Tasleem ends this group.
                # A further Takbir is ambiguous; existing Quran recovery resolves it.
                self.state = 'POST_SUJUD_UNCERTAIN'
            elif old == 'TILAWAH_SUJUD':
                # A bare second Takbir cannot resolve pending Ruku/Sujud ambiguity.
                # Confirmed prostration or existing Quran recovery establishes return.
                self.state, self.marker = 'STANDING_RECITATION', None
            else:
                return 'INVALID_PREDECESSOR'
            if self.state not in ('TILAWAH_PENDING', 'TILAWAH_SUJUD'):
                self.marker = None
        else:
            return 'INVALID_PREDECESSOR'
        if self.context.event_driven and old=='SITTING_BETWEEN' and self.state=='SUJUD_SECOND':
            self.completed_rakahs=self.rakah
        return 'TRANSITION' if self.state != old else 'STATE_HOLD'


class PrayerRuntime:
    def __init__(self, context):
        self.context = context
        self.machine = PrayerMachine(context)
        self.evidence = RollingEvidence()
        self.last_diagnostic = 'INITIALIZED'
        self.last_evidence = []
        self.recitation_boundary = None
        self.utterance = UtteranceAudio()
        self.quran_audio_floor = None
        self.next_occurrence_pending = False
        self.sync = SyncStatus()
        self.recitation_phase = 'NOT_STANDING'
        self.quran_observations = []
        self.quran_expectation = None
        self.recitation_generation=0
        self.standing_confidence='UNKNOWN'
        self.rakah_confidence='SUPPORTED'
        if context.event_driven:self.observed_rakah_total=0
        self.standing_probe=None
        self.recovery_log=[]
        self.weak_quran_updates=0
        self.quran_activity_total=0
        self.known_standing_boundary=None
        self.tasleem_phrases={}

    def expected_recitation(self):
        return self.context.expected_recitation(self.machine.rakah) if self.rakah_confidence=='SUPPORTED' else 'UNKNOWN'

    @staticmethod
    def _opening_kind(text):
        # CHECK-ONLY fuzzy allowance: one edit TOTAL across at least two
        # prefix tokens, with an exact anchor. Single-word cues must be exact.
        words=normalize(text).split()
        openings=(('BASMALA',['بسم','الله','الرحمن','الرحيم']),
                  ('FATIHA',['الحمد','لله','رب','العالمين']))
        def distance(a,b):
            if abs(len(a)-len(b))>1:return 2
            row=list(range(len(b)+1))
            for i,x in enumerate(a,1):
                nxt=[i]
                for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
                row=nxt
            return row[-1]
        for kind,opening in openings:
            prefix=words[:4]
            if len(prefix)==1 and prefix[0]==opening[0]:return kind
            if len(prefix)>=2:
                costs=[distance(x,y) for x,y in zip(prefix,opening)]
                if sum(costs)<=1 and 0 in costs:return kind
        return None

    def recitation_recovery_applicable(self):
        # Active non-recitation postures only. Never open or resurrect a prayer
        # from Quran-like speech before Takbir or after confirmed completion.
        """Return whether an active, non-reciting posture may request Quran proof.
        
                This excludes unstarted and completed lifecycles: recitation alone must
                never open a prayer or resurrect a completed group. DUA and Tilawah
                retain their additional proof and context restrictions."""
        return (self.machine.state in ('BOWING','STANDING_UP','SUJUD_FIRST','SITTING_BETWEEN',
                    'SUJUD_SECOND','MIDDLE_TASHAHHUD','FINAL_TASHAHHUD',
                    'POST_SUJUD_UNCERTAIN','TASLEEM_OBSERVED','DUA')
                or self.machine.state in ('TILAWAH_PENDING','TILAWAH_SUJUD')
                    and self.context.tilawah_policy!='DISABLED')

    def offer_standing_probe(self, text, start, end, session=None, *, final=False):
        # Azure opens a bounded CHECK, never Quran publication or posture proof.
        """Offer Azure text as a bounded request to check, never as Quran proof.
        
                text and start/end describe the admitted source interval. A sufficiently
                strong final hint marks Quran uncertainty promptly; partial hints can
                only open checking. The subsequent FastConformer/canonical check must
                confirm recovery. Fresh progress, not repeated hypotheses, extends the
                lease, and its overall lifetime remains bounded. Silence, failed
                recognition and transport recovery do not create extra probes;
                a stale non-reciting posture can remain gated without a valid hint."""
        if not self.recitation_recovery_applicable():return False
        kind=self._opening_kind(text)
        words=normalize(text).split()
        # Quran quotations and invocations can be legitimate Qunoot. Require
        # a new Fatiha opening there, not arbitrary Quran or Basmala alone.
        if self.machine.state=='DUA' and kind!='FATIHA':return False
        if kind is None and session is not None and len(words)>=4:
            db=session.environment['AYAH_WORDS'];index=session.environment.get('QURAN_TOKEN_POSITION_INDEX',{})
            hits=[(key,j) for key in index.get(words[0],()) if key in db
                for j in range(len(db[key][0])-len(words)+1) if db[key][0][j:j+len(words)]==words]
            if len(hits)==1:kind='CONTINUATION'
        if self.machine.state=='TILAWAH_PENDING':
            from tilawah_episode import probe_kind
            kind=probe_kind(self, session, text, kind)
        now=(getattr(self,'quran_origin',0) or 0)+self.evidence.total
        expires=min(end+128000,start+480000)
        if (kind is None or end<=start or end<=self.evidence.last_cue_end or start<self.evidence.last_cue_end
                or end>=start+480000 or now>expires):return False
        existing=self.standing_probe
        reuse=bool(existing and self.quran_check_allowed() and start<=existing['expires'])
        if not reuse:
            bridge=getattr(self,'bridge',None)
            self.standing_probe=dict(start=start,end=end,expires=expires,hard_end=start+480000,
                epoch=bridge.identity[2] if bridge is not None else None,
                state=self.machine.state,generation=self.recitation_generation,
                kind=kind,progress=[],progress_end=start,progress_sources=[])
            self.recovery_log.append(dict(reason='PARTIAL_OPENS_CHECK_ONLY',state=self.machine.state,start=start,end=end,kind=kind))
            self.recovery_log=self.recovery_log[-128:]
        # A validated complete final can warn immediately, including when a
        # preceding partial already opened this check. It cannot renew a lease.
        strong=kind=='CONTINUATION'
        if session is not None and kind in ('BASMALA','FATIHA'):
            expected=session.environment['AYAH_WORDS'][1,1 if kind=='BASMALA' else 2][0]
            strong=len(words)>=4 and words[:4]==expected[:4]
        if final and strong and start>=self.standing_probe['start']:
            self.sync.set_sync_status('quran','UNCERTAIN',
                'QURAN_RECITATION_CONTRADICTS_POSTURE','QURAN_RECOVERY')
        if self.machine.state=='TILAWAH_PENDING':
            from tilawah_episode import bind_probe
            bind_probe(self,session)
        return not reuse

    def quran_check_allowed(self):
        """Permit ordinary recitation or a still-valid exceptional verification lease.
        
        An Azure hint opens a bounded check only. State, epoch, generation and source
        freshness must still match; it cannot start a prayer or authorize Quran text."""
        if self.machine.quran_allowed():return True
        p=self.standing_probe
        if self.machine.state=='TILAWAH_PENDING':
            from tilawah_episode import probe_current
            if not probe_current(self,p):return False
        now=(getattr(self,'quran_origin',0) or 0)+self.evidence.total
        bridge=getattr(self,'bridge',None)
        return bool(self.recitation_recovery_applicable() and p and p.get('state')==self.machine.state
            and p['generation']==self.recitation_generation and p['start']>=self.evidence.last_cue_end and now<=p['expires'] and
            (p.get('epoch') is None or bridge is not None and p['epoch']==bridge.identity[2]))

    def quran_check_floor(self):
        if not self.machine.quran_allowed() and self.quran_check_allowed():
            return max(0,self.standing_probe['start']-(getattr(self,'quran_origin',0) or 0))
        return self.quran_audio_floor

    def try_recover_standing(self, session, raw, capture_start, capture_end):
        """Check fresh FastConformer evidence against canonical Quran references.
        
                raw is an untrusted hypothesis; the existing probe, source bounds,
                generation and expiry must permit verification. Basmalah is optional
                for the canonical Fatiha proof. Outside DUA, established complete-ayah
                proof or a globally unique exact partial-ayah span can confirm posture;
                a whole non-Fatiha ayah is not universally required. DUA retains its
                stricter Fatiha proof and enabled Tilawah keeps its existing policy.

                Return the original raw query on recovery, otherwise None. This does
                not publish Quran or merge fragments into a new ASR hypothesis.
                Locator/Word Cursor independently admit the fresh occurrence. A known
                standing boundary may justify count progression; generic recovery
                preserves unknown history. Any later contextual prefix is display-only."""
        p=self.standing_probe
        combined=None
        if self.machine.state=='TILAWAH_PENDING':
            from tilawah_episode import verify
            combined=verify(self,session,raw,capture_start,capture_end)
            if combined is None:return None
        if (not p or not self.quran_check_allowed() or not self.recitation_recovery_applicable()
                or capture_start<p['start'] or capture_end<=p['end'] or capture_end>p['expires']):return None
        words=normalize(raw).split();basmala=['بسم','الله','الرحمن','الرحيم']
        had_basmala=words[:4]==basmala
        if had_basmala:words=words[4:]
        db=session.environment['AYAH_WORDS'];opening=db[1,2][0]+db[1,3][0]
        # Sequential exact prefix evidence may extend the lease. Only disjoint
        # source windows AND at least two additional exact tokens earn time.
        # Overlapping revisions can confirm a full phrase, never renew time.
        prior=p['progress'];candidate=words if words==opening[:len(words)] else prior+words
        compatible=bool(candidate and len(candidate)<=len(opening) and candidate==opening[:len(candidate)])
        if (compatible and len(candidate)>=len(prior)+2 and capture_start>=p['progress_end']):
            p['progress']=candidate;p['progress_end']=capture_end
            p['progress_sources'].append(dict(start=capture_start,end=capture_end,tokens=words))
            p['expires']=min(p['hard_end'],max(p['expires'],capture_end+128000))
        fatiha=(len(words)>=len(opening) and words[:len(opening)]==opening) or p['progress']==opening
        alternative=False
        if not fatiha and self.machine.state!='DUA' and len(words)>=4:
            index=session.environment.get('QURAN_TOKEN_POSITION_INDEX',{})
            hits=[key for key in index.get(words[0],()) if key in db and db[key][0]==words]
            alternative=(had_basmala or p.get('kind') in ('BASMALA','CONTINUATION')) and len(hits)==1
            # The existing probe only permits checking. Fresh primary ASR may
            # prove a unique middle-of-ayah location without hearing its opening.
            # Keep the established complete-ayah route and DUA exclusion intact.
            if not alternative:
                alternative=exact_canonical_span(words,db,index) is not None
        tilawah=self.machine.state in ('TILAWAH_PENDING','TILAWAH_SUJUD') and self.context.tilawah_policy!='DISABLED'
        if tilawah and not fatiha and len(words)>=4:
            index=session.environment.get('QURAN_TOKEN_POSITION_INDEX',{})
            hits=[(key,j) for key in index.get(words[0],()) if key in db
                for j in range(len(db[key][0])-len(words)+1) if db[key][0][j:j+len(words)]==words]
            alternative=len(hits)==1
        if combined is not None:alternative=True
        if not fatiha and not alternative:return None
        before=self.machine.state
        boundary=self.known_standing_boundary
        next_count=bool(not tilawah and fatiha and self.rakah_confidence=='SUPPORTED' and boundary
            and boundary==dict(state=before,rakah=self.machine.rakah,group=self.machine.group_index,
                generation=self.recitation_generation,source_end=self.evidence.last_cue_end)
            and ((self.context.event_driven and before in ('SUJUD_SECOND','POST_SUJUD_UNCERTAIN','FINAL_TASHAHHUD')
                  and self.machine.completed_rakahs==self.machine.rakah)
                 or (not self.context.open_ended and before in ('SUJUD_SECOND','MIDDLE_TASHAHHUD')
                     and self.machine.group.count is not None
                     and self.machine.rakah<self.machine.group.count)))
        if next_count:self.machine.rakah+=1
        self.machine.state='STANDING_RECITATION'
        self.standing_confidence='RECOVERED_FROM_RECITATION'
        if not next_count and not tilawah:
            self.rakah_confidence='UNCERTAIN'
            if self.context.open_ended:self.observed_rakah_total=None
        self.recitation_phase='FATIHA' if fatiha else 'SUBSEQUENT_RECITATION'
        self.recitation_boundary=None if tilawah else p['start'];self.quran_audio_floor=p['start']
        self.next_occurrence_pending=not tilawah
        self.quran_expectation=None;self.quran_observations=[];self.standing_probe=None
        self.known_standing_boundary=None
        if not tilawah:self.recitation_generation+=1
        if tilawah:
            self.machine.marker=None
            self.tilawah_acoustic_generation=self.recitation_generation
        if hasattr(self,'revision'):self.revision+=1
        supported=self.rakah_confidence=='SUPPORTED'
        self.sync.set_sync_status('prayer','SUPPORTED' if supported else 'UNCERTAIN',
            'TILAWAH_CONTEXT_RECITATION_RESUMED' if tilawah else 'NEXT_RAKAH_RECOVERED_FROM_KNOWN_BOUNDARY' if next_count else 'STANDING_RECOVERED_RAKAH_UNCONFIRMED','QURAN_RECITATION_EVIDENCE')
        self.recovery_log.append(dict(reason='TILAWAH_CONTEXT_RECITATION_RESUMED' if tilawah else 'STANDING_RECOVERED_FROM_COMPATIBLE_AZURE_AND_QURAN',previousState=before,
            lastConfirmedRakah=self.machine.rakah,rakahConfidence=self.rakah_confidence,
            countAdvanced=next_count,tilawahPerformedConfirmed=before=='TILAWAH_SUJUD' if tilawah else None,
            confirmationSources=p['progress_sources'],retroactiveEvents=[]))
        self.recovery_log=self.recovery_log[-128:]
        if before=='DUA' and getattr(self,'dua_transcript',None):
            # Recovery proves posture, not publishable replacement text. Close
            # the owned transcript even when Locator/Word Cursor holds Quran.
            evidence=dict(source='FASTCONFORMER_UTTERANCE_ASR',cue='RECITATION',
                session_id=session.session_id,audio_context_epoch=p['epoch'],
                recitationGeneration=self.recitation_generation,
                sourceSampleStart=capture_start,sourceSampleEnd=capture_end)
            packet=self.event(session,before,evidence)
            packet.update(presentationLayer='DUA_TRANSCRIPT',durationMs=0,
                clearPolicy='CONFIRMED_DUA_EXIT')
            self.pending_events.append(packet)
            notify=getattr(getattr(self,'bridge',None),'notify',None)
            if notify is not None:notify()
        logging.getLogger('uvicorn.error').info(
            '[PrayerRecitationRecovery] previous=%s current=%s rakah=%s confidence=%s countAdvanced=%s',
            before,self.machine.state,self.machine.rakah,self.rakah_confidence,next_count)
        if combined is not None:
            self.recovery_log[-1]['tilawahCombinedEvidence']=combined
            from tilawah_episode import close
            close(self,'RECOVERED_FROM_COMBINED_EVIDENCE')
        # Never concatenate fragments into a fictional current ASR query.
        return raw

    def fresh_rakah_query(self, raw, samples, window_start):
        # This is a non-mutating preview; run() remains the sole audio observer.
        boundary = self.recitation_boundary
        recovered_pending = (self.machine.state == 'STANDING_RECITATION'
            and self.next_occurrence_pending
            and self.standing_confidence == 'RECOVERED_FROM_RECITATION')
        if boundary is None or (self.machine.state != 'PRAYER_START' and not recovered_pending):
            return None
        from copy import deepcopy
        probe = deepcopy(self.evidence)
        probe.append(samples)
        # Compatible Azure + exact Quran already recovered this source-scoped
        # standing interval. A conservative initial locator HOLD must be retryable;
        # it must not require a second, invented Takbir or an energy-island edge.
        if recovered_pending and window_start < boundary:
            return None
        if not recovered_pending and (probe.island_start < boundary or probe.island_end <= boundary):
            return None
        words, hits = commands(raw)
        overlap = 0
        if window_start < self.evidence.previous_end and window_start < boundary:
            for n in range(min(len(words),len(self.evidence.previous_words)),0,-1):
                if self.evidence.previous_words[-n:] == words[:n]:
                    overlap = n
                    break
            if not overlap:
                return None  # overlapping correction cannot establish freshness
        fresh = words[overlap:]
        if len(fresh) < 2 or any(end > overlap for start,end,cue in hits):
            return None
        return ' '.join(fresh)

    def observe(self, session, raw, samples, window_start, window_end, isolated=None):
        upload_start = self.evidence.total
        self.evidence.append(samples)
        self.utterance.append(samples, self.evidence.total)
        # Keep rolling lexical history for diagnostics / next-rakah freshness,
        # but never let it consume the newest acoustic region. Only a source-
        # scoped decode (or exact primary reuse) may authorize a movement.
        from copy import deepcopy
        preview = deepcopy(self.evidence)
        _, diagnostic = preview.observe(raw, window_start, window_end)
        self.evidence.previous_words = preview.previous_words
        self.evidence.previous_end = preview.previous_end
        self.evidence.observation = preview.observation
        if diagnostic == 'ACCEPTED':
            diagnostic = 'SOURCE_ATTRIBUTION_REQUIRED'
        cues = self.utterance.accept(self.evidence, isolated) if isolated is not None else []
        if cues:
            diagnostic = 'SOURCE_CUE_CONFIRMED'
        if (diagnostic == 'TAKBIR_UTTERANCE_INDEPENDENCE_UNCONFIRMED'
                and self.machine.state in ('OFFLINE', 'ALIGNING_ROWS')):
            diagnostic = 'OPENING_REQUIRES_STANDALONE_TAKBIR'
        self.last_diagnostic = diagnostic
        return self.apply_cues(session, cues, upload_start)

    def apply_cues(self, session, cues, upload_start):
        self.last_evidence = []
        events = []
        for evidence in cues:
            evidence.update(session_id=session.session_id,
                sequence_number=session.continuous_audio_context.next_sequence-1,
                audio_context_epoch=session.continuous_audio_context.context_epoch,
                speechEnergyThreshold=self.evidence.speech_threshold,
                uploadedSampleStart=upload_start, uploadedSampleEnd=self.evidence.total)
            before = self.machine.state
            opening_text = evidence.get('spokenText', '')
            # A Takbir leaving standing at a known marker is an ambiguous
            # candidate; subsequent source-confirmed evidence resolves the posture.
            if (evidence['cue'] == 'TAKBIR' and before in ('OFFLINE', 'ALIGNING_ROWS')
                    and normalize(opening_text) != 'الله اكبر'):
                reason = 'OPENING_REQUIRES_STANDALONE_TAKBIR'
            elif (evidence['cue']=='TASLEEM' and before in ('GROUP_COMPLETE','PRAYER_COMPLETE')
                    and (evidence.get('source')!='AZURE_CONTINUOUS_ASR' or normalize(opening_text) in
                         ('السلام عليكم ورحمة الله','السلام عليكم ورحمة الله وبركاته') or
                         (self.context.event_driven and tasleem_phrase_count(opening_text)))
                    and self.tasleem_phrases.get(self.machine.group_index,(None,0))[1]==1
                    and evidence.get('sourceSampleStart',evidence['acousticIslandStart'])>=self.tasleem_phrases[self.machine.group_index][0]):
                reason='SUPPLEMENTARY_SPOKEN_TASLEEM'
            elif (evidence['cue']=='TASLEEM' and evidence.get('source')=='AZURE_CONTINUOUS_ASR'
                    and not (self.context.event_driven and tasleem_phrase_count(opening_text))
                    and normalize(opening_text) not in ('السلام عليكم ورحمة الله',
                                                       'السلام عليكم ورحمة الله وبركاته')):
                reason='TASLEEM_REQUIRES_COMPLETE_PHRASE'
            elif (evidence['cue']=='TASLEEM' and evidence.get('source')=='AZURE_CONTINUOUS_ASR'
                    and before not in ('OFFLINE','ALIGNING_ROWS','GROUP_COMPLETE','PRAYER_COMPLETE')):
                # A trusted ending establishes completion of the CURRENT group,
                # never the missing postures or the number actually performed.
                normal=(self.rakah_confidence=='SUPPORTED' and
                    ((not self.context.open_ended and before=='FINAL_TASHAHHUD') or
                     (self.context.open_ended and before in ('SUJUD_SECOND','POST_SUJUD_UNCERTAIN')
                      and self.machine.completed_rakahs==self.machine.rakah and self.machine.rakah>=1)))
                self.machine.state=('PRAYER_COMPLETE' if not self.context.event_driven and self.machine.group_index+1==len(self.context.groups)
                                    else 'GROUP_COMPLETE')
                self.machine.marker=None
                if self.context.event_driven:
                    self.machine.next_group_index=self.machine.group_index+1
                reason='TRANSITION' if normal else 'RECOVERED_FROM_TASLEEM'
                if not normal:
                    self.rakah_confidence='UNCERTAIN'
                    evidence['recovery']=dict(reason='COMPLETION_FROM_SOURCE_CONFIRMED_TASLEEM',
                        previousState=before,establishedState=self.machine.state,
                        lastConfirmedRakah=self.machine.rakah,performedRakahCountConfirmed=False,
                        retroactiveEvents=[])
            elif evidence['cue']=='TAKBIR' and before=='GROUP_COMPLETE':
                # The next group's independently confirmed opening anchors its
                # first rakah; it does not repair the previous group's history.
                self.rakah_confidence='SUPPORTED'
                reason=self.machine.apply(evidence['cue'])
                self.machine.marker=None
                self.standing_probe=None
                self.known_standing_boundary=None
                # Per-group rakah state resets above; the observed total remains
                # cumulative (or unknown) across groups, as in the baseline.
            elif (evidence['cue']=='TASMI' and evidence.get('source')=='AZURE_CONTINUOUS_ASR'
                    and before not in ('OFFLINE','ALIGNING_ROWS','GROUP_COMPLETE','PRAYER_COMPLETE')):
                if before=='STANDING_UP':
                    reason='STATE_HOLD'
                else:
                    self.machine.state,self.machine.marker='STANDING_UP',None
                    reason='TRANSITION' if before in ('BOWING','TILAWAH_PENDING') else 'RECOVERED_FROM_TASMI'
                    if before not in ('BOWING','TILAWAH_PENDING','PRAYER_START','STANDING_RECITATION'):
                        self.rakah_confidence='UNCERTAIN'
                    if reason=='RECOVERED_FROM_TASMI':
                        evidence['recovery']=dict(reason='RUKU_CUE_NOT_OBSERVED' if before in ('PRAYER_START','STANDING_RECITATION') else 'INTERMEDIATE_MOVEMENTS_NOT_OBSERVED',
                            previousState=before,establishedState='STANDING_UP',retroactiveEvents=[])
            elif evidence['cue']=='DUA' and self.context.event_driven:
                admitted=(evidence.get('source')=='AZURE_CONTINUOUS_ASR'
                    and evidence.get('qunootOpeningSegments')
                    and before in ('STANDING_UP','BOWING','PRAYER_START','STANDING_RECITATION')
                    and not getattr(self,'transport_gap_pending',False)
                    and self.context.dua_policy=='CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE')
                if admitted:
                    self.machine.state='DUA'
                    reason='TRANSITION' if before=='STANDING_UP' else 'RECOVERED_FROM_DUA'
                    if reason=='RECOVERED_FROM_DUA':
                        evidence['recovery']=dict(reason='STRONG_NIGHT_QUNOOT_OPENING',
                            previousState=before,establishedState='DUA',retroactiveEvents=[])
                else:reason='CONTEXTUAL_DUA_REQUIRES_SUPPORTED_OPENING'
            elif evidence['cue']=='DUA' and self.rakah_confidence!='SUPPORTED':
                reason='DUA_REQUIRES_SUPPORTED_RAKAH'
            elif before=='DUA' and (evidence['cue']=='SUJUD_DHIKR' or
                    (evidence['cue']=='TAKBIR' and self.standing_confidence=='UNCERTAIN')):
                # Spoken prostration evidence contradicts continued standing,
                # but cannot determine first/second Sujud after missed cues.
                reason='AMBIGUOUS_POSTURE_CUE_OBSERVED'
            elif before=='DUA' and evidence['cue']=='TASLEEM' and self.standing_confidence=='UNCERTAIN':
                self.machine.state='TASLEEM_OBSERVED';reason='TRANSITION'
            elif evidence['cue']=='TAKBIR' and before in ('TILAWAH_PENDING','TILAWAH_SUJUD'):
                # Once the accepted pair has opened its check, a further fresh
                # movement cue supersedes it without inventing a known posture.
                from tilawah_episode import _valid
                episode=_valid(self,session)
                if episode and episode['phase']=='READY':
                    self.machine.state='POST_SUJUD_UNCERTAIN';self.machine.marker=None
                else:self.machine.state='TILAWAH_PENDING'
                reason='AMBIGUOUS_POSTURE_CUE_OBSERVED'
            elif evidence['cue']=='TASMI' and before in ('SUJUD_SECOND','MIDDLE_TASHAHHUD','POST_SUJUD_UNCERTAIN'):
                # A distinctive current rising phrase may recover posture even
                # when both standing and bowing cues were lost. Never count a
                # rakah or invent the missing intermediate movements.
                self.machine.state='STANDING_UP'
                self.rakah_confidence='UNCERTAIN'
                reason='TRANSITION'
            elif (self.rakah_confidence!='SUPPORTED' and evidence['cue']=='TAKBIR'
                    and before in ('SUJUD_SECOND','MIDDLE_TASHAHHUD','GROUP_COMPLETE')):
                # Count uncertainty does not prevent a known sitting->standing
                # posture change. After second Sujud the sitting/standing
                # alternatives remain ambiguous; emit spoken cue, no ordinal.
                self.machine.state='PRAYER_START' if before=='MIDDLE_TASHAHHUD' else 'POST_SUJUD_UNCERTAIN'
                reason='TRANSITION'
            elif self.rakah_confidence!='SUPPORTED' and evidence['cue']=='TASLEEM' and before in ('POST_SUJUD_UNCERTAIN','TASLEEM_OBSERVED','SUJUD_SECOND','MIDDLE_TASHAHHUD'):
                self.machine.state='TASLEEM_OBSERVED'
                reason='TRANSITION' # spoken ending evidence, NOT counted completion
            elif self.rakah_confidence!='SUPPORTED' and evidence['cue']=='TAKBIR' and before=='POST_SUJUD_UNCERTAIN':
                reason='AMBIGUOUS_POSTURE_CUE_OBSERVED' # no invented posture/count
            else:
                reason = self.machine.apply(evidence['cue'])
            if self.context.event_driven:
                if reason=='RECOVERED_FROM_TASLEEM' or self.rakah_confidence!='SUPPORTED':
                    self.observed_rakah_total=None
                if (before=='SITTING_BETWEEN' and self.machine.state=='SUJUD_SECOND'
                        and reason=='TRANSITION' and self.observed_rakah_total is not None):
                    self.observed_rakah_total+=1
            if (reason == 'TRANSITION' and evidence['cue'] == 'TASMI'
                    and before in ('PRAYER_START', 'STANDING_RECITATION','SUJUD_SECOND','MIDDLE_TASHAHHUD','POST_SUJUD_UNCERTAIN')):
                reason = 'RECOVERED_FROM_TASMI'
                evidence['recovery'] = dict(reason='STANDING_AND_RUKU_CUES_NOT_OBSERVED' if before in ('SUJUD_SECOND','MIDDLE_TASHAHHUD','POST_SUJUD_UNCERTAIN') else 'RUKU_CUE_NOT_OBSERVED',
                    previousState=before, establishedState='STANDING_UP',
                    retroactiveEvents=[])
            self.last_evidence.append(dict(evidence, previousState=before,
                                          state=self.machine.state, decision=reason))
            from tilawah_episode import accepted_cue
            accepted_cue(self, session, before, evidence, reason)
            self.utterance.last['transitionDecision'] = reason
            if reason=='SUPPLEMENTARY_SPOKEN_TASLEEM':
                evidence['supplementarySpokenTasleem']=True
                self.tasleem_phrases[self.machine.group_index]=(evidence['acousticIslandEnd'],2)
                if self.machine.state=='GROUP_COMPLETE':
                    self.speech_completed_group=self.machine.group.identity
                    self.speech_post_floor=evidence['sourceSampleEnd']
                    self.speech_post_blocked=False
                self.commit_cue(evidence)
                event=self.event(session,before,evidence)
                event['eventType']='MOVEMENT' # spoken cue only; completion remains one-time
                events.append(event)
                continue
            if reason != 'TRANSITION':
                self.last_diagnostic = reason
            if reason in ('TRANSITION', 'RECOVERED_FROM_TASMI','RECOVERED_FROM_TASLEEM','RECOVERED_FROM_DUA','AMBIGUOUS_POSTURE_CUE_OBSERVED') or (reason == 'STATE_HOLD' and evidence['cue'] == 'TAHMID'):
                self.weak_quran_updates=0
                recovered = reason == 'RECOVERED_FROM_TASMI'
                self.standing_confidence=('UNCERTAIN' if reason in ('AMBIGUOUS_POSTURE_CUE_OBSERVED','RECOVERED_FROM_TASLEEM') or self.machine.state in ('POST_SUJUD_UNCERTAIN','TILAWAH_PENDING','TASLEEM_OBSERVED') else
                    'RECOVERED_FROM_TASMI' if recovered else 'SUPPORTED')
                self.sync.set_sync_status('prayer','UNCERTAIN' if self.standing_confidence=='UNCERTAIN' or self.rakah_confidence!='SUPPORTED' else 'SUPPORTED',
                    reason,'PRAYER_STATE')
                if self.machine.quran_allowed():
                    if self.machine.state == 'PRAYER_START':
                        self.recitation_generation+=1
                        self.standing_probe=None
                        self.recitation_phase='EXPECTING_FATIHA'
                        self.quran_expectation=None
                        self.quran_observations=[]
                        self.sync.set_sync_status('quran','NOT_APPLICABLE' if self.expected_recitation()=='SILENT' else 'UNKNOWN',
                            'EXPECTED_SILENT_RECITATION' if self.expected_recitation()=='SILENT' else 'NEW_RAKAH','PRAYER_STATE')
                    elif before in ('TILAWAH_PENDING','TILAWAH_SUJUD'):
                        self.quran_audio_floor=evidence['acousticIslandEnd'];self.recitation_boundary=None
                        self.next_occurrence_pending=False;self.recitation_phase='SUBSEQUENT_RECITATION'
                        self.sync.set_sync_status('quran','SUPPORTED','TILAWAH_CURSOR_RETAINED','PRAYER_STATE')
                else:
                    if self.machine.state in ('BOWING','STANDING_UP'):
                        self.recitation_generation+=1
                        self.quran_expectation=None;self.quran_observations=[];self.standing_probe=None
                    self.recitation_phase='TILAWAH_PAUSE' if self.machine.state.startswith('TILAWAH') else 'NOT_STANDING' 
                    self.sync.set_sync_status('quran','NOT_APPLICABLE','CONFIRMED_MOVEMENT','PRAYER_STATE')
                if self.rakah_confidence!='SUPPORTED' or self.standing_confidence=='UNCERTAIN':
                    evidence.update(rakahConfidence=self.rakah_confidence,lastConfirmedRakah=self.machine.rakah,postureConfidence=self.standing_confidence)
                self.commit_cue(evidence)
                if evidence['cue']=='TASLEEM' and self.machine.state in ('GROUP_COMPLETE','PRAYER_COMPLETE'):
                    self.tasleem_phrases[self.machine.group_index]=(evidence['acousticIslandEnd'],
                        tasleem_phrase_count(opening_text) if self.context.event_driven else 1)
                    if self.machine.state=='GROUP_COMPLETE' and self.tasleem_phrases[self.machine.group_index][1]>=2:
                        self.speech_completed_group=self.machine.group.identity
                        self.speech_post_floor=evidence['sourceSampleEnd']
                        self.speech_post_blocked=False
                self.known_standing_boundary=(dict(state=self.machine.state,rakah=self.machine.rakah,
                    group=self.machine.group_index,generation=self.recitation_generation,source_end=self.evidence.last_cue_end)
                    if (self.machine.state in ('SUJUD_SECOND','MIDDLE_TASHAHHUD')
                        or self.context.event_driven and self.machine.state in ('POST_SUJUD_UNCERTAIN','FINAL_TASHAHHUD'))
                    and self.rakah_confidence=='SUPPORTED' else None)
                if self.standing_probe is not None and self.standing_probe['start']<evidence['acousticIslandEnd']:
                    self.standing_probe=None # common path: Azure overrides commit_cue
                from tilawah_episode import activate_primary
                activate_primary(self,session)
                events.append(self.event(session, before, evidence))
                if (reason == 'TRANSITION' and self.machine.state == 'PRAYER_START'
                        and before in ('OFFLINE', 'ALIGNING_ROWS', 'SUJUD_SECOND', 'MIDDLE_TASHAHHUD', 'GROUP_COMPLETE')):
                    self.recitation_boundary = evidence['acousticIslandEnd']
                    self.quran_audio_floor = evidence['acousticIslandEnd']
                    self.next_occurrence_pending = before not in ('OFFLINE','ALIGNING_ROWS')
        return events

    def commit_cue(self, evidence):
        self.utterance.commit(self.evidence, evidence)

    def note_quran_result(self, session, raw, messages):
        total=self.evidence.total;previous=self.quran_activity_total
        self.quran_activity_total=total
        # New admitted voiced samples, not an old rolling hypothesis or elapsed
        # posture time. Reuse the existing 180ms substantial-island criterion
        # and three-update uncertainty gate; energy never proves Quran words.
        # Quran activity/islands are local to admitted Quran PCM. Azure cue
        # offsets are in capture time; compare them on the same sample clock.
        cue_floor=max(0,self.evidence.last_cue_end-(getattr(self,'quran_origin',0) or 0))
        voiced_floor=max(previous,self.evidence.island_start,cue_floor)
        fresh_activity=total>previous and self.evidence.island_end-voiced_floor>=2880
        if not self.machine.quran_allowed():
            self.weak_quran_updates=0
            return
        observed=[m for m in messages if m.get('surah') and m.get('safety')=='SAFE_TO_DISPLAY']
        tracker=session.word_progress
        preview=any(m.get('quranPreviewVersion')==1 and m.get('quranPreviewPhase')=='UPDATE'
            and m.get('safety')=='SAFE_TO_DISPLAY' and m.get('text') for m in messages)
        if any(m.get('quranPreviewPhase')=='CANCEL' for m in messages) and not observed:
            self.quran_location_status='UNRESOLVED'
        if preview and not observed:
            self.weak_quran_updates=0
            self.quran_location_status='PENDING'
            self.sync.set_sync_status('quran','SUPPORTED','CANONICAL_TEXT_LOCATION_PENDING','QURAN_CAPTION')
            return # Text support never enters the located-Quran recovery observations.
        gaps=any(row.get('event') in ('RECOVERY_UNCERTAIN_HOLD','CURSOR_HOLD','FORWARD_SYNC_UNCERTAIN')
                 for row in getattr(tracker,'trace',[]))
        if observed:
            self.quran_location_status='CONFIRMED'
            self.weak_quran_updates=0
            self.sync.set_sync_status('quran','SUPPORTED',
                'BOUNDED_CONTEXT_RECOVERY' if any(m.get('context_inferred_word_indices') for m in observed) else 'QURAN_POSITION_OBSERVED','QURAN_TRACKER')
            source=getattr(tracker,'_source',None)
            if source:
                origin=getattr(self,'quran_origin',0)
                if origin is not None:
                    # Quran buffers may reset at verified pauses. SDK offsets
                    # remain continuous: retain both clocks, never compare a
                    # buffer-local sample coordinate with a capture coordinate.
                    buffer_origin=max(0,self.evidence.total-source['retained_source_length_samples'])
                    bridge=getattr(self,'bridge',None)
                    stream_epoch=bridge.identity[2] if bridge is not None else source['audio_context_epoch']
                    row=dict(start=origin+buffer_origin+source['inference_window_start_sample'],
                        end=origin+buffer_origin+source['inference_window_end_sample'],
                        words=normalize(raw).split(),epoch=stream_epoch,
                        quranBufferEpoch=source['audio_context_epoch'],rakah=self.machine.rakah,generation=self.recitation_generation)
                    self.quran_observations.append(row);self.quran_observations=self.quran_observations[-32:]
                    db=session.environment['AYAH_WORDS'];key=(tracker.surah,tracker.ayah)
                    if key in db:
                        floor=tracker.last_emitted_offset.get(key,-1); upcoming=[]
                        for a in range(key[1],key[1]+3):
                            if (key[0],a) not in db:break
                            upcoming+=db[key[0],a][0][floor+1 if a==key[1] else 0:]
                        self.quran_expectation=dict(row,words=upcoming[:12]) if upcoming else None
                    # Positive context must be newly supported at actual Quran
                    # positions in THIS decoded interval, not nearby weak speech.
                    supported=0;literal=False;raw_indices=[]
                    for message in observed:
                        mk=(message.get('surah'),message.get('ayah'))
                        if mk not in db:continue
                        start=message.get('matched_start_word',0);stop=message.get('matched_end_word',0)
                        inferred=set(message.get('context_inferred_word_indices',[]))
                        current={pos['canonical_word_index'] for rec in message.get('evidence_records',[])
                            if rec.get('sequence_number')==source['sequence_number']
                            for pos in rec.get('matched_canonical_positions',[]) if (pos['surah'],pos['ayah'])==mk}
                        current-={*inferred,*message.get('historically_recovered_word_indices',[])}
                        raw_indices += [pos.get('original_normalized_token_index') for rec in message.get('evidence_records',[])
                            if rec.get('sequence_number')==source['sequence_number'] for pos in rec.get('matched_canonical_positions',[])
                            if pos['canonical_word_index'] in current and type(pos.get('original_normalized_token_index')) is int]
                        supported+=len(current)
                        literal=literal or any(db[mk][0][j:j+2]==['الله','اكبر'] and {j,j+1}<=current
                            for j in range(start,max(start,stop-1)))
                    row['takbir_supported']=literal and len(row['words'])>=4
                    row['takbir_prefix_context']=supported>=4 and bool(self.quran_expectation and
                        self.quran_expectation['words'][:2]==['الله','اكبر'])
                    row['movement_takbir_tail']=(supported>=4 and row['words'][-2:]==['الله','اكبر'] and
                        bool(raw_indices) and max(raw_indices)<len(row['words'])-2)
        elif any(r.get('classification')=='EXACT_NEW_AUDIO_REPEAT' and
                r.get('source',{}).get('sequence_number')==getattr(tracker,'_source',{}).get('sequence_number')
                and r.get('source',{}).get('session_id')==getattr(tracker,'_source',{}).get('session_id')
                and r.get('source',{}).get('audio_context_epoch')==getattr(tracker,'_source',{}).get('audio_context_epoch')
                for r in getattr(tracker,'repetition_history',[])):
            self.weak_quran_updates=0
            self.sync.set_sync_status('quran','SUPPORTED','CURRENT_POSITION_REPETITION_CONFIRMED','QURAN_TRACKER')
        elif any(m.get('safety')=='SAFE_TO_DISPLAY' and m.get('decision')=='BASMALA_DISPLAY' for m in messages):
            self.weak_quran_updates=0
            self.sync.set_sync_status('quran','SUPPORTED','BASMALA_OPENING_OBSERVED','QURAN_TRACKER')
        elif fresh_activity and self.expected_recitation()!='SILENT':
            # A retained hypothesis/hold is not new unresolved recitation.
            # After a completed Fatiha there is no expected next Quran span
            # until an accepted opening or an existing scoped cross-surah
            # candidate supplies that context. This does NOT accept Ameen,
            # clear a warning, or certify any Quran position.
            coordinator=getattr(self,'ameen',None)
            pending=getattr(tracker,'pending_cross_surah',None)
            pending_source=getattr(tracker,'_pending_cross_source',None)
            source=getattr(tracker,'_source',None)
            next_context=bool(pending and pending.get('surah')!=1 and pending_source and source
                and all(pending_source.get(k)==source.get(k) for k in ('session_id','audio_context_epoch')))
            if (self.recitation_phase=='AFTER_FATIHA' and not self.quran_expectation
                    and not (coordinator and coordinator.closed) and not next_context
                    and getattr(self,'quran_location_status',None)!='UNRESOLVED'):
                self.weak_quran_updates=0
                return
            key=(tracker.surah,tracker.ayah);db=session.environment['AYAH_WORDS']
            end=tracker.last_emitted_offset.get(key,-1)+1
            words=normalize(raw).split()
            if (words and key in db and len(words)<=end
                    and words==db[key][0][end-len(words):end]):
                self.weak_quran_updates=0
                return
            self.weak_quran_updates+=1
            if self.weak_quran_updates<3:return
            self.sync.set_sync_status('quran','UNCERTAIN','UNRESOLVED_QURAN_EVIDENCE','QURAN_RECOVERY')
            if gaps:self.recitation_phase='UNCERTAIN_RECITATION'
        else:
            self.weak_quran_updates=0
        # Empty/silent results and ordinary pauses do not manufacture failures.

    def confirm_recitation(self, session, messages, markers):
        events = []
        # Matching evidence can identify recitation, but never movement cues.
        observed = [m for m in messages if m.get('safety') == 'SAFE_TO_DISPLAY'
                    and m.get('text') and m.get('decision') != 'BASMALA_DISPLAY'
                    and m.get('surah') is not None
                    and not m.get('context_inferred_word_indices')
                    and not m.get('historically_recovered_word_indices')]
        if observed and self.machine.state == 'PRAYER_START':
            before = self.machine.state
            self.machine.apply('RECITATION')
            self.recitation_boundary = None
            events.append(self.event(session, before, dict(cue='RECITATION', source='QURAN_POSITION_OBSERVED')))
        if observed and self.machine.state == 'STANDING_RECITATION':
            tracker=getattr(session,'word_progress',None)
            db=getattr(session,'environment',{}).get('AYAH_WORDS',{})
            fatiha_done=bool(tracker and (1,7) in db and tracker.last_emitted_offset.get((1,7),-1)==len(db[1,7][0])-1)
            # Recovery-scoped display prefixes deliberately stay unconfirmed.
            # Reaching the last suffix word cannot turn that display context
            # into proof of completed recitation. Ordinary compensation retains
            # its existing confirmed-position bookkeeping and behavior.
            if fatiha_done and (tracker.contextual_gap_recovered.get((1,7),set())
                               - tracker.confirmed.get((1,7),set())):
                fatiha_done=False
            if any(m.get('surah')==1 for m in observed):
                self.recitation_phase=('AFTER_FATIHA' if any(m.get('surah')==1 and m.get('ayah')==7 and
                    (m.get('ayahComplete') or fatiha_done) for m in observed) else 'FATIHA')
            else:
                self.recitation_phase='SUBSEQUENT_RECITATION'
            if fatiha_done:self.quran_expectation=None
            for m in observed:
                key = (m.get('surah'), m.get('ayah'))
                if key in markers and m.get('matched_end_word', 0) >= markers[key]:
                    self.machine.marker = key
                elif key != self.machine.marker:
                    self.machine.marker = None
        from tilawah_episode import confirmed_marker
        confirmed_marker(self, session, messages, markers)
        return events

    def run(self, session, raw, samples, window_start, window_end, messages, markers, isolated=None):
        events = self.observe(session,raw,samples,window_start,window_end,isolated)
        return events + self.confirm_recitation(session,messages,markers)

    def event(self, session, before, evidence):
        state = self.machine.state
        text = evidence.get('spokenText', '') if evidence.get('source') in ('PRIMARY_ASR', 'FASTCONFORMER_UTTERANCE_ASR', 'AZURE_CONTINUOUS_ASR') else ''
        if evidence.get('source') == 'AZURE_CONTINUOUS_ASR':
            text = azure_caption_text(text)
        kind = ('DUA' if state == 'DUA' or before == 'DUA' else
                'TILAWAH' if state.startswith('TILAWAH') or before.startswith('TILAWAH') else
                'COMPLETION' if state in ('GROUP_COMPLETE', 'PRAYER_COMPLETE') else 'MOVEMENT')
        packet = dict(action='SHOW_INFO', currentState=state, text=text,
                    safety='SAFE_TO_DISPLAY' if text else 'DO_NOT_DISPLAY',
                    visible=bool(text), presentationLayer='TEMPORARY_PHRASE',
                    durationMs=3500, clearPolicy='LOCAL_MESSAGE_TOKEN',
                    mode='PRAYER', contractVersion=2,
                    broadcastIntent=self.context.broadcast_intent,
                    displayType='PRAYER_EVENT', eventType=kind, previousState=before,
                    prayerName=self.context.prayer_name, groupId=self.machine.group.identity,
                    groupIndex=self.machine.group_index + 1, rakah=self.machine.rakah,
                    evidence=evidence)
        if self.context.open_ended:
            packet.update(structureMode='OPEN_ENDED',groupType='UNCLASSIFIED',
                observedRakahTotal=self.observed_rakah_total,rakahConfidence=self.rakah_confidence)
        if self.context.event_driven and state=='GROUP_COMPLETE':
            packet['nextGroupIndex']=(self.machine.next_group_index if self.machine.next_group_index is not None else self.machine.group_index+1)+1
        # Session-owned transcript survives authenticated transport replacement.
        # Only an actually accepted DUA entry opens it; observations cannot.
        if state == 'DUA' and before != 'DUA' and evidence.get('cue') == 'DUA':
            segments=evidence.get('qunootOpeningSegments')
            text = (' '.join(azure_caption_text(row['text']).strip() for row in segments)
                    if segments else azure_caption_text(evidence.get('qunootOpeningText', text)))
            text = text.strip() # Display whitespace only; raw speech stays in evidence.
            packet['text'] = text
            self.dua_transcript = dict(
                identity=f'{session.session_id}:dua:{self.machine.group_index}:{self.recitation_generation}:{evidence["sourceSampleStart"]}',
                index=0, text=text, group=self.machine.group_index, rakah=self.machine.rakah,
                confirmed='' if evidence.get('qunootProvisional') else text,
                provisional=text if evidence.get('qunootProvisional') else '',
                provisional_key=(evidence.get('azureRecognizerEpoch',evidence['audio_context_epoch']),evidence.get('resultId'),evidence['sourceSampleStart'])
                    if evidence.get('qunootProvisional') else None,
                partial_end=evidence['sourceSampleEnd'], publish_end=evidence['sourceSampleEnd'],
                admission_state=before if evidence.get('qunootProvisional') else None)
            packet.update(duaTranscriptPhase='START')
        elif before == 'DUA' and state != 'DUA' and getattr(self, 'dua_transcript', None):
            packet.update(duaTranscriptId=self.dua_transcript['identity'],
                          duaSegmentIndex=self.dua_transcript['index'], duaTranscriptPhase='END')
            self.dua_transcript = None
        if packet.get('duaTranscriptPhase') == 'START':
            packet.update(duaTranscriptId=self.dua_transcript['identity'], duaSegmentIndex=0,
                          presentationLayer='DUA_TRANSCRIPT', durationMs=0,
                          clearPolicy='CONFIRMED_DUA_EXIT')
            self._dua_snapshot(packet, evidence)
        speech = getattr(self, 'speech_transcript', None)
        if speech:
            packet.update(speechTranscriptId=speech['identity'],
                          speechSegmentIndex=speech['index'], speechTranscriptPhase='END')
            self.speech_transcript = None
        if state == 'PRAYER_COMPLETE' and before != state and not self.context.open_ended:
            self.speech_post_floor = evidence['sourceSampleEnd']
            self.speech_post_blocked = False
        return packet

    def confirm_general_speech_completion(self, session, group_id, revision, generation, service):
        # Authenticated caller holds owner/state locks. This is presentation
        # intent only: never manufacture prayer completion or alter counts.
        if (not self.context.open_ended or self.machine.state != 'GROUP_COMPLETE'
                or group_id != self.machine.group.identity or type(revision) is not int
                or revision != self.revision or generation != service.generation
                or getattr(self, 'speech_confirmation', None) is not None
                or service.closed or service.error or service.bridge.closed
                or service.bridge.error or not service.source_bound
                or getattr(self, 'transport_gap_pending', False)):
            raise ValueError('SPEECH_COMPLETION_CONTEXT_CONFLICT')
        self.speech_confirmation = (group_id, revision)
        # Exclude all PCM already admitted at confirmation, not just the last
        # SDK callback. This is a server source floor, not a microphone timestamp.
        # Recovery retains it; no cross-machine clock comparison is made.
        self.speech_post_floor = service.bridge.fed
        self.speech_post_blocked = False
        return dict(success=True, speechPhase='POST_PRAYER', groupId=group_id,
                    revision=revision, transportGeneration=generation,
                    sourceSampleFloor=self.speech_post_floor)

    def general_speech_segment(self, session, evidence):
        state = self.machine.state
        if state in ('OFFLINE', 'ALIGNING_ROWS') and not getattr(self, 'speech_pre_blocked', False):
            phase, floor = 'PRE_PRAYER', -1
        elif (state == 'PRAYER_COMPLETE' and not self.context.open_ended
              or state == 'GROUP_COMPLETE' and
              (getattr(self, 'speech_completed_group', None) == self.machine.group.identity
               or self.context.open_ended and
               getattr(self, 'speech_confirmation', (None,))[0] == self.machine.group.identity)):
            phase, floor = 'POST_PRAYER', getattr(self, 'speech_post_floor', None)
            if floor is None or getattr(self, 'speech_post_blocked', False): return None
        else: return None
        if evidence['sourceSampleStart'] < floor: return None
        text = azure_caption_text(evidence['spokenText']).strip()
        if not text or len(text) > 65536: return None
        old = getattr(self, 'speech_transcript', None)
        rollover = (not old or old['phase'] != phase or old['index'] >= 8191
                    or len(old['text']) + 1 + len(text) > 65536)
        if rollover:
            old = dict(identity=f'{session.session_id}:speech:{phase}:{evidence["audio_context_epoch"]}:{evidence["sourceSampleStart"]}',
                       index=0, text=text, phase=phase)
            self.speech_transcript = old
        else:
            old['index'] += 1
            old['text'] += ' ' + text
        return dict(action='SHOW_INFO', eventType='SHOW_INFO', displayType='GENERAL_SPEECH',
                    contractVersion=2, presentationLayer='GENERAL_SPEECH_TRANSCRIPT',
                    speechPhase=phase, speechTranscriptId=old['identity'],
                    speechSegmentIndex=old['index'], speechTranscriptPhase='START' if rollover else 'UPDATE',
                    text=old['text'], durationMs=0, clearPolicy='CONFIRMED_SPEECH_EXIT',
                    safety='SAFE_TO_DISPLAY', visible=True, evidence=evidence)

    def dua_segment(self, session, evidence):
        # Caller holds the existing state/publication locks, after source/dedup
        # validation. Never infer words or advance the Quran/prayer machine.
        transcript = getattr(self, 'dua_transcript', None)
        if (not transcript or self.machine.state != 'DUA'
                or transcript['group'] != self.machine.group_index
                or transcript['rakah'] != self.machine.rakah):
            return None
        segment = azure_caption_text(evidence['spokenText']) if evidence.get('source') == 'AZURE_CONTINUOUS_ASR' else evidence['spokenText']
        confirmed = (transcript['confirmed'] + ' ' + segment.strip()).strip()
        key=(evidence.get('azureRecognizerEpoch',evidence['audio_context_epoch']),evidence.get('resultId'),evidence['sourceSampleStart'])
        clear=(key==transcript['provisional_key'] or not transcript['provisional_key']
            or evidence['sourceSampleEnd']>=transcript['provisional_key'][2])
        provisional='' if clear else transcript['provisional']
        text = (confirmed + ' ' + provisional).strip()
        # Same finite budget on both ends; retain confirmed text if exhausted.
        if len(text) > 65536 or (len(transcript['text'])>=65536 and not transcript['provisional']) or transcript['index'] >= 8191:
            return None
        transcript['confirmed']=confirmed
        if clear:
            transcript.update(provisional='',provisional_key=None)
        transcript['admission_state']=None
        transcript['text'] = text
        transcript['index'] += 1
        packet = self.event(session, 'DUA', evidence)
        packet.update(text=text, duaTranscriptId=transcript['identity'],
                      duaSegmentIndex=transcript['index'], duaTranscriptPhase='UPDATE',
                      presentationLayer='DUA_TRANSCRIPT', durationMs=0,
                      clearPolicy='CONFIRMED_DUA_EXIT')
        self._dua_snapshot(packet, evidence)
        return packet

    def _dua_snapshot(self, packet, evidence):
        t=self.dua_transcript
        packet.update(duaSnapshotVersion=1,duaConfirmedText=t['confirmed'],
            duaProvisionalText=t['provisional'],duaSourceEpoch=evidence.get('azureRecognizerEpoch',evidence['audio_context_epoch']))

    def dua_partial(self, session, evidence):
        """Replace only the uncommitted suffix; never mutate Quran/count or commit a cue."""
        t=getattr(self,'dua_transcript',None)
        if (not t or self.machine.state!='DUA' or t['group']!=self.machine.group_index
                or t['rakah']!=self.machine.rakah or t['index']>=8190):return None
        # Reserve the last protocol revision for final reconciliation/recovery.
        key=(evidence.get('azureRecognizerEpoch',evidence['audio_context_epoch']),evidence['resultId'],evidence['sourceSampleStart'])
        end=evidence['sourceSampleEnd']
        old=t['provisional_key']
        if old and (key[0]<old[0] or (key==old and end<t['partial_end'])
                or (key!=old and key[2]<t['partial_end'])):return None
        value=azure_caption_text(evidence['spokenText']).strip()
        text=(t['confirmed']+' '+value).strip()
        if not value or len(text)>65536 or (key==old and value==t['provisional']):return None
        # At most one update per 100 ms of newly admitted SDK source progress.
        if end-t['publish_end']<1600:return None
        t.update(provisional=value,provisional_key=key,partial_end=end,publish_end=end,text=text,index=t['index']+1)
        packet=self.event(session,'DUA',evidence)
        packet.update(text=text,duaTranscriptId=t['identity'],duaSegmentIndex=t['index'],
            duaTranscriptPhase='UPDATE',presentationLayer='DUA_TRANSCRIPT',durationMs=0,
            clearPolicy='CONFIRMED_DUA_EXIT')
        self._dua_snapshot(packet,evidence)
        return packet

    def invalidate_dua_provisional(self, session, evidence):
        """Retract only an owned NoMatch suffix; do not revoke DUA admission."""
        t=getattr(self,'dua_transcript',None)
        # Keep the last revision available for an authoritative final/recovery.
        if not t or not t['provisional'] or self.machine.state!='DUA' or t['index']>=8190:return None
        t.update(provisional='',provisional_key=None,text=t['confirmed'],index=t['index']+1)
        packet=self.event(session,'DUA',evidence)
        packet.update(text=t['text'],duaTranscriptId=t['identity'],duaSegmentIndex=t['index'],
            duaTranscriptPhase='UPDATE',duaProvisionalInvalidated=True,
            presentationLayer='DUA_TRANSCRIPT',durationMs=0,
            clearPolicy='CONFIRMED_DUA_EXIT',safety='SAFE_TO_DISPLAY',visible=True)
        self._dua_snapshot(packet,evidence)
        return packet

    def discard_dua_provisional(self, session, evidence):
        """Drop old-source speculation on recovery or an authoritative opening retraction."""
        t=getattr(self,'dua_transcript',None)
        if not t or not t['provisional']:return None
        if not t['confirmed'] and t['admission_state']:
            self.machine.state=t['admission_state']
            packet=self.event(session,'DUA',evidence)
            packet.update(text='',visible=False,safety='DO_NOT_DISPLAY',eventType='DUA',
                duaAdmissionRevoked=True,presentationLayer='DUA_TRANSCRIPT',durationMs=0,
                clearPolicy='CONFIRMED_DUA_EXIT')
            return packet
        t.update(provisional='',provisional_key=None,text=t['confirmed'],index=t['index']+1)
        packet=self.event(session,'DUA',evidence)
        packet.update(text=t['text'],duaTranscriptId=t['identity'],duaSegmentIndex=t['index'],
            duaTranscriptPhase='UPDATE',presentationLayer='DUA_TRANSCRIPT',durationMs=0,
            clearPolicy='CONFIRMED_DUA_EXIT',safety='SAFE_TO_DISPLAY',visible=True)
        self._dua_snapshot(packet,evidence)
        return packet
