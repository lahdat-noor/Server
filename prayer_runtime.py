"""Session-owned Prayer State adapter. No Quran matching or audio-window changes.

GP1 transition order is extended from milestone 1; raw rolling evidence is
conservatively held when a new utterance cannot be distinguished from old audio.
"""
from dataclasses import dataclass
import re
import unicodedata
import numpy as np
from prayer_core import PrayerSession as GP1Session, State as GP1State, Cue as GP1Cue
from prayer_utterance import UtteranceAudio


def normalize(text):
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    text = text.translate(str.maketrans('أإآٱ', 'اااا')).replace('ـ', '')
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())


PHRASES = (
    ('سمع الله لمن حمده ربنا ولك الحمد', 'TASMI'),
    ('السلام عليكم ورحمة الله وبركاته', 'TASLEEM'),
    ('السلام عليكم ورحمة الله', 'TASLEEM'), ('السلام عليكم', 'TASLEEM'),
    ('سمع الله لمن حمده', 'TASMI'), ('الله اكبر', 'TAKBIR'),
    ('ربنا ولك الحمد', 'TAHMID'), ('ربنا لك الحمد', 'TAHMID'),
    ('سبحان ربي الاعلى', 'SUJUD_DHIKR'),
    ('اللهم اهدنا فيمن هديت', 'DUA'), ('اللهم انا نستعينك', 'DUA'),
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

    @property
    def group(self):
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
        elif cue == 'DUA' and old == 'STANDING_UP' and self.group.section == 'witr' and self.rakah == self.group.count and self.context.dua_policy != 'DISABLED':
            self.state = 'DUA'
        elif cue == 'SUJUD_DHIKR' and old == 'TILAWAH_PENDING':
            self.state = 'TILAWAH_SUJUD'
        elif cue == 'TASLEEM' and old == 'FINAL_TASHAHHUD':
            self.state = 'PRAYER_COMPLETE' if self.group_index + 1 == len(self.context.groups) else 'GROUP_COMPLETE'
        elif cue == 'TAKBIR':
            if old in ('OFFLINE', 'ALIGNING_ROWS'):
                self.rakah, self.state = 1, 'PRAYER_START'
            elif old == 'GROUP_COMPLETE':
                self.group_index += 1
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
                if self.rakah == self.group.count:
                    self.state = 'FINAL_TASHAHHUD'
                elif self.rakah == 2 and self.context.prayer_name in ('Dhuhr', 'Asr', 'Maghrib', 'Isha'):
                    self.state = 'MIDDLE_TASHAHHUD'
                else:
                    self.rakah += 1
                    self.state = 'PRAYER_START'
            elif old == 'MIDDLE_TASHAHHUD':
                self.rakah += 1
                self.state = 'PRAYER_START'
            elif old == 'TILAWAH_SUJUD':
                self.state, self.marker = 'STANDING_RECITATION', None
            else:
                return 'INVALID_PREDECESSOR'
            if self.state not in ('TILAWAH_PENDING', 'TILAWAH_SUJUD'):
                self.marker = None
        else:
            return 'INVALID_PREDECESSOR'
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

    def fresh_rakah_query(self, raw, samples, window_start):
        # This is a non-mutating preview; run() remains the sole audio observer.
        boundary = self.recitation_boundary
        if boundary is None or self.machine.state != 'PRAYER_START':
            return None
        from copy import deepcopy
        probe = deepcopy(self.evidence)
        probe.append(samples)
        if probe.island_start < boundary or probe.island_end <= boundary:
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
            # candidate; require subsequent Sujud dhikr before announcing Sujud.
            if (evidence['cue'] == 'TAKBIR' and before in ('OFFLINE', 'ALIGNING_ROWS')
                    and normalize(opening_text) != 'الله اكبر'):
                reason = 'OPENING_REQUIRES_STANDALONE_TAKBIR'
            else:
                reason = self.machine.apply(evidence['cue'])
            if (reason == 'TRANSITION' and evidence['cue'] == 'TASMI'
                    and before in ('PRAYER_START', 'STANDING_RECITATION')):
                reason = 'RECOVERED_FROM_TASMI'
                evidence['recovery'] = dict(reason='RUKU_CUE_NOT_OBSERVED',
                    previousState=before, establishedState='STANDING_UP',
                    retroactiveEvents=[])
            self.last_evidence.append(dict(evidence, previousState=before,
                                          state=self.machine.state, decision=reason))
            self.utterance.last['transitionDecision'] = reason
            if reason != 'TRANSITION':
                self.last_diagnostic = reason
            if reason in ('TRANSITION', 'RECOVERED_FROM_TASMI') or (reason == 'STATE_HOLD' and evidence['cue'] == 'TAHMID'):
                self.commit_cue(evidence)
                events.append(self.event(session, before, evidence))
                if (reason == 'TRANSITION' and self.machine.state == 'PRAYER_START'
                        and before in ('OFFLINE', 'ALIGNING_ROWS', 'SUJUD_SECOND', 'MIDDLE_TASHAHHUD', 'GROUP_COMPLETE')):
                    self.recitation_boundary = evidence['acousticIslandEnd']
                    self.quran_audio_floor = evidence['acousticIslandEnd']
                    self.next_occurrence_pending = before not in ('OFFLINE','ALIGNING_ROWS')
        return events

    def commit_cue(self, evidence):
        self.utterance.commit(self.evidence, evidence)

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
            for m in observed:
                key = (m.get('surah'), m.get('ayah'))
                if key in markers and m.get('matched_end_word', 0) >= markers[key]:
                    self.machine.marker = key
                elif key != self.machine.marker:
                    self.machine.marker = None
        return events

    def run(self, session, raw, samples, window_start, window_end, messages, markers, isolated=None):
        events = self.observe(session,raw,samples,window_start,window_end,isolated)
        return events + self.confirm_recitation(session,messages,markers)

    def event(self, session, before, evidence):
        state = self.machine.state
        text = evidence.get('spokenText', '') if evidence.get('source') in ('PRIMARY_ASR', 'FASTCONFORMER_UTTERANCE_ASR', 'AZURE_CONTINUOUS_ASR') else ''
        kind = ('DUA' if state == 'DUA' or before == 'DUA' else
                'TILAWAH' if state.startswith('TILAWAH') or before.startswith('TILAWAH') else
                'COMPLETION' if state in ('GROUP_COMPLETE', 'PRAYER_COMPLETE') else 'MOVEMENT')
        return dict(action='SHOW_INFO', currentState=state, text=text,
                    safety='SAFE_TO_DISPLAY' if text else 'DO_NOT_DISPLAY',
                    visible=bool(text), presentationLayer='TEMPORARY_PHRASE',
                    durationMs=3500, clearPolicy='LOCAL_MESSAGE_TOKEN',
                    mode='PRAYER', contractVersion=2,
                    broadcastIntent=self.context.broadcast_intent,
                    displayType='PRAYER_EVENT', eventType=kind, previousState=before,
                    prayerName=self.context.prayer_name, groupId=self.machine.group.identity,
                    groupIndex=self.machine.group_index + 1, rakah=self.machine.rakah,
                    evidence=evidence)
