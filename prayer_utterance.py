"""Independent source-bounded prayer PCM; same FastConformer, no Quran input.

Closed source regions authorize events. Rolling hypotheses cannot attach old
words to the newest, possibly unfinished island.
"""
from copy import deepcopy
from hashlib import sha256
import numpy as np


class UtteranceAudio:
    """Retain independent PCM regions for source-bounded prayer-cue recognition.
    
    Closed acoustic regions, rather than response arrival times or rolling text,
    authorize events. Cue decoding must not consume or rewrite Quran input."""
    def __init__(self):
        self.samples = np.empty(0, dtype=np.float32)
        self.start = 0
        self.attempted = set()
        self.pending_partial = set()
        self.boundary = 0
        self.last = dict(decision='NOT_REQUESTED', inferenceSeconds=0.0)

    def append(self, samples, total):
        self.samples = np.concatenate((self.samples, samples))[-128000:]
        self.start = total - len(self.samples)

    def request(self, evidence, raw, samples, window_start, proactive=False, state=None):
        from prayer_runtime import commands
        self.last = dict(decision='NO_CLOSED_FRESH_UNCONSUMED_ISLAND', inferenceSeconds=0.0,
                         contextBoundarySample=self.boundary, stateBefore=state)
        if state == 'PRAYER_COMPLETE':
            self.last['decision'] = 'PRAYER_COMPLETE_HOLD'
            return None
        probe = deepcopy(evidence)
        probe.append(samples)
        self.pending_partial.intersection_update(r['island'] for r in probe.closed_islands)
        joined = np.concatenate((self.samples, samples))
        origin = evidence.total - len(self.samples)
        records = [r for r in probe.closed_islands
                   if r['island'] not in evidence.used_islands
                   and (r['island'] not in self.attempted or r['island'] in self.pending_partial)
                   and r['acousticIslandStart'] >= self.boundary
                   and r['acousticIslandEnd'] > self.boundary]
        for r in records:
            start, end = r['acousticIslandStart'], r['acousticIslandEnd']
            retry = r['island'] in self.pending_partial
            if start < origin or not 4000 <= end-start <= 64000:
                self.attempted.add(r['island'])
                self.pending_partial.discard(r['island'])
                self.last.update(decision='REGION_OUTSIDE_RETAINED_SOURCE_OR_DURATION', rejectedRegion=dict(r))
                continue
            left = max(origin, self.boundary, start-(8000 if retry else 1280))
            if retry:
                previous = [x['acousticIslandEnd'] for x in probe.closed_islands
                            if x['acousticIslandEnd'] <= start]
                if previous:
                    left = max(left, max(previous))
            wanted_right = end+(16000 if retry else 4000)
            right = min(probe.total, wanted_right)
            following = [x['acousticIslandStart'] for x in probe.closed_islands
                         if x['acousticIslandStart'] > end]
            if probe.island_start > end:
                following.append(probe.island_start)
            if following:
                right = min(right, min(following))
            if retry and probe.total < min(wanted_right, min(following) if following else wanted_right):
                self.last.update(decision='PARTIAL_CUE_WAITING_FOR_ORIGINAL_POSTROLL', rejectedRegion=dict(r))
                return None
            clip = joined[left-origin:right-origin].copy()
            words, hits = commands(raw)
            source_scoped = (window_start >= left and probe.island == r['island'] and not probe.in_speech)
            # A source-scoped quotation is held. Old mixed Quran does not
            # quarantine unprocessed regions or prevent their actual decode.
            reported_here = source_scoped or (len(records) == 1 and words != evidence.previous_words)
            if reported_here and hits and any(w in ('قال', 'يقول', 'قالوا', 'يقولون') for w in words):
                self.attempted.add(r['island'])
                self.pending_partial.discard(r['island'])
                self.last.update(decision='SOURCE_SCOPED_REPORTED_PHRASE_HOLD', rejectedRegion=dict(r))
                continue
            standalone = len(hits) == 1 and hits[0][:2] == (0, len(words))
            self.attempted.add(r['island'])
            self.pending_partial.discard(r['island'])
            self.attempted = {i for i in self.attempted if i >= probe.island-64}
            self.last = dict(decision='REQUESTED', utteranceId=r['utteranceId'],
                sourceSampleStart=left, sourceSampleEnd=right,
                acousticIslandStart=start, acousticIslandEnd=end,
                sourcePCMFloat32SHA256=sha256(clip.tobytes()).hexdigest(),
                contextBoundarySample=self.boundary, stateBefore=state,
                decodeAttempt=2 if retry else 1,
                primaryReuse=bool(source_scoped and standalone and not retry), inferenceSeconds=0.0)
            return clip, dict(self.last)
        return None

    def accept(self, evidence, result):
        from prayer_runtime import commands, normalize
        text = result.get('text', '')
        words, hits = commands(text)
        record = result.get('evidence', {})
        region = next((r for r in evidence.closed_islands if r['utteranceId'] == record.get('utteranceId')), None)
        if (region is None or region['island'] in evidence.used_islands
                or record.get('acousticIslandStart') != region['acousticIslandStart']
                or record.get('acousticIslandEnd') != region['acousticIslandEnd']
                or region['acousticIslandStart'] < self.boundary
                or region['acousticIslandEnd'] <= self.boundary):
            self.last['decision'] = 'SOURCE_CUE_NOT_CONFIRMED'
            return []
        if len(hits) != 1 or hits[0][:2] != (0, len(words)):
            partial = normalize(text) in ('الله', 'اكبر', 'سمع', 'سمع الله', 'سمع الله لمن', 'السلام')
            if (partial or not words) and record.get('decodeAttempt', 1) == 1:
                self.pending_partial.add(region['island'])
                self.last['decision'] = ('PARTIAL_CUE_BOUNDED_RETRY_PENDING' if partial
                                         else 'EMPTY_CUE_BOUNDED_RETRY_PENDING')
            else:
                self.last['decision'] = 'SOURCE_CUE_NOT_CONFIRMED'
            return []
        self.last['decision'] = 'SOURCE_CUE_CONFIRMED'
        return [dict(record, cue=hits[0][2],
                     source='PRIMARY_ASR' if record.get('primaryReuse') else 'FASTCONFORMER_UTTERANCE_ASR',
                     spokenText=text, observation=evidence.observation)]

    def commit(self, evidence, cue):
        """Commit accepted acoustic END, not response time or padding.

        PCM after the boundary remains available for a late second event.
        """
        island = next(r for r in evidence.closed_islands if r['utteranceId'] == cue['utteranceId'])
        evidence.used_islands.add(island['island'])
        evidence.used_phrases.add((island['island'], cue['cue']))
        evidence.last_cue_end, evidence.last_cue = island['acousticIslandEnd'], cue['cue']
        self.boundary = island['acousticIslandEnd']
        self.pending_partial = {i for i in self.pending_partial if i > island['island']}
        self.last['acceptedBoundarySample'] = self.boundary
