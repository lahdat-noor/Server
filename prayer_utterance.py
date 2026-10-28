"""Bounded acoustic attribution, not word alignment or a second Quran decoder.

Only a closed, unconsumed speech island may be re-decoded. The original primary
hypothesis, Quran model/window and all Quran matching inputs remain unchanged.
"""
from copy import deepcopy
from hashlib import sha256
import numpy as np


class UtteranceAudio:
    def __init__(self):
        self.samples = np.empty(0, dtype=np.float32)
        self.start = 0
        self.attempted = set()
        self.hint = None
        self.last = dict(decision='NOT_REQUESTED', inferenceSeconds=0.0)

    def append(self, samples, total):
        self.samples = np.concatenate((self.samples, samples))[-128000:]
        self.start = total - len(self.samples)

    def request(self, evidence, raw, samples, window_start):
        from prayer_runtime import commands, normalize
        self.last = dict(decision='NOT_REQUIRED', inferenceSeconds=0.0)
        probe = deepcopy(evidence)
        probe.append(samples)
        if self.hint and self.hint[0] != probe.island:
            self.hint = None
        words, hits = commands(raw)
        # No arbitrary noise/empty-ASR retries. Partial text can request a decode,
        # never authorize a cue; only a complete result may pass accept().
        if hits or normalize(raw) in ('الله', 'اكبر', 'سمع الله'):
            self.hint = (probe.island, raw)
        elif raw or self.hint is None:
            return None
        else:
            raw = self.hint[1]
            words, hits = commands(raw)
        standalone = (len(hits) == 1 and hits[0][:2] == (0, len(words)))
        partial = normalize(raw) in ('الله', 'اكبر', 'سمع الله')
        if not standalone and not partial and words != evidence.previous_words:
            self.hint = None  # never retry a rejected reported phrase on silence
            self.last['decision'] = 'REPORTED_OR_UNATTRIBUTED_FRESH_PHRASE_HOLD'
            return None
        _, reason = probe.observe(raw, window_start, probe.total)
        if reason in ('ACCEPTED', 'TAKBIR_UTTERANCE_INDEPENDENCE_UNCONFIRMED',
                      'CUE_UTTERANCE_INDEPENDENCE_UNCONFIRMED', 'CUE_NOT_AT_FRESH_TAIL'):
            self.hint = None
            return None
        if (probe.in_speech or probe.island in evidence.used_islands
                or probe.island in self.attempted or probe.island == 0
                or probe.island_end <= evidence.last_cue_end):
            self.last['decision'] = 'NO_CLOSED_FRESH_UNCONSUMED_ISLAND'
            return None
        # Do not decode speech predating the last accepted cue or partial ROIs.
        if probe.island_start < evidence.last_cue_end:
            return None
        joined = np.concatenate((self.samples, samples))
        origin = evidence.total - len(self.samples)
        start, end = probe.island_start, probe.island_end
        if start < origin or not 4000 <= end-start <= 64000:
            self.last['decision'] = 'ISLAND_OUTSIDE_BOUNDED_RETAINED_SOURCE'
            return None
        # Surrounding zeros are source audio, never generated speech/context.
        left, right = max(origin, start-1280), min(probe.total, end+4000)
        clip = joined[left-origin:right-origin].copy()
        self.attempted.add(probe.island)
        self.attempted = {i for i in self.attempted if i >= probe.island-64}
        self.last = dict(decision='REQUESTED', utteranceId=f'island-{probe.island}',
            sourceSampleStart=left, sourceSampleEnd=right,
            acousticIslandStart=start, acousticIslandEnd=end,
            sourcePCMFloat32SHA256=sha256(clip.tobytes()).hexdigest(),
            rollingDiagnostic=reason, inferenceSeconds=0.0)
        return clip, dict(self.last)

    def accept(self, evidence, result):
        from prayer_runtime import commands
        text = result.get('text', '')
        words, hits = commands(text)
        record = result.get('evidence', {})
        if (len(hits) != 1 or hits[0][:2] != (0, len(words))
                or hits[0][2] not in ('TAKBIR', 'TASMI', 'TASLEEM')
                or record.get('utteranceId') != f'island-{evidence.island}'
                or evidence.in_speech or evidence.island in evidence.used_islands
                or record.get('acousticIslandStart') != evidence.island_start
                or record.get('acousticIslandEnd') != evidence.island_end
                or evidence.island_end <= evidence.last_cue_end):
            self.last['decision'] = 'ISOLATED_CUE_NOT_CONFIRMED'
            return []
        cue = hits[0][2]
        evidence.used_islands.add(evidence.island)
        evidence.used_phrases.add((evidence.island, cue))
        evidence.last_cue_end, evidence.last_cue = evidence.island_end, cue
        self.last['decision'] = 'ISOLATED_CUE_CONFIRMED'
        return [dict(record, cue=cue, source='FASTCONFORMER_UTTERANCE_ASR',
                     spokenText=text, observation=evidence.observation)]
