"""Isolated milestone 1. No imports from or mutations of the Quran server.

Evidence spans identify CUE audio, not the entire rolling inference window.
An upstream adapter must supply stable utterance identity / localized spans.
This module does not pretend that primary_transcription provides timestamps.
"""
from dataclasses import dataclass, field
from enum import Enum
import re
import threading
import unicodedata

REFERENCE_REVISION = "a5d82009d7e462cb8d68c5e3e3fa5b0075f3e24c"


class State(str, Enum):
    OFFLINE = "OFFLINE"
    ALIGNING_ROWS = "ALIGNING_ROWS"
    PRAYER_START = "PRAYER_START"
    STANDING_RECITATION = "STANDING_RECITATION"
    BOWING = "BOWING"
    STANDING_UP = "STANDING_UP"
    SUJUD_FIRST = "SUJUD_FIRST"
    SITTING_BETWEEN = "SITTING_BETWEEN"
    SUJUD_SECOND = "SUJUD_SECOND"
    FINAL_TASHAHHUD = "FINAL_TASHAHHUD"
    GROUP_COMPLETE = "GROUP_COMPLETE"


class Cue(str, Enum):
    ALIGN = "ALIGN"
    TAKBIR = "TAKBIR"
    TASMI = "TASMI"
    RECITATION = "RECITATION"
    TASLEEM = "TASLEEM"
    SPEECH = "SPEECH"
    SILENCE = "SILENCE"


def normalize(text):
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.translate(str.maketrans("أإآٱ", "اااا")).replace("ـ", "")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def classify_primary(text, recitation_observed=False):
    """Conservative phrase classifier, not a freshness or Quran locator model.

    recitation_observed is an explicit upstream acoustic annotation, NOT
    canonical/backfilled text. Milestone fixtures supply it synthetically.
    Mixed / multiple command transcripts are deliberately not split here.
    """
    value = normalize(text)
    if not value:
        return Cue.SILENCE
    if value in ("استووا", "استقيموا", "اعتدلوا"):
        return Cue.ALIGN
    if value == "الله اكبر":
        return Cue.TAKBIR
    if value == "سمع الله لمن حمده":
        return Cue.TASMI
    if value in ("السلام عليكم", "السلام عليكم ورحمة الله", "السلام عليكم ورحمة الله وبركاته"):
        return Cue.TASLEEM
    return Cue.RECITATION if recitation_observed else Cue.SPEECH


@dataclass(frozen=True)
class SessionKey:
    broadcast_id: str
    audio_session_id: str


@dataclass(frozen=True)
class PrayerGroup:
    group_id: str
    rakah_count: int
    section: str = "main"


@dataclass(frozen=True)
class PrayerContext:
    prayer_name: str
    groups: tuple
    has_plan: bool = False

    def validate_milestone(self):
        if (not self.prayer_name or len(self.groups) != 1
                or self.groups[0].rakah_count != 2 or not self.groups[0].group_id):
            raise ValueError("Milestone 1 executes exactly one two-rakah group")

    @classmethod
    def from_wrapper_fixture(cls, value):
        """Strict M1 subset of installed wrapper JSON; no Scheduling calls."""
        if value.get("schemaVersion") != 1 or value.get("hasPrayer") is not True:
            raise ValueError("Explicit prayer structure required")
        rows = value.get("rakahs", [])
        if (value.get("totalRakahCount") != 2 or len(rows) != 2
                or value.get("mainRakahCount") != 2
                or [r.get("rakahNumber") for r in rows] != [1, 2]
                or any(r.get("section") != "main" for r in rows)
                or len({r.get("rakahId") for r in rows}) != 2
                or len({r.get("tasleemNumber") for r in rows}) != 1):
            raise ValueError("Invalid or unsupported two-rakah fixture structure")
        context = cls(value.get("prayerName", ""), (PrayerGroup("group-1", 2),),
                      value.get("hasPlan") is True)
        context.validate_milestone()
        return context


@dataclass(frozen=True)
class Evidence:
    session: SessionKey
    observation_id: str
    utterance_id: str
    start_sample: int
    end_sample: int
    primary_transcription: str
    source: str = "PRIMARY_ASR"
    recitation_observed: bool = False
    synthetic: bool = False


@dataclass
class PrayerSession:
    key: SessionKey
    context: PrayerContext
    state: State = State.OFFLINE
    rakah: int = 0
    group_index: int = 0
    active: bool = True
    ordinal: int = 0
    last_end_sample: int = -1
    observations: dict = field(default_factory=dict)
    utterances: set = field(default_factory=set)
    spans: list = field(default_factory=list)
    lock: object = field(default_factory=threading.RLock, repr=False)

    def process(self, evidence):
        with self.lock:
            before = self.state
            cue = classify_primary(evidence.primary_transcription, evidence.recitation_observed)
            reason = self._validate(evidence, cue)
            if reason is None:
                self.observations[evidence.observation_id] = evidence
                # Consume fresh evidence even if a predecessor guard rejects it.
                self.utterances.add(evidence.utterance_id)
                self.spans.append((cue, evidence.start_sample, evidence.end_sample))
                self.last_end_sample = evidence.end_sample
                reason = self._advance(cue)
            changed = self.state != before
            if changed:
                self.ordinal += 1
            return {
                "synthetic": evidence.synthetic,
                "broadcastId": self.key.broadcast_id,
                "audioSessionId": self.key.audio_session_id,
                "observationId": evidence.observation_id,
                "utteranceId": evidence.utterance_id,
                "source": evidence.source,
                "cueStartSample": evidence.start_sample,
                "cueEndSample": evidence.end_sample,
                "primaryTranscription": evidence.primary_transcription,
                "cue": cue.value,
                "previousState": before.value,
                "state": self.state.value,
                "rakah": self.rakah,
                "groupId": self.context.groups[self.group_index].group_id,
                "changed": changed,
                "transitionOrdinal": self.ordinal,
                "transitionId": (f"{self.key.broadcast_id}:{self.key.audio_session_id}:"
                                 f"transition-{self.ordinal}") if changed else None,
                "reason": reason,
            }

    def _validate(self, e, cue):
        if e.session != self.key:
            return "WRONG_SESSION"
        if not self.active:
            return "SESSION_STOPPED"
        if e.source != "PRIMARY_ASR":
            return "REJECT_NON_PRIMARY_SOURCE"
        if (not e.observation_id or not e.utterance_id
                or type(e.start_sample) is not int or type(e.end_sample) is not int
                or e.start_sample < 0 or e.end_sample <= e.start_sample):
            return "INVALID_EVIDENCE"
        prior = self.observations.get(e.observation_id)
        if prior is not None:
            return "DUPLICATE_OBSERVATION" if prior == e else "OBSERVATION_ID_CONFLICT"
        if e.utterance_id in self.utterances:
            return "DUPLICATE_UTTERANCE"
        if any(cue == kind and e.start_sample < end and start < e.end_sample
               for kind, start, end in self.spans):
            return "OVERLAPPING_CUE_EVIDENCE"
        if e.start_sample < self.last_end_sample:
            return "STALE_OR_OVERLAPPING_EVIDENCE"
        return None

    def _advance(self, cue):
        state = self.state
        if cue == Cue.SILENCE:
            return "SILENCE_HOLD"
        if state == State.GROUP_COMPLETE:
            return "GROUP_ALREADY_COMPLETE"
        if cue == Cue.ALIGN and state in (State.OFFLINE, State.ALIGNING_ROWS):
            self.state = State.ALIGNING_ROWS
        elif cue == Cue.TAKBIR:
            if state in (State.OFFLINE, State.ALIGNING_ROWS):
                self.state, self.rakah = State.PRAYER_START, 1
            elif state in (State.PRAYER_START, State.STANDING_RECITATION):
                self.state = State.BOWING
            elif state == State.STANDING_UP:
                self.state = State.SUJUD_FIRST
            elif state == State.SUJUD_FIRST:
                self.state = State.SITTING_BETWEEN
            elif state == State.SITTING_BETWEEN:
                self.state = State.SUJUD_SECOND
            elif state == State.SUJUD_SECOND:
                if self.rakah < self.context.groups[self.group_index].rakah_count:
                    self.rakah += 1
                    self.state = State.PRAYER_START
                else:
                    self.state = State.FINAL_TASHAHHUD
            else:
                return "INVALID_PREDECESSOR"
        elif cue == Cue.TASMI and state == State.BOWING:
            self.state = State.STANDING_UP
        elif cue == Cue.RECITATION and state == State.PRAYER_START:
            self.state = State.STANDING_RECITATION
        elif cue == Cue.TASLEEM and state == State.FINAL_TASHAHHUD:
            # Group ends, session remains active. No Broadcast Stop side effect.
            self.state = State.GROUP_COMPLETE
        elif cue == Cue.SPEECH:
            return "SPEECH_HOLD"
        elif cue == Cue.RECITATION and state == State.STANDING_RECITATION:
            return "RECITATION_HOLD"
        else:
            return "INVALID_PREDECESSOR"
        return "TRANSITION" if self.state != state else "STATE_HOLD"


class PrayerEngine:
    """Process-local, session-scoped core analogous to RecognitionSessions.

    Authorization and broadcast ownership MUST be checked by the future host.
    This isolated core neither authenticates nor publishes to any service.
    """
    def __init__(self):
        self._sessions = {}
        self._lock = threading.RLock()

    def create(self, key, context):
        context.validate_milestone()
        if not key.broadcast_id or not key.audio_session_id:
            raise ValueError("Both session identities are required")
        with self._lock:
            if key in self._sessions:
                raise ValueError("Session already exists; use a fresh audio generation")
            session = PrayerSession(key, context)
            self._sessions[key] = session
            return session

    def process(self, evidence):
        with self._lock:
            session = self._sessions.get(evidence.session)
        if session is None:
            raise KeyError("Unknown session")
        return session.process(evidence)

    def stop(self, key):
        with self._lock:
            session = self._sessions[key]
        with session.lock:
            session.active = False
