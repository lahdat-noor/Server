"""Process-local recognition ownership; the model and reference data stay shared.

Context binding reaches legacy helper functions without replacing their matching
algorithms. Every installed tracking extension gets a session-owned environment.
No request is allowed to fall back to another request's recognition state.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import hmac
import threading
import time


_current = ContextVar("quran_recognition_session", default=None)


def current_recognition():
    session = _current.get()
    if session is None:
        raise RuntimeError("Recognition requires an explicitly bound session")
    return session


class RecognitionSessionError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


@dataclass
class RecognitionSession:
    """Own mutable Quran, audio, prayer and presentation state for one recognition ID.
    
    Model weights and canonical reference data may be shared; cursor history,
    capability proof and display ordering must remain session-local."""
    tracker: object
    continuous_audio_context: object
    word_progress: object = None
    environment: dict = field(default_factory=dict, repr=False)
    capability: str = field(default="", repr=False)
    lock: object = field(default_factory=threading.RLock, repr=False)
    closed: bool = False
    last_used: float = field(default_factory=time.monotonic)
    # Presentation-only ordering; recognition and model state never read this.
    display_sequence: int = 0
    prayer: object = None

    @property
    def session_id(self):
        return self.continuous_audio_context.session_id

    @contextmanager
    def activate(self):
        # Locking and binding are deliberately separate: callers use store.use().
        token = _current.set(self)
        try:
            yield self
        finally:
            _current.reset(token)


class RecognitionSessions:
    """Recognition processing also holds the shared server.model_lock.

    Per-session locks and stale-object checks additionally make cleanup/removal
    safe for a caller that was waiting to acquire a session. Idle cleanup never
    evicts a live publication owner or a session currently being processed.
    """
    def __init__(self, factory, idle_seconds=3600, max_sessions=32):
        self.factory = factory
        self.idle_seconds = idle_seconds
        self.max_sessions = max_sessions
        self._sessions = {}
        self._lock = threading.RLock()

    def create(self, replace_id=None):
        session = self.factory()
        previous = self.get(replace_id) if replace_id is not None else None
        # Consistent order: session lock -> store lock. Never wait for a
        # processing session while holding the store lock.
        with previous.lock if previous is not None else nullcontext():
            with self._lock:
                if previous is not None and (previous.closed or
                        self._sessions.get(replace_id) is not previous):
                    raise RecognitionSessionError(409, "Recognition session already ended")
                if len(self._sessions) >= self.max_sessions and previous is None:
                    raise RecognitionSessionError(503, "Recognition session capacity reached")
                if previous is not None:
                    self.retire(replace_id)
                self._sessions[session.session_id] = session
        return session

    def get(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None or session.closed:
            raise RecognitionSessionError(409, "Stale audio session_id: reset and start a new broadcast")
        return session

    def session_ids(self):
        with self._lock:
            return tuple(self._sessions)

    @contextmanager
    def use(self, session_id):
        """Lock and bind the exact live session for a processing operation.
        
        Recheck retirement after waiting for the lock. The context-local binding
        prevents legacy helpers from falling back to another request's tracker."""
        session = self.get(session_id)
        with session.lock:
            # Reset/cleanup may have retired the object while this caller waited.
            if session.closed:
                raise RecognitionSessionError(409, "Stale audio session_id: reset and start a new broadcast")
            session.last_used = time.monotonic()
            with session.activate():
                yield session

    def require_reset_proof(self, session_id, capability):
        session = self.get(session_id)
        if not isinstance(capability, str) or not hmac.compare_digest(session.capability, capability):
            raise RecognitionSessionError(401, "Reset-issued audio-session proof is required")
        return session

    def retire(self, session_id):
        session = self.get(session_id)
        with session.lock:
            with self._lock:
                if self._sessions.get(session_id) is not session:
                    raise RecognitionSessionError(409, "Recognition session already ended")
                session.closed = True
                del self._sessions[session_id]
            # No future use is permitted; release potentially large audio/evidence.
            session.continuous_audio_context.samples = session.continuous_audio_context.samples[:0].copy()
            session.continuous_audio_context.last_sequence_response = None
            session.environment.clear()

    def cleanup(self, protected=lambda session_id: False, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            candidates = list(self._sessions.values())
        removed = []
        for session in candidates:
            if not session.lock.acquire(blocking=False):
                continue
            try:
                if (not session.closed and now - session.last_used >= self.idle_seconds
                        and not protected(session.session_id)):
                    sid = session.session_id
                    self.retire(sid)
                    removed.append(sid)
            finally:
                session.lock.release()
        return removed
