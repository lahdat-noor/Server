"""Publication ownership for independent process-local recognition sessions.

Registry operations are the future shared-store boundary. Each context has its
own lock; a shared deployment would also need distributed send/stop exclusion.
Do not increase workers/replicas without a shared store and distributed locks.
"""
from dataclasses import dataclass, field
import hashlib
import hmac
import re
import secrets
import threading
import time


class SessionError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def fingerprint(authorization):
    return hashlib.sha256((authorization or "").encode()).hexdigest()


@dataclass
class AudioClaim:
    capability: str = field(repr=False)
    deadline: float
    stopped_token_hash: str = None
    stopped_broadcast_id: str = None
    retired: bool = False


@dataclass
class StopAcknowledgement:
    audio_id: str
    broadcast_id: str
    state: str = "stopped"


@dataclass
class SessionContext:
    """Hold immutable publication identity with a per-owner send/stop lock.
    
    Token fingerprints and reset capabilities bind requests to the admitted owner;
    an audio UUID alone is never sufficient authorization."""
    audio_id: str
    imam_id: str
    mosque_id: str
    broadcast_id: str
    token_hash: str
    capability: str = field(repr=False)
    expires_at: float
    lease_until: float
    state: str = "active"
    uncertain: bool = False
    closed_at: float = 0.0
    lock: object = field(default_factory=threading.RLock, repr=False)


class SessionRegistry:
    """Manage process-local publication claims, leases and terminal ownership.
    
    Registry bookkeeping and per-context send serialization are separate so
    unrelated owners need not wait on a remote send. This is not a shared store."""
    LEASE_SECONDS = 60
    MAX_CONTEXT_SECONDS = 3600
    TOMBSTONE_SECONDS = 900

    def __init__(self):
        self._contexts = {}
        self._audio_claims = {}
        self._lock = threading.RLock()

    def create_audio(self, audio_id, capability=None):
        # Reset proof is returned only to the resetting client over HTTPS. An
        # audio UUID or client-chosen secret alone cannot claim another's ASR.
        capability = capability or secrets.token_hex(32)
        with self._lock:
            self._audio_claims[audio_id] = AudioClaim(capability, time.monotonic() + 300)
        return capability

    def _expire(self, ctx):
        if ctx.state == "active" and (time.time() >= ctx.expires_at or
                                       time.monotonic() >= ctx.lease_until):
            ctx.state = "expired"
            ctx.closed_at = time.monotonic()

    def cleanup(self):
        # Never hold the registry lock while WAITING on a network send. All
        # registry -> context acquisitions are nonblocking; session operations
        # acquire their context lock only after releasing the registry lock.
        with self._lock:
            for sid, claim in list(self._audio_claims.items()):
                if time.monotonic() >= claim.deadline:
                    del self._audio_claims[sid]
            for sid, ctx in list(self._contexts.items()):
                if not ctx.lock.acquire(blocking=False):
                    continue
                try:
                    self._expire(ctx)
                    if ctx.state != "active" and time.monotonic() - ctx.closed_at > self.TOMBSTONE_SECONDS:
                        del self._contexts[sid]
                finally:
                    ctx.lock.release()

    @staticmethod
    def _proof(ctx, authorization, capability):
        if (not capability or not hmac.compare_digest(ctx.capability, capability) or
                not hmac.compare_digest(ctx.token_hash, fingerprint(authorization))):
            raise SessionError(401, "Invalid scoped publishing credentials")

    def find(self, audio_id):
        with self._lock:
            return self._contexts.get(audio_id)

    def has_active(self):
        self.cleanup()
        with self._lock:
            return any(ctx.state == "active" for ctx in self._contexts.values())

    def owns_recognition(self):
        self.cleanup()
        with self._lock:
            return any(ctx.state == "active" or (ctx.state == "stopped" and
                       time.monotonic() < ctx.lease_until and time.time() < ctx.expires_at)
                       for ctx in self._contexts.values())

    def register(self, audio_id, owner, mosque, broadcast_id, authorization, capability, expires_at):
        """Bind a reset-issued audio claim to verified immutable publication identities.
        
        Upstream authentication and active-row checks precede this method. Repeated
        registration is idempotent only for the same live owner and proof; it cannot
        reassign a session or revive one cancelled while remote checks were running."""
        if not re.fullmatch(r"[0-9a-f]{64}", capability or ""):
            raise SessionError(400, "A fresh 256-bit-format publishing capability is required")
        if expires_at <= time.time():
            raise SessionError(401, "Registration token expired")
        self.cleanup()
        with self._lock:
            existing = self._contexts.get(audio_id)
            if existing is None:
                claim = self._audio_claims.get(audio_id)
                if (claim is None or time.monotonic() >= claim.deadline or
                        not hmac.compare_digest(claim.capability, capability)):
                    raise SessionError(401, "Reset-issued audio-session proof is required")
                if claim.retired or claim.stopped_token_hash is not None:
                    raise SessionError(409, "Audio registration was cancelled; reset required")
                for ctx in self._contexts.values():
                    # Immutable bindings permit independent mosques to proceed
                    # without acquiring one another's send locks.
                    if ctx.imam_id != owner and ctx.mosque_id != mosque and ctx.broadcast_id != broadcast_id:
                        continue
                    if not ctx.lock.acquire(blocking=False):
                        raise SessionError(409, "Imam, mosque or broadcast publication is busy")
                    try:
                        self._expire(ctx)
                        if ctx.state == "active":
                            raise SessionError(409, "Imam, mosque or broadcast already has an active publisher")
                    finally:
                        ctx.lock.release()
                ctx = SessionContext(audio_id, owner, mosque, broadcast_id,
                                     fingerprint(authorization), capability,
                                     min(expires_at, time.time() + self.MAX_CONTEXT_SECONDS),
                                     time.monotonic() + self.LEASE_SECONDS)
                self._contexts[audio_id] = ctx
                return ctx
        # A duplicate registration may wait for ITS OWN send, never while
        # holding the registry lock and blocking unrelated sessions.
        with existing.lock:
            self._proof(existing, authorization, capability)
            self._expire(existing)
            if (existing.imam_id, existing.mosque_id, existing.broadcast_id) != (owner, mosque, broadcast_id):
                raise SessionError(403, "Publishing context cannot be reassigned")
            if existing.state != "active":
                raise SessionError(409, "Publishing context ended; reset for a new audio session")
            return existing

    def access(self, audio_id, authorization, capability, mosque=None, renew=True):
        """Validate scoped proof and optionally renew the existing lease.
        
        Return None for an unknown context. Callers must still check terminal state
        and expiry under the same context lock before authorizing publication."""
        ctx = self.find(audio_id)
        if ctx is None:
            return None
        with ctx.lock:
            self._proof(ctx, authorization, capability)
            if mosque is not None and ctx.mosque_id != mosque:
                raise SessionError(403, "Wrong publishing mosque")
            self._expire(ctx)
            if renew and ctx.state in ("active", "stopped") and time.time() < ctx.expires_at:
                ctx.lease_until = time.monotonic() + self.LEASE_SECONDS
            return ctx

    def guard_audio(self, audio_id, authorization, capability, mosque=None):
        """Proof remains required for drain, but drain need not be publishable."""
        return self.access(audio_id, authorization, capability, mosque=mosque)

    def heartbeat(self, audio_id, broadcast_id, authorization, capability):
        ctx = self.access(audio_id, authorization, capability, renew=False)
        if ctx is None:
            raise SessionError(404, "Publishing context unavailable")
        with ctx.lock:
            if ctx.broadcast_id != broadcast_id:
                raise SessionError(403, "Heartbeat broadcast ID mismatch")
            self._expire(ctx)
            if ctx.state != "active":
                raise SessionError(409, "Publishing context ended; reset/start required")
            ctx.lease_until = time.monotonic() + self.LEASE_SECONDS
        return ctx

    def stop(self, audio_id, authorization, capability, broadcast_id=None):
        """Serialize terminal Stop with sends, including registration still in flight.
        
        Pending cancellation authenticates only this reset claim. It grants neither
        publication nor a substitute Imam identity; no send starts after Stop ACK."""
        with self._lock:
            ctx = self._contexts.get(audio_id)
            if ctx is None:
                # A Stop can overtake registration's remote checks. The reset
                # capability authenticates cancellation of ONLY this audio claim;
                # it never grants publication permission or an Imam identity.
                claim = self._audio_claims.get(audio_id)
                if claim is None or time.monotonic() >= claim.deadline:
                    raise SessionError(404, "Publishing context unavailable")
                if (not capability or not hmac.compare_digest(claim.capability, capability) or
                        not authorization or not authorization.startswith("Bearer ") or not authorization[7:]):
                    raise SessionError(401, "Invalid scoped cancellation credentials")
                if not broadcast_id:
                    raise SessionError(400, "Exact broadcast ID required for pending Stop")
                token_hash = fingerprint(authorization)
                if claim.stopped_token_hash is not None and (
                        claim.stopped_token_hash != token_hash or claim.stopped_broadcast_id != broadcast_id):
                    raise SessionError(403, "Pending Stop identity mismatch")
                claim.stopped_token_hash = token_hash
                claim.stopped_broadcast_id = broadcast_id
                return StopAcknowledgement(audio_id, broadcast_id)
        # The same lock covers the send and Stop. No send starts after Stop ACK.
        with ctx.lock:
            self._proof(ctx, authorization, capability)
            if broadcast_id is not None and ctx.broadcast_id != broadcast_id:
                raise SessionError(403, "Stop broadcast ID mismatch")
            with self._lock:
                claim = self._audio_claims.get(audio_id)
                if claim is not None:
                    claim.stopped_token_hash = fingerprint(authorization)
                    claim.stopped_broadcast_id = ctx.broadcast_id
            ctx.state = "stopped"
            if not ctx.closed_at:
                ctx.closed_at = time.monotonic()
        return ctx

    def prepare_reset(self, previous_id, authorization, capability, current_audio_id=None):
        """Retire ONLY the identified owner, including pending registration.

        current_audio_id remains a compatibility argument; it grants no rights
        over another recognition session. An unscoped reset retires nothing.
        """
        if not previous_id:
            return
        with self._lock:
            ctx = self._contexts.get(previous_id)
            if ctx is None:
                claim = self._audio_claims.get(previous_id)
                if claim is not None:
                    if not capability or not hmac.compare_digest(claim.capability, capability):
                        raise SessionError(401, "Reset-issued audio-session proof is required")
                    # Registration may still be authenticating remotely. It must
                    # not resurrect this UUID after reset has returned.
                    claim.retired = True
                return
        with ctx.lock:
            self._proof(ctx, authorization, capability)
            with self._lock:
                claim = self._audio_claims.get(previous_id)
                if claim is not None:
                    claim.retired = True
            ctx.state = "stopped"
            if not ctx.closed_at:
                ctx.closed_at = time.monotonic()


registry = SessionRegistry()
