"""Opt-in, ONE-Imam transport adapter. No recognition or tracking state here."""
import json
import logging
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

log = logging.getLogger("uvicorn.error.phase1")


class PublicationError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class SupabaseREST:
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self.key = os.getenv("SUPABASE_SERVER_KEY", "")

    def request(self, method, path, token=None, body=None):
        if not self.url.startswith("https://") or not self.key:
            raise PublicationError(503, "Supabase server configuration unavailable")
        headers = {"apikey": self.key, "Content-Type": "application/json"}
        if self.key.startswith("eyJ"):
            headers["Authorization"] = "Bearer " + self.key
        if token:
            headers["Authorization"] = "Bearer " + token
        data = None if body is None else json.dumps(
            body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            with urlopen(Request(self.url + path, data=data, headers=headers,
                                 method=method), timeout=5) as response:
                raw = response.read()
                return json.loads(raw) if raw else None
        except HTTPError as exc:
            # Never include upstream response bodies, URLs, keys or tokens in logs.
            raise PublicationError(502, "Supabase HTTP " + str(exc.code)) from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise PublicationError(502, "Supabase request failed or response invalid") from None

    def owner(self, authorization):
        if not authorization or not authorization.startswith("Bearer "):
            raise PublicationError(401, "A real Supabase user access token is required")
        token = authorization[7:]
        result = self.request("GET", "/auth/v1/user", token=token)
        if not isinstance(result, dict) or not result.get("id"):
            raise PublicationError(401, "Supabase user could not be verified")
        return str(result["id"])

    def mosque(self, owner):
        rows = self.request("GET", "/rest/v1/mosque?" + urlencode({
            "imam_id": "eq." + owner, "select": "mosque_id", "limit": "2"}))
        if not isinstance(rows, list) or len(rows) != 1 or not rows[0].get("mosque_id"):
            raise PublicationError(403, "Exactly one owned mosque is required for this POC")
        return str(rows[0]["mosque_id"])

    def active(self, owner, mosque, row_id=None):
        query = {"imam_id": "eq." + owner, "mosque_id": "eq." + mosque,
                 "status": "eq.active", "select": "id", "limit": "2"}
        if row_id is not None:
            query["id"] = "eq." + str(row_id)
        rows = self.request("GET", "/rest/v1/broadcast_sessions?" + urlencode(query))
        if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("id") is None:
            raise PublicationError(409, "Exactly one authenticated active broadcast is required")
        # Revalidate ownership too; the database row alone is not authority.
        if self.mosque(owner) != mosque:
            raise PublicationError(403, "Mosque ownership changed")
        return str(rows[0]["id"])

    def publish(self, mosque, text):
        # Logical REST topic has NO realtime: prefix. Match existing PUBLIC join.
        self.request("POST", "/realtime/v1/api/broadcast", body={"messages": [{
            "topic": "mosque-" + mosque, "event": "prayer_packet", "private": False,
            "payload": {"action": "SHOW_QURAN", "text": text, "currentState": ""}}]})


class SingleImamPublisher:
    def __init__(self, backend=None, enabled=None, clock=time.monotonic):
        self.enabled = (os.getenv("ENABLE_SERVER_QURAN_PUBLISH", "false").lower() == "true"
                        if enabled is None else enabled)
        self.backend = backend or SupabaseREST()
        self.clock = clock
        self.lock = threading.RLock()
        self.upload_lock = threading.Lock()  # Reject concurrent requests, never queue them.
        self.run = None  # ONE reservation, not a session registry.
        self.ttl = 120
        if self.enabled and int(os.getenv("WEB_CONCURRENCY", "1")) != 1:
            raise RuntimeError("Phase 1 requires exactly one worker and one replica")

    def _live(self):
        return self.run is not None and self.clock() < self.run["expires"]

    def reserve(self, authorization, mode, reset):
        if mode not in ("unity", "server"):
            raise PublicationError(400, "publisher_mode must be unity or server")
        if not self.enabled:
            if mode == "server":
                raise PublicationError(409, "Server publishing is disabled; select Unity mode")
            return reset()
        owner = self.backend.owner(authorization)
        mosque = self.backend.mosque(owner)
        with self.lock:
            if self._live() and not self.run["closed"]:
                raise PublicationError(409, "Single-Imam POC already reserved; stop it or wait for expiry")
            # Keep a closed run until uploads finish or expire: no global reset races.
            if not self.upload_lock.acquire(blocking=False):
                raise PublicationError(409, "Previous audio request still in flight")
            try:
                result = reset()
                self.run = {"id": result["session_id"], "owner": owner, "mosque": mosque,
                            "row": None, "mode": mode, "closed": False,
                            "expires": self.clock() + self.ttl}
            finally:
                self.upload_lock.release()
            return dict(result, publisher_mode=mode, association_required=True)

    def authorize(self, authorization, session_id, require_active=True):
        owner = self.backend.owner(authorization)
        with self.lock:
            if not self._live() or self.run["closed"] or self.run["id"] != session_id:
                raise PublicationError(409, "Audio reservation expired, stopped or stale")
            if owner != self.run["owner"]:
                raise PublicationError(403, "Audio reservation belongs to another Imam")
            if require_active:
                row = self.backend.active(owner, self.run["mosque"], self.run["row"])
                self.run["row"] = row
            self.run["expires"] = self.clock() + self.ttl
            return self.run["mode"]

    def close(self, authorization, session_id):
        owner = self.backend.owner(authorization)
        with self.lock:
            if self.run is None or self.run["id"] != session_id:
                raise PublicationError(409, "Unknown audio reservation")
            if self.run["owner"] != owner:
                raise PublicationError(403, "Cannot stop another Imam's reservation")
            self.run["closed"] = True
            log.info("[ServerQuran] closed; new publication disabled")
        return {"success": True}

    def finish(self, response, session_id, sequence):
        if not isinstance(response, dict) or not response.get("success"):
            return response
        # Original endpoint caches this dictionary; retries return it without new sends.
        if "publication" in response:
            return response
        with self.lock:
            mode = self.run["mode"] if self.run and self.run["id"] == session_id else "server"
            response["publisher_mode"] = mode
            report = {"attempted": 0, "accepted": 0, "failed": 0, "skipped": 0}
            response["publication"] = report
            if mode != "server":
                return response
            for index, message in enumerate(response.get("messages", [])):
                text = message.get("text") if message else None
                if not (message and str(message.get("safety", "")).upper() == "SAFE_TO_DISPLAY"
                        and isinstance(text, str) and text.strip()):
                    continue
                if not self._live() or self.run["closed"] or self.run["id"] != session_id:
                    report["skipped"] += 1
                    continue
                try:
                    self.backend.active(self.run["owner"], self.run["mosque"], self.run["row"])
                    report["attempted"] += 1
                    self.backend.publish(self.run["mosque"], text)
                    report["accepted"] += 1
                    log.info("[ServerQuran] REST accepted seq=%s fragment=%s (not delivery confirmation)", sequence, index)
                except PublicationError as exc:
                    report["failed"] += 1
                    log.warning("[ServerQuran] publication failed seq=%s fragment=%s status=%s; no automatic retry", sequence, index, exc.status)
                    # Do not send later fragments after a gap or ambiguous timeout.
                    self.run["closed"] = True
                    break
            return response


publisher = SingleImamPublisher()
