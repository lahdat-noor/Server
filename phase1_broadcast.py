"""Opt-in, ONE-Imam transport adapter. No recognition or tracking state here."""
import json
import logging
import os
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

    def authorize_context(self, owner, mosque):
        if not isinstance(mosque, str) or not mosque:
            raise PublicationError(403, "Unity-selected mosque is unavailable")
        rows = self.request("GET", "/rest/v1/mosque?" + urlencode({
            "imam_id": "eq." + owner, "mosque_id": "eq." + mosque,
            "select": "mosque_id", "limit": "1"}))
        if not isinstance(rows, list) or not rows or str(rows[0].get("mosque_id")) != mosque:
            raise PublicationError(403, "Selected mosque is not associated with the authenticated Imam")
        query = {"imam_id": "eq." + owner, "mosque_id": "eq." + mosque,
                 "status": "eq.active", "select": "id", "limit": "1"}
        rows = self.request("GET", "/rest/v1/broadcast_sessions?" + urlencode(query))
        if not isinstance(rows, list) or not rows or rows[0].get("id") is None:
            raise PublicationError(409, "Selected authenticated broadcast is not active")

    def publish(self, mosque, text):
        # Logical REST topic has NO realtime: prefix. Match existing PUBLIC join.
        self.request("POST", "/realtime/v1/api/broadcast", body={"messages": [{
            "topic": "mosque-" + mosque, "event": "prayer_packet", "private": False,
            "payload": {"action": "SHOW_QURAN", "text": text, "currentState": ""}}]})


class SingleImamPublisher:
    def __init__(self, backend=None, enabled=None):
        self.enabled = (os.getenv("ENABLE_SERVER_QURAN_PUBLISH", "false").lower() == "true"
                        if enabled is None else enabled)
        self.backend = backend or SupabaseREST()
        # Publication identity only. Original reset/processing globals are not owned here.
        # Calls occur under the existing model_lock; no extra audio admission/worker.
        self.binding = None
        self.uncertain = False

    def finish(self, response, session_id, sequence, authorization, mosque,
               requested=False, publish_audio=True):
        if not isinstance(response, dict) or not response.get("success"):
            return response
        # Original endpoint caches this dictionary; retries return it without new sends.
        if "publication" in response:
            return response
        if not requested:
            return response
        report = {"attempted": 0, "accepted": 0, "fallback": 0, "unknown": 0, "skipped": 0}
        response["publication"] = report
        if self.binding is not None and self.binding[0] != session_id:
            self.binding, self.uncertain = None, False
        for index, message in enumerate(response.get("messages", [])):
            text = message.get("text") if message else None
            if not (message and str(message.get("safety", "")).upper() == "SAFE_TO_DISPLAY"
                    and isinstance(text, str) and text.strip()):
                continue
            if not publish_audio:
                message["publication_owner"] = "skip"
                report["skipped"] += 1
                continue  # Drain still processes audio exactly as before.
            if not self.enabled:
                message["publication_owner"] = "unity"
                report["fallback"] += 1
                continue
            if self.uncertain:
                message["publication_owner"] = "unknown"
                message["publication_error"] = "Prior ambiguous send; stop/start required"
                report["unknown"] += 1
                log.error("[ServerQuran] publication blocked after uncertain send seq=%s fragment=%s", sequence, index)
                continue
            try:
                owner = self.backend.owner(authorization)
                context = (session_id, owner, mosque)
                if self.binding is not None and self.binding != context:
                    raise PublicationError(403, "Audio session publication context cannot be reassigned")
                self.backend.authorize_context(owner, mosque)
            except Exception as exc:
                # No send has been attempted for this fragment: explicit Unity fallback is safe.
                message["publication_owner"] = "unity"
                message["publication_error"] = str(exc) if isinstance(exc, PublicationError) else "Publication authorization failed"
                report["fallback"] += 1
                log.warning("[ServerQuran] authorization unavailable; Unity fallback seq=%s fragment=%s status=%s", sequence, index, getattr(exc, "status", 500))
                continue
            self.binding = context
            report["attempted"] += 1
            try:
                self.backend.publish(mosque, text)
                message["publication_owner"] = "server"
                report["accepted"] += 1
                log.info("[ServerQuran] REST accepted seq=%s fragment=%s (not delivery confirmation)", sequence, index)
            except Exception as exc:
                # Any possibly accepted send must NOT be retried by Unity or Python.
                self.uncertain = True
                message["publication_owner"] = "unknown"
                message["publication_error"] = str(exc) if isinstance(exc, PublicationError) else "Unexpected send failure"
                report["unknown"] += 1
                log.error("[ServerQuran] send outcome unknown seq=%s fragment=%s; no retry/fallback, stop/start required", sequence, index)
        return response


publisher = SingleImamPublisher()
