"""Opt-in, ONE-Imam transport adapter. No recognition or tracking state here."""
from contextlib import nullcontext
import json
import logging
import os
import hashlib
import time
import base64
import math
from broadcast_sessions import registry, SessionError
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from display_contract import publication_metadata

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

    def token_expiry(self, authorization, owner):
        # Called ONLY AFTER Supabase verified this exact token. Claims decoded
        # here supply an expiry bound; decoding alone never authenticates it.
        try:
            payload = authorization[7:].split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            expiry = claims["exp"]
            if (claims.get("sub") != owner or isinstance(expiry, bool) or
                    not isinstance(expiry, (int, float)) or not math.isfinite(expiry) or expiry <= time.time()):
                raise ValueError()
            return expiry
        except (ValueError, KeyError, IndexError, TypeError):
            raise PublicationError(401, "Verified access token has no valid expiry bound") from None

    def authorize_mosque(self, owner, mosque):
        if not isinstance(mosque, str) or not mosque:
            raise PublicationError(403, "Unity-selected mosque is unavailable")
        rows = self.request("GET", "/rest/v1/mosque?" + urlencode({
            "imam_id": "eq." + owner, "mosque_id": "eq." + mosque,
            "select": "mosque_id", "limit": "1"}))
        if not isinstance(rows, list) or not rows or str(rows[0].get("mosque_id")) != mosque:
            raise PublicationError(403, "Selected mosque is not associated with the authenticated Imam")
    def active_broadcast(self, owner, mosque, expected_id=None):
        query = {"imam_id": "eq." + owner, "mosque_id": "eq." + mosque,
                 "status": "eq.active", "select": "id", "limit": "1"}
        if expected_id is not None:
            query["id"] = "eq." + expected_id
        rows = self.request("GET", "/rest/v1/broadcast_sessions?" + urlencode(query))
        if not isinstance(rows, list) or not rows or rows[0].get("id") is None:
            raise PublicationError(409, "Selected authenticated broadcast is not active")
        broadcast_id = str(rows[0]["id"])
        if expected_id is not None and broadcast_id != expected_id:
            raise PublicationError(409, "Bound broadcast is no longer active")
        return broadcast_id

    def authorize_context(self, owner, mosque):
        self.authorize_mosque(owner, mosque)
        return self.active_broadcast(owner, mosque)

    def publish(self, mosque, text):
        return self.publish_display(mosque, text, {})

    def publish_display(self, mosque, text, metadata):
        # Logical REST topic has NO realtime: prefix. Match existing PUBLIC join.
        self.request("POST", "/realtime/v1/api/broadcast", body={"messages": [{
            "topic": "mosque-" + mosque, "event": "prayer_packet", "private": False,
            "payload": {"action": "SHOW_QURAN", "text": text, "currentState": "",
                        **metadata}}]})


class SingleImamPublisher:
    def __init__(self, backend=None, enabled=None, sessions=None):
        self.enabled = (os.getenv("ENABLE_SERVER_QURAN_PUBLISH", "false").lower() == "true"
                        if enabled is None else enabled)
        self.backend = backend or SupabaseREST()
        self.sessions = registry if sessions is None else sessions

    def register(self, session_id, current_audio_id, authorization, mosque, broadcast_id, capability,
                 admission_guard=None):
        start = time.perf_counter()
        status = "failed"
        try:
            if not self.enabled:
                raise PublicationError(503, "Server publishing disabled; use Unity fallback")
            if not session_id or session_id != current_audio_id:
                raise PublicationError(409, "Stale audio session; reset first")
            if not broadcast_id:
                raise PublicationError(400, "Exact Unity-activated broadcast ID is required")
            owner = self.backend.owner(authorization)
            expiry = self.backend.token_expiry(authorization, owner)
            self.backend.authorize_mosque(owner, mosque)
            exact_id = self.backend.active_broadcast(owner, mosque, broadcast_id)
            # Remote authorization happens without model/session locks. Recheck
            # recognition lifetime atomically with local admission afterwards.
            with admission_guard() if admission_guard is not None else nullcontext():
                ctx = self.sessions.register(session_id, owner, mosque, exact_id, authorization, capability, expiry)
            status = "registered"
            return {"success": True, "session_id": ctx.audio_id, "mosque_id": ctx.mosque_id,
                    "broadcast_id": ctx.broadcast_id, "expires_at": ctx.expires_at,
                    "lease_seconds": self.sessions.LEASE_SECONDS}
        finally:
            log.info("[ServerQuranRegistration] status=%s registration_ms=%.2f",
                     status, (time.perf_counter() - start) * 1000)

    def finish(self, response, session_id, sequence, authorization, mosque,
               requested=False, publish_audio=True, capability=None, diagnostic_records=None):
        records=[] if diagnostic_records is None else diagnostic_records
        try:
            return self._finish(response,session_id,sequence,authorization,mosque,
                                requested,publish_audio,capability,records)
        finally:
            if diagnostic_records is None:
                for level,fmt,args in records:log.log(level,fmt,*args)

    def _finish(self, response, session_id, sequence, authorization, mosque,
                requested, publish_audio, capability, records):
        if not isinstance(response, dict) or not response.get("success"):
            return response
        if "publication" in response or not requested:
            return response
        report = {"attempted": 0, "accepted": 0, "fallback": 0, "unknown": 0, "skipped": 0}
        response["publication"] = report
        start = time.perf_counter()
        publish_ms = 0.0
        for index, message in enumerate(response.get("messages", [])):
            text = message.get("text") if message else None
            status_packet = bool(message and message.get('action')=='UPDATE_SYNC_STATUS'
                and message.get('displayType')=='SYNC_STATUS' and message.get('contractVersion')==2
                and message.get('syncStatus') in ('SYNCED','UNCERTAIN','AUDIO_UNAVAILABLE')
                and isinstance(message.get('dimensions'),dict)
                and set(message['dimensions'])=={'quran','prayer','pipeline'}
                and all(value in ('UNKNOWN','SUPPORTED','UNCERTAIN','UNAVAILABLE','NOT_APPLICABLE')
                        for value in message['dimensions'].values())
                and isinstance(message.get('reason'),str)
                and text in (None,'') and not any(key in message for key in ('surah','ayah','wordStart','wordEnd')))
            dua_end=bool(message and message.get('action')=='SHOW_INFO'
                and message.get('displayType')=='PRAYER_EVENT' and message.get('eventType')=='DUA'
                and message.get('contractVersion')==2 and message.get('duaTranscriptPhase')=='END'
                and message.get('previousState')=='DUA' and message.get('currentState') in ('STANDING_RECITATION','STANDING_UP','BOWING')
                and message.get('presentationLayer')=='DUA_TRANSCRIPT' and message.get('clearPolicy')=='CONFIRMED_DUA_EXIT'
                and type(message.get('durationMs')) is int and message['durationMs']==0
                and isinstance(message.get('duaTranscriptId'),str) and 0<len(message['duaTranscriptId'])<=256
                and type(message.get('duaSegmentIndex')) is int and 0<=message['duaSegmentIndex']<=8191 and text==''
                and not any(key in message for key in ('surah','ayah','wordStart','wordEnd'))
                and (message.get('currentState')=='STANDING_RECITATION' or message.get('duaAdmissionRevoked') is True))
            dua_invalidation=bool(message and message.get('action')=='SHOW_INFO'
                and message.get('displayType')=='PRAYER_EVENT' and message.get('eventType')=='DUA'
                and message.get('contractVersion')==2 and message.get('currentState')=='DUA'
                and message.get('duaTranscriptPhase')=='UPDATE' and message.get('duaProvisionalInvalidated') is True
                and message.get('duaSnapshotVersion')==1 and message.get('duaConfirmedText')==''
                and message.get('duaProvisionalText')=='' and text==''
                and message.get('presentationLayer')=='DUA_TRANSCRIPT' and message.get('clearPolicy')=='CONFIRMED_DUA_EXIT'
                and message.get('durationMs')==0 and isinstance(message.get('duaTranscriptId'),str)
                and type(message.get('duaSegmentIndex')) is int and 0<message['duaSegmentIndex']<=8191
                and type(message.get('duaSourceEpoch')) is int and message['duaSourceEpoch']>=0
                and message.get('safety')=='SAFE_TO_DISPLAY' and message.get('visible') is True)
            preview_cancel=bool(message and message.get('contractVersion')==2
                and message.get('displayType')=='QURAN_PREVIEW' and message.get('quranPreviewVersion')==1
                and message.get('quranPreviewPhase')=='CANCEL' and message.get('quranLocationStatus')=='PENDING'
                and isinstance(message.get('quranPreviewId'),str)
                and type(message.get('quranPreviewRevision')) is int and message['quranPreviewRevision']>0
                and message.get('safety')=='SAFE_TO_DISPLAY' and text=='')
            if not status_packet and not dua_end and not dua_invalidation and not preview_cancel and not (message and str(message.get("safety", "")).upper() == "SAFE_TO_DISPLAY"
                    and isinstance(text, str) and text.strip()):
                continue
            if not publish_audio:
                message["publication_owner"] = "skip"
                report["skipped"] += 1
                continue
            try:
                ctx = self.sessions.access(session_id, authorization, capability, mosque, renew=False)
                if ctx is None:
                    if capability:
                        message["publication_owner"] = "skip"
                        message["publication_error"] = "Publishing context unavailable; reset/start required"
                        report["skipped"] += 1
                        records.append((logging.WARNING,"[ServerQuran] scoped context unavailable seq=%s fragment=%s",( sequence, index)))
                        continue
                    raise PublicationError(409, "Publishing was not registered; Unity fallback before send")
                with ctx.lock:
                    # Recheck expiry AFTER taking the send lock (and after ASR).
                    self.sessions._expire(ctx)
                    if ctx.state != "active":
                        message["publication_owner"] = "skip"
                        message["publication_error"] = "Publishing context " + ctx.state + "; reset/start required"
                        report["skipped"] += 1
                        records.append((logging.WARNING,"[ServerQuran] context %s; publication skipped seq=%s fragment=%s",( ctx.state, sequence, index)))
                        continue
                    if ctx.uncertain:
                        message["publication_owner"] = "unknown"
                        message["publication_error"] = "Prior ambiguous send; stop/start required"
                        report["unknown"] += 1
                        continue
                    if not self.enabled:
                        raise PublicationError(503, "Server publishing disabled; Unity fallback before send")
                    # Content-free DUA controls require identity-bearing metadata.
                    # Preserve the baseline guard, including empty invalidation.
                    if (dua_end or dua_invalidation) and not callable(getattr(self.backend,'publish_display',None)):
                        message['publication_owner']='skip'
                        message['publication_error']='DUA control requires metadata-preserving publication'
                        report['skipped']+=1
                        continue
                    report["attempted"] += 1
                    send_start = time.perf_counter()
                    try:
                        publish_display = getattr(self.backend, 'publish_display', None)
                        if publish_display is not None:
                            publish_display(ctx.mosque_id, text, publication_metadata(message))
                        else:
                            # Preserve existing two-argument transport adapters.
                            self.backend.publish(ctx.mosque_id, text)
                        message["publication_owner"] = "server"
                        report["accepted"] += 1
                        records.append((logging.INFO,"[ServerQuran] REST accepted seq=%s fragment=%s (not delivery confirmation)",( sequence, index)))
                    except Exception:
                        ctx.uncertain = True
                        message["publication_owner"] = "unknown"
                        message["publication_error"] = "Send outcome unknown; no retry/fallback, stop/start required"
                        report["unknown"] += 1
                        records.append((logging.ERROR,"[ServerQuran] send outcome unknown seq=%s fragment=%s",( sequence, index)))
                    finally:
                        publish_ms += (time.perf_counter() - send_start) * 1000
            except (PublicationError, SessionError) as exc:
                message["publication_owner"] = "unity"
                message["publication_error"] = str(exc)
                report["fallback"] += 1
                records.append((logging.WARNING,"[ServerQuran] Unity fallback before send seq=%s fragment=%s status=%s",( sequence, index, exc.status)))
        total_ms = (time.perf_counter() - start) * 1000
        report["timing_ms"] = {"auth_ownership": 0.0, "active_broadcast": 0.0,
                               "rest_publish": round(publish_ms, 2), "publication_total": round(total_ms, 2)}
        records.append((logging.INFO,"[ServerQuranTiming] seq=%s auth_ownership_ms=0 active_broadcast_ms=0 rest_publish_ms=%.2f publication_total_ms=%.2f",(
                 sequence, publish_ms, total_ms)))
        return response


class RequestTimingMiddleware:
    """ASGI timing includes multipart parsing, processing, publication and response.

    Does not include proxy/network time or event-loop wait before ASGI entry.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # Legacy diagnostics share the global tracker. Leave them unchanged
        # when idle, but never let them mutate a registered Imam's ASR state.
        if scope.get("path") in ("/upload-audio", "/ws-stream"):
            if registry.owns_recognition():
                if scope.get("type") == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await send({"type": "http.response.start", "status": 409,
                                "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": b'{"success":false,"error":"Registered broadcast owns the single recognition engine"}'})
                return
            if scope.get("type") == "websocket":
                original_receive = receive
                async def guarded_receive():
                    message = await original_receive()
                    if registry.owns_recognition():
                        return {"type": "websocket.disconnect", "code": 1008}
                    return message
                receive = guarded_receive
        if scope.get("type") != "http" or scope.get("path") != "/upload-audio-context":
            return await self.app(scope, receive, send)
        start = time.perf_counter()
        status = None
        async def timed_send(message):
            nonlocal status
            if message.get("type") == "http.response.start":
                status = message.get("status")
            await send(message)
        try:
            await self.app(scope, receive, timed_send)
        finally:
            log.info("[AudioRequestTiming] status=%s total_http_ms=%.2f", status,
                     (time.perf_counter() - start) * 1000)


publisher = SingleImamPublisher()
