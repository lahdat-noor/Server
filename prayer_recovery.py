"""Authenticated, bounded transport-generation restart; never resets a prayer."""
from threading import RLock
import time,re

class RecoveryError(ValueError):
    def __init__(self,code,status=409,retryable=False):
        self.code=code;self.status=status;self.retryable=retryable
        super().__init__(code)

def gate(manager,sid):
    with manager.lock:return manager.recovery_gates.setdefault(sid,RLock())

def validate_generation(manager,service,generation):
    if (generation!=service.generation or manager.sessions.get(service.session.session_id) is not service
            or service.closed):raise RecoveryError('STALE_TRANSPORT_GENERATION')

def recover(manager,sid,auth,cap,broadcast,expected,recovery_id,cancelled):
    # Authenticate before accessing any idempotency/cache state.
    """Replace a failed audio generation without replacing the prayer session.
    
        Authenticate auth/cap/broadcast before idempotency lookup. expected and
        recovery_id bind a bounded, serialized restart; cancelled prevents an
        abandoned request from installing new resources. Return generation/source
        metadata, not recovered posture or a reconstructed movement history.
    
        Acoustic hypotheses and temporary evidence are discarded across the gap;
        canonical trackers and last-confirmed machine history remain. Active
        planned prayers lose count confidence because the gap cannot establish
        movement history; posture recovery must not certify missing rakahs.
        Lifecycle boundaries and existing open-ended recovery remain unchanged."""
    owner=manager.server.registry.access(sid,auth,cap,renew=True)
    if owner is None or owner.state!='active' or owner.broadcast_id!=str(broadcast):
        raise RecoveryError('ACTIVE_BROADCAST_REQUIRED',403)
    if owner.uncertain:raise RecoveryError('PUBLICATION_OUTCOME_UNCERTAIN')
    if type(expected) is not int or expected<0 or not re.fullmatch(r'[a-zA-Z0-9_-]{16,64}',recovery_id or ''):
        raise RecoveryError('INVALID_RECOVERY_REQUEST')
    lock=gate(manager,sid)
    if not lock.acquire(timeout=2):raise RecoveryError('RECOVERY_BUSY',503,True)
    try:
        prior=manager.sessions.get(sid) or manager.retired.get(sid)
        if prior is None:raise RecoveryError('ADMITTED_CONTEXT_REQUIRED')
        if prior.resume_id==recovery_id and prior.generation==expected+1:
            return response(prior)
        if prior.generation!=expected:raise RecoveryError('STALE_TRANSPORT_GENERATION')
        if expected>=8:raise RecoveryError('RECOVERY_LIMIT_REACHED')
        fatal=('MISMATCH','PUBLICATION','OUTCOME_UNKNOWN','CAPACITY','LIMIT')
        if any(x in str(prior.error or prior.bridge.error or '') for x in fatal):
            raise RecoveryError('UNSAFE_RECOVERY_CONDITION')
        session=prior.session;p=session.prayer
        # An in-flight HTTP request holds this same gate through publication.
        # No model lock is acquired in the opposite order.
        p.sync.set_sync_status('pipeline','UNAVAILABLE','RECOVERY_IN_PROGRESS','TRANSPORT_RECOVERY')
        prior.bridge.error='TRANSPORT_RETIRED'
        prior.close()  # Complete bounded SDK/worker teardown before replacement.
        if owner.uncertain or any(x in str(prior.error or prior.bridge.error or "") for x in fatal):
            raise RecoveryError("UNSAFE_RECOVERY_CONDITION")
        if any(t.is_alive() for t in (prior.worker,prior.feeder.worker,prior.bridge.worker)):
            raise RecoveryError("PREVIOUS_RESOURCES_STILL_RUNNING")
        prior_end=prior.ledger.origin+len(prior.ledger.pcm)//2
        quran_end=prior.ledger.quran_end
        with manager.lock:
            manager.sessions.pop(sid,None);manager.retired[sid]=prior
        if cancelled.is_set():raise RecoveryError('RECOVERY_CANCELLED',503,True)
        with session.lock,owner.lock,p.state_lock:
            state=session.continuous_audio_context
            # Discard only acoustic/temporary evidence across the known gap.
            # Keep session_id, next_sequence, trackers, cursor, machine and IDs.
            import numpy as np
            state.samples=np.empty(0,dtype=np.float32)
            state.context_epoch+=1;state.last_sequence_response=None
            state.last_normalized_hypothesis='';state.last_transcription='';state.identical_hypothesis_count=0
            state.no_new_word_updates=0;state.inference_window_start_sample=0;state.inference_window_length_samples=0
            state.last_basmala_recovery_at_sample=-1;state.basmala_recovery_attempts=0;state.last_basmala_recovery_island_end_sample=-1
            from prayer_runtime import RollingEvidence
            from prayer_utterance import UtteranceAudio
            p.evidence=RollingEvidence();p.utterance=UtteranceAudio()
            p.ambiguous_cues=[];p.standing_probe=None;p.quran_observations=[];p.quran_expectation=None
            p.known_standing_boundary=None;p.weak_quran_updates=0;p.quran_activity_total=0
            p.ameen.context=None;p.ameen.scope=None
            p.transport_gap_pending=True
            if not p.context.open_ended and p.machine.state not in ('OFFLINE','ALIGNING_ROWS','GROUP_COMPLETE','PRAYER_COMPLETE'):
                p.rakah_confidence='UNCERTAIN'
            p.revision+=1
            # A lost interval does not prove movement or a new rakah.
            p.sync.set_sync_status('prayer','UNCERTAIN','AUDIO_GAP_MOVEMENT_UNKNOWN','TRANSPORT_RECOVERY')
            if p.machine.quran_allowed():p.sync.set_sync_status('quran','UNCERTAIN','AUDIO_GAP_REQUIRES_FRESH_EVIDENCE','TRANSPORT_RECOVERY')
        from prayer_service import SessionService
        if owner.state!='active' or time.monotonic()>=owner.lease_until or time.time()>=owner.expires_at:
            raise RecoveryError('ACTIVE_BROADCAST_REQUIRED',403)
        try:
            service=SessionService(manager.server,session,auth,cap,manager.factory,True,generation=expected+1)
            service.resume_id=recovery_id;service.gap_floor=prior_end;service.prior_quran_end=quran_end
            if cancelled.is_set() or owner.state!='active' or time.monotonic()>=owner.lease_until or time.time()>=owner.expires_at:
                service.bridge.error='RECOVERY_CANCELLED';service.close()
                raise RecoveryError('RECOVERY_CANCELLED',503,True)
        except RecoveryError:
            # Leave the same prayer intact and the old terminal source visible.
            p.bridge=prior.bridge
            raise
        except Exception:
            p.bridge=prior.bridge
            raise RecoveryError('SDK_RESTART_FAILED',503,True) from None
        with manager.lock:
            manager.sessions[sid]=service;manager.failures.pop(sid,None)
        service.wake()
        return response(service)
    finally:lock.release()

def response(service):
    return dict(success=True,transport_generation=service.generation,source_bound=service.source_bound,source_prepared=not service.closed,
        next_quran_sequence=service.session.continuous_audio_context.next_sequence,
        recovery_restored=service.restored,requires_fresh_source_start=True,
        sessionId=service.session.session_id,broadcastSessionId=service.owner.broadcast_id)

def bind_source(service,origin):
    """Bind one fresh absolute capture origin to the authenticated generation.
    
        origin must lie within the bounded admitted gap. Reset source floors and
        record the discontinuity without inventing audio or advancing Quran words.
        Return source-admission metadata; this does not confirm recognition."""
    if type(origin) is not int or origin<service.gap_floor or origin-service.gap_floor>16000*60:
        raise RecoveryError('INVALID_FRESH_SOURCE_BOUNDARY')
    with service.lock,service.owner.lock,service.session.prayer.state_lock:
        if service.source_bound or service.closed:raise RecoveryError('SOURCE_ALREADY_BOUND_OR_CLOSED')
        p=service.session.prayer
        service.ledger.origin=origin
        service.ledger.quran_next=service.session.continuous_audio_context.next_sequence
        service.bridge.origin=origin;service.bridge.fed=origin
        p.quran_origin=origin;p.quran_audio_floor=origin;p.recitation_boundary=origin
        p.evidence.last_cue_end=origin
        gaps=getattr(service.session,'transport_gaps',[])
        gaps.append(dict(generation=service.generation,pcmGapStart=service.gap_floor,
            quranGapStart=service.prior_quran_end,sourceStart=origin,
            context_epoch=service.session.continuous_audio_context.context_epoch))
        service.session.transport_gaps=gaps[-8:]
        service.source_bound=True
    return dict(source_bound=True,transport_generation=service.generation,source_origin=origin,
        admitted_samples=origin,sequence=0,recovered=False)

def check_recovery(service):
    """Restore pipeline support only after fresh processing and SDK start.
    
        fresh_quran denotes a successfully processed request, not necessarily
        recognized canonical words. Pipeline health therefore cannot independently
        certify Quran position, prayer posture or rakah count."""
    if service.restored or service.closed or not service.source_bound or not service.fresh_quran:return
    a=service.feeder.adapter
    # session_started is supplied by the real SDK adapter, not a WSS handshake.
    if service.feeder.written<1600 or not getattr(a,'session_id',None) or a.error or service.feeder.error or service.bridge.error:return
    with service.owner.lock,service.session.prayer.state_lock:
        if service.closed or service.session.prayer.bridge is not service.bridge:return
        service.restored=True
        service.session.prayer.sync.set_sync_status('pipeline','SUPPORTED','FRESH_AUDIO_PROCESSED_SDK_STARTED','TRANSPORT_RECOVERY')
