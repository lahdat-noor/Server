"""Session lifecycle, one source ledger and independent publication. No credentials logged."""
from threading import RLock,Condition,Thread,Event
from queue import Queue,Full
import time,hashlib,os
import logging
from azure_prayer import AzureCueBridge
from azure_session_input import AzureSessionInput,bounded_drain
from azure_types import Key

class PCMSourceClosed(ValueError):
    """Terminal source closure, not a byte mismatch or a retryable delay."""

class SourceLedger:
    """Admit ordered PCM and verify that Quran requests use identical bytes.
    
        Source admission is not speech recognition or prayer evidence. Absolute
        sample intervals and sequence identity prevent mismatched providers from
        describing different audio as one authenticated source."""
    def __init__(self,limit=16000*600,origin=0):
        self.origin=origin
        self.pcm=bytearray();self.frames={};self.next=1;self.condition=Condition();self.limit=limit
        self.quran={};self.quran_end=None;self.quran_next=1;self.failed=False;self.closed=False
    def close(self):
        with self.condition:
            self.closed=True;self.condition.notify_all()
    def append(self,seq,start,pcm):
        with self.condition:
            if self.closed:raise PCMSourceClosed('PCM_SOURCE_CLOSED')
            sig=(start,len(pcm),hashlib.sha256(pcm).hexdigest())
            if seq in self.frames:
                if self.frames[seq]!=sig:raise ValueError('PCM_RETRY_CONFLICT')
                return False
            if (self.failed or seq!=self.next or start!=self.origin+len(self.pcm)//2 or not pcm
                    or len(pcm)%2 or len(pcm)>3200 or (len(self.pcm)+len(pcm))//2>self.limit):
                raise ValueError('PCM_ORDER_SIZE_OR_LIMIT')
            self.frames[seq]=sig;self.next+=1;self.pcm.extend(pcm);self.condition.notify_all();return True
    def verify_quran(self,seq,start,pcm,timeout=3):
        end=start+len(pcm)//2;deadline=time.monotonic()+timeout
        with self.condition:
            while self.origin+len(self.pcm)//2<end and not self.failed and not self.closed:
                left=deadline-time.monotonic()
                if left<=0:raise TimeoutError('PCM_SOURCE_NOT_AVAILABLE')
                self.condition.wait(left)
            if self.closed:raise PCMSourceClosed('PCM_SOURCE_CLOSED')
            if start<self.origin or self.failed or bytes(self.pcm[(start-self.origin)*2:(end-self.origin)*2])!=pcm:
                self.failed=True;raise ValueError('QURAN_PCM_MISMATCH')
            sig=(start,end,hashlib.sha256(pcm).hexdigest())
            if seq in self.quran:
                if self.quran[seq]!=sig:raise ValueError('QURAN_RETRY_CONFLICT')
                return False
            if seq!=self.quran_next or (self.quran_end is not None and start!=self.quran_end):
                raise ValueError('QURAN_SOURCE_ORDER')
            self.quran[seq]=sig;self.quran_next+=1;self.quran_end=end;self.condition.notify_all();return True
    def wait_quran_tail(self,timeout=15,expected=None):
        deadline=time.monotonic()+timeout
        with self.condition:
            target=self.origin+len(self.pcm)//2 if expected is None else expected
            if target<self.origin or target>self.origin+len(self.pcm)//2 or self.origin+len(self.pcm)//2-target>=1280:return False
            while self.quran_end!=target and self.pcm and not self.failed and not self.closed:
                left=deadline-time.monotonic()
                if left<=0:return False
                self.condition.wait(left)
            return not self.failed and (not self.pcm or self.quran_end==target)

class SessionService:
    """Own one authenticated transport generation and its publication worker.
    
        Recognition and synchronization changes wake an independent publisher.
        Owner/service checks serialize publication and cleanup; successful backend
        publication does not establish downstream client receipt or rendering."""
    def __init__(self,server,session,authorization,capability,factory,streaming,generation=0):
        self.generation=generation;self.source_bound=generation==0;self.socket_claimed=False
        self.restored=generation==0;self.fresh_quran=False;self.resume_id=None;self.gap_floor=0
        self.server=server;self.session=session;self.auth=authorization;self.cap=capability
        self.owner=session.azure_owner;self.lock=RLock();self.state='STARTING';self.error=None
        self.ledger=SourceLedger();self.ordinal=getattr(session,"azure_ordinal",0);self.attempted=[];self.responses=[]
        self.wakes=Queue(1);self.closed=False;self.final_reply=None
        self.final_done=Event();self.close_done=Event()
        self.bridge=AzureCueBridge(session,self.owner.broadcast_id)
        if streaming and generation==0:session.prayer.quran_origin=None
        session.prayer.external_publisher=True
        self.bridge.notify=self.wake
        try:self.feeder=AzureSessionInput(self.bridge,factory(Key(*self.bridge.identity)))
        except Exception:
            self.bridge.close();self.state='FAILED';raise
        self.worker=Thread(target=self._publish_loop,daemon=True,name='prayer-publish-'+session.session_id)
        self.sync_visible=False
        self.sync_published=None
        self.previous_sync_callback=session.prayer.sync.on_sync_status_changed
        session.prayer.sync.on_sync_status_changed=self.sync_changed
        self.worker.start();self.state='READY'
    def sync_changed(self,previous,current,reason):
        # Called under SyncStatus.lock: never acquire owner/state/publication locks.
        # The publisher samples the CURRENT snapshot at its linearization point.
        self.wake()
        if self.previous_sync_callback:self.previous_sync_callback(previous,current,reason)
    def wake(self):
        try:self.wakes.put_nowait(True)
        except Full:pass
    def frame(self,seq,start,pcm):
        with self.lock:
            if (self.closed or self.session.prayer.bridge is not self.bridge or not self.source_bound or self.state!='READY' or self.feeder.error or self.feeder.adapter.error
                    or self.session.prayer._closed_owner(self.bridge)):
                self.bridge.error='AZURE_STREAM_NOT_READY';raise RuntimeError('AZURE_STREAM_NOT_READY')
            if self.ledger.append(seq,start,pcm):
                self.bridge.feed_pcm(seq,start,pcm);self.feeder.submit(self.bridge,pcm)
            return dict(sequence=seq,admitted_samples=self.ledger.origin+len(self.ledger.pcm)//2,
                transport_generation=self.generation,recovered=self.restored)
    def bind_source(self,origin):
        from prayer_recovery import bind_source
        return bind_source(self,origin)
    def check_recovery(self):
        from prayer_recovery import check_recovery
        return check_recovery(self)
    def _publish_loop(self):
        while True:
            marker=self.wakes.get()
            try:
                if marker is None:return
                self.publish()
            except Exception:self.error='PRAYER_PUBLICATION_FAILED';self.bridge.error=self.error
            finally:self.wakes.task_done()
    def publish(self):
        diagnostics=[]
        try:
            return self._publish_locked(diagnostics)
        finally:
            log=logging.getLogger('uvicorn.error')
            for level,fmt,args in diagnostics:log.log(level,fmt,*args)

    def _publish_locked(self, diagnostics):
        """Publish current events and explicit warning dimensions under ownership.
        
                diagnostics receives audit observations. UNKNOWN is not itself an
                explicit Quran/pipeline warning; UNCERTAIN and UNAVAILABLE are. Prayer
                uncertainty remains a separate dimension. Silence alone is not fresh
                contradictory evidence and must not manufacture a Quran warning."""
        p=self.session.prayer
        with self.owner.lock,p.state_lock:
            if self.owner.state!='active' or self.owner.uncertain or self.error:
                if p.pending_events:
                    diagnostics.append((logging.WARNING,'[PrayerPublish] session=%s stage=blocked owner=%s uncertain=%s error=%s pending=%s',(self.session.session_id,self.owner.state,self.owner.uncertain,self.error,len(p.pending_events))))
                return
            events,p.pending_events=p.pending_events,[]
            snapshot=p.sync.snapshot()
            visible=any(value in ('UNCERTAIN','UNAVAILABLE') for value in snapshot['dimensions'].values())
            status_identity=(snapshot['status'],tuple(sorted(snapshot['dimensions'].items())))
            if visible!=self.sync_visible or (visible and status_identity!=self.sync_published):
                self.sync_visible=visible
                self.sync_published=status_identity
                events.append(dict(action='UPDATE_SYNC_STATUS',displayType='SYNC_STATUS',contractVersion=2,
                    text='',syncStatus=snapshot['status'],dimensions=snapshot['dimensions'],reason=snapshot['reason']))
            for event in events:
                if event.get('evidence',{}).get('cue')=='AMEEN' and not p.ameen.can_publish(self.session,event):continue
                self.ordinal+=1;self.session.azure_ordinal=self.ordinal;self.session.display_sequence+=1
                event.update(sessionId=self.session.session_id,broadcastSessionId=self.owner.broadcast_id,
                    sequenceNumber=self.session.continuous_audio_context.next_sequence-1,
                    fragmentIndex=0,messageId=f'{self.session.session_id}:azure:{self.ordinal}',
                    displaySequence=self.session.display_sequence)
                if event.get('displayType')=='PRAYER_EVENT':event['clearTargetMessageId']=event['messageId']
                response=dict(success=True,messages=[event])
                self.attempted.append(event['messageId'])

                diagnostics.append((logging.INFO,'[PrayerPublish] session=%s stage=attempt message=%s display=%s result=%s state=%s monotonic_ns=%s',(self.session.session_id,event['messageId'],event['displaySequence'],event.get('evidence',{}).get('resultId'),event.get('currentState'),time.perf_counter_ns())))
                try:
                    self.server.publisher.finish(response,self.session.session_id,event['sequenceNumber'],
                        self.auth,self.owner.mosque_id,True,True,self.cap,diagnostic_records=diagnostics)
                except Exception as exc:
                    diagnostics.append((logging.ERROR,'[PrayerPublish] session=%s stage=exception message=%s errorType=%s',(self.session.session_id,event['messageId'],type(exc).__name__)))
                    raise
                diagnostics.append((logging.INFO,'[PrayerPublish] session=%s stage=result message=%s display=%s owner=%s errorPresent=%s deliveryConfirmed=false monotonic_ns=%s',(self.session.session_id,event['messageId'],event['displaySequence'],event.get('publication_owner'),bool(event.get('publication_error')),time.perf_counter_ns())))
                self.responses.append(response)
                if event.get('publication_owner')!='server':
                    self.error='PRAYER_PUBLICATION_NOT_CONFIRMED';self.bridge.error=self.error
    def finalize(self,require_quran=True,expected_quran_end=None):
        with self.lock:
            if self.final_reply is not None:return self.final_reply
            waiting=self.state=='DRAINING'
            if not waiting:self.state='DRAINING'
        if waiting:
            if not self.final_done.wait(60):
                return dict(success=False,azure_finalized=False,error='FINALIZATION_TIMEOUT')
            return self.final_reply
        failure=None
        logging.getLogger('uvicorn.error').info('[PrayerFinalize] session=%s stage=begin generation=%s pcm_end=%s written=%s quran_end=%s pending=%s',self.session.session_id,self.generation,self.ledger.origin+len(self.ledger.pcm)//2,self.feeder.written,self.ledger.quran_end,len(self.session.prayer.pending_events))
        try:
            self.feeder.close()  # EOF first, bounded SDK callbacks, then bridge drain.
            self.bridge.drain();self.wake();bounded_drain(self.wakes)
            if self.error:failure=self.error
            if not failure and require_quran and not self.ledger.wait_quran_tail(expected=expected_quran_end):
                failure='QURAN_TAIL_NOT_ADMITTED'
        except Exception:failure='AZURE_FINALIZATION_FAILED'
        self.final_reply=dict(success=failure is None,azure_finalized=True,error=failure,transport_generation=self.generation,
            prayer_state=self.session.prayer.machine.state,published=len(self.attempted),
            quran_uploaded_range_verified=bool(self.ledger.quran) and failure is None,
            prayer_only_prefix_samples=(next(iter(self.ledger.quran.values()))[0]-self.ledger.origin) if self.ledger.quran else 0,
            prayer_only_suffix_samples=(self.ledger.origin+len(self.ledger.pcm)//2-self.ledger.quran_end) if self.ledger.quran_end is not None else None,
            all_pcm_verified_against_quran=bool(self.ledger.quran)
                and next(iter(self.ledger.quran.values()))[0]==self.ledger.origin and self.ledger.quran_end==self.ledger.origin+len(self.ledger.pcm)//2)
        self.state='FINALIZED' if failure is None else 'FAILED'
        logging.getLogger('uvicorn.error').info('[PrayerFinalize] session=%s stage=done generation=%s state=%s error=%s written=%s pcm_end=%s quran_end=%s published=%s',self.session.session_id,self.generation,self.session.prayer.machine.state,failure,self.feeder.written,self.ledger.origin+len(self.ledger.pcm)//2,self.ledger.quran_end,len(self.attempted))
        self.final_done.set()
        return self.final_reply
    def close(self):
        with self.lock:
            waiting=self.closed
            if not waiting:self.closed=True
        if waiting:
            if not self.close_done.wait(60):raise RuntimeError('PREVIOUS_CLEANUP_PENDING')
            return
        try:
            self.ledger.close()  # Cancel pending admission, not the public prayer.
            try:self.finalize(require_quran=False)
            finally:
                self.wakes.put(None);self.worker.join(5)
                try:self.bridge.close()
                except RuntimeError:self.error=self.error or self.bridge.error or 'BRIDGE_CLEANUP_FAILED'
                finally:
                    if self.session.prayer.sync.on_sync_status_changed==self.sync_changed:
                        self.session.prayer.sync.on_sync_status_changed=self.previous_sync_callback
                    self.auth=self.cap=''
                if self.worker.is_alive():raise RuntimeError('PUBLISH_WORKER_TIMEOUT')
        finally:self.close_done.set()

class PrayerServices:
    """Coordinate creation and cleanup of authenticated per-session prayer services.
    
    The shared recognizer factory is injectable for offline tests. Production SDK
    startup remains an explicit lifecycle operation, never an import side effect."""
    def __init__(self,server,factory=None,streaming=True):
        self.server=server;self.lock=RLock();self.sessions={};self.failures={};self.streaming=streaming
        self.retired={};self.recovery_gates={} 
        self.factory=factory or self.real_factory
        self.stopping=False
        self.reaper=Thread(target=self._reap,daemon=True,name='azure-session-expiry')
        self.reaper.start()
    def _reap(self):
        while not self.stopping:
            time.sleep(.25)
            for sid,service in list(self.sessions.items()):
                service.check_recovery()
                if (service.session.closed or service.owner.state!='active'
                        or service.feeder.error or service.feeder.adapter.error or service.bridge.error
                        or time.monotonic()>=service.owner.lease_until or time.time()>=service.owner.expires_at):
                    if service.owner.state=='active' and not service.session.closed:
                        service.bridge.error=service.bridge.error or service.feeder.error or service.feeder.adapter.error or 'AUDIO_OWNER_UNAVAILABLE'
                    try:self.close(sid)
                    except Exception:service.error='EXPIRY_CLEANUP_FAILED'
            with self.lock:
                for sid,service in list(self.retired.items()):
                    if (service.session.closed or service.owner.state!='active'
                            or time.monotonic()>=service.owner.lease_until or time.time()>=service.owner.expires_at):
                        self.retired.pop(sid,None);self.recovery_gates.pop(sid,None)

    @staticmethod
    def real_factory(key):
        from real_azure_adapter import RealAzureAdapter
        return RealAzureAdapter(key,allow_cloud=os.environ.get('LAHDAT_ENABLE_REAL_AZURE')=='1')
    def prepare(self,sid,auth,cap,cancelled=None):
        with self.lock:
            if sid in self.failures:raise RuntimeError('RESET_REQUIRED_AFTER_AZURE_START_FAILURE')
            session=self.server.recognition_sessions.get(sid)
            owner=self.server.registry.access(sid,auth,cap,renew=False)
            if owner is None or owner.state!='active' or session.prayer is None:
                raise ValueError('ADMITTED_CONTEXT_REQUIRED')
            if sid in self.sessions:
                if self.sessions[sid].state!='READY' or self.sessions[sid].bridge.error:
                    raise RuntimeError('RESET_REQUIRED_AFTER_FINALIZATION')
                return self.sessions[sid]
            try:service=SessionService(self.server,session,auth,cap,self.factory,self.streaming)
            except Exception:
                self.failures[sid]=True;session.prayer=None;raise
            if cancelled is not None and cancelled.is_set():
                service.close();self.failures[sid]=True;session.prayer=None
                raise RuntimeError('AZURE_START_CANCELLED')
            self.sessions[sid]=service;return service
    def get(self,sid,auth,cap):
        owner=self.server.registry.access(sid,auth,cap,renew=True)
        if owner is None or owner.state!='active':raise ValueError('ACTIVE_BROADCAST_REQUIRED')
        service=self.sessions[sid]
        if service.session.closed:raise ValueError('SESSION_RETIRED')
        return service
    def close(self,sid=None,expected_service=None):
        if expected_service is not None and self.sessions.get(sid) is not expected_service:return
        if sid is None:self.stopping=True
        with self.lock:items=[(sid,self.sessions[sid])] if sid in self.sessions else list(self.sessions.items()) if sid is None else []
        for key,service in items:
            try:service.close()
            finally:
                with self.lock:
                    if self.sessions.get(key) is service:
                        self.sessions.pop(key,None);self.retired[key]=service;self.failures[key]=True
