"""Controlled integration entrypoint: authenticated PCM socket + original Quran routes."""
import asyncio,json,io,struct,os,logging,time
from threading import Event
from collections import deque
import soundfile as sf
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.websockets import WebSocket,WebSocketDisconnect
from prayer_service import PrayerServices,PCMSourceClosed
from prayer_recovery import recover,gate,validate_generation,RecoveryError
from prayer_context import context_receipt, backend_revision, log_context

def _set_quran_origin(service, origin):
    with service.session.prayer.state_lock:
        if service.session.prayer.quran_origin is None:service.session.prayer.quran_origin=origin

class AzureIntegratedApp:
    def __init__(self,server,factory=None):
        self.server=server;self.services=PrayerServices(server,factory,streaming=True)
        self.slots=asyncio.Semaphore(8)
    @staticmethod
    def _admit_pcm_with_trace(service, seq, start, pcm, row):
        row['worker_start_ns']=time.perf_counter_ns()
        try:return service.frame(seq,start,pcm)
        except Exception as exc:
            row['admission_error']=type(exc).__name__
            raise
        finally:row['admission_end_ns']=time.perf_counter_ns()

    @staticmethod
    def _pcm_ack_snapshot(trace):
        return dict(sessionId=trace['sessionId'],broadcastSessionId=trace['broadcastSessionId'],
            transportGeneration=trace['transportGeneration'],clock='server_perf_counter_ns',
            origin_ns=trace['origin_ns'],snapshot_ns=time.perf_counter_ns(),utc_ns=time.time_ns(),
            capacity=64,totalFrames=trace['total'],failure=trace['failure'],
            records=[dict(row) for row in trace['rows']])

    def pcm_ack_diagnostic_snapshot(self,session_id):
        # Explicit local/operator inspection only; not a new HTTP/WS protocol.
        service=self.services.sessions.get(session_id) or self.services.retired.get(session_id)
        trace=getattr(service,'pcm_ack_trace',None)
        return self._pcm_ack_snapshot(trace) if trace is not None else None

    def _emit_pcm_ack_failure(self,trace):
        if trace['emitted']:return
        trace['emitted']=True
        try:
            snapshot=self._pcm_ack_snapshot(trace)
            def write():
                try:logging.getLogger('uvicorn.error').warning('[PCMAckTrace] %s',json.dumps(snapshot,separators=(',',':')))
                except Exception:pass  # Diagnostics never affect cleanup or recovery.
            asyncio.get_running_loop().run_in_executor(None,write)
        except Exception:pass

    def broadcast_ready(self, mosque, broadcast_id):
        # Public discovery only: no credentials, recognizer creation, database
        # requests or lease renewal. Busy/ambiguous initialization fails closed.
        if self.server.recognizer_model is None or not self.services.lock.acquire(False):return False
        try:
            if self.services.stopping:return False
            candidates=[s for s in self.services.sessions.values()
                if s.owner.mosque_id==mosque and s.owner.broadcast_id==broadcast_id]
        finally:self.services.lock.release()
        if len(candidates)!=1:return False
        service=candidates[0];owner=service.owner
        if not owner.lock.acquire(False):return False
        try:
            if not service.lock.acquire(False):return False
            try:
                return bool(owner.state=='active' and not owner.uncertain
                    and time.monotonic()<owner.lease_until and time.time()<owner.expires_at
                    and service.state=='READY' and not service.closed and not service.error
                    and not service.session.closed and service.source_bound
                    and getattr(service,'join_pcm_connected',False)
                    and not service.bridge.error and not service.bridge.closed
                    and not service.feeder.error and not service.feeder.closed)
            finally:service.lock.release()
        finally:owner.lock.release()

    async def __call__(self,scope,receive,send):
        if scope['type']=='websocket':return await self.socket(scope,receive,send)
        if scope['type']=='lifespan':
            while True:
                e=await receive()
                if e['type']=='lifespan.startup':await send({'type':'lifespan.startup.complete'})
                else:
                    await asyncio.to_thread(self.services.close)
                    await send({'type':'lifespan.shutdown.complete'});return
        if scope['type']!='http':return await self.server.app(scope,receive,send)
        if scope['method']=='GET' and scope['path']=='/broadcast-readiness':
            query=Request(scope).query_params
            mosque=query.get('mosque_id','');broadcast_id=query.get('broadcast_session_id','')
            valid=bool(mosque and broadcast_id and len(mosque)<=128 and len(broadcast_id)<=128)
            reply=dict(ready=self.broadcast_ready(mosque,broadcast_id) if valid else False,
                mosqueId=mosque if valid else '',broadcastSessionId=broadcast_id if valid else '')
            return await JSONResponse(reply,200 if valid else 400,
                headers={'Cache-Control':'no-store'})(scope,receive,send)
        if scope['method']=='GET' and scope['path']=='/runtime-readiness':
            # Local native allocation only: never instantiate a recognizer or use credentials.
            import platform
            result=dict(probeVersion=1,recognitionStarted=False,
                python=platform.python_version(),platform=platform.system(),machine=platform.machine(),
                processId=os.getpid(),configuredWorkers=1,
                workerCountAttested=False,modelInitialized=self.server.recognizer_model is not None,
                activationEnabled=os.environ.get('LAHDAT_ENABLE_REAL_AZURE')=='1')
            try:
                import azure.cognitiveservices.speech as speech
                fmt=speech.audio.AudioStreamFormat(samples_per_second=16000,bits_per_sample=16,channels=1)
                stream=speech.audio.PushAudioInputStream(stream_format=fmt)
                stream.close()
                result.update(azureSdkVersion=speech.__version__,azureNativePcmReady=True)
            except Exception as exc:
                result.update(azureNativePcmReady=False,errorType=type(exc).__name__)
            result['ready']=result['modelInitialized'] and result['azureNativePcmReady']
            return await JSONResponse(result,200 if result['ready'] else 503)(scope,receive,send)
        raw=bytearray()
        while True:
            e=await receive()
            if e['type']=='http.disconnect':return
            raw.extend(e.get('body',b''))
            if len(raw)>2000000:return await JSONResponse({'success':False},413)(scope,receive,send)
            if not e.get('more_body'):break
        def reader():
            done=False
            async def read():
                nonlocal done
                if not done:done=True;return dict(type='http.request',body=bytes(raw),more_body=False)
                await asyncio.Event().wait()
            return read
        req=Request(scope,reader());path=scope['path'];sid=None
        auth=req.headers.get('authorization');cap=req.headers.get('x-quran-session')
        form={};stop_finalization=None;service=None;upload_generation=None
        if scope['method']=='POST':
            try:
                parsed=await req.form();form=dict(parsed);sid=form.get('session_id')
                if path in ('/confirm-post-prayer-speech','/general-speech-context'):
                    service=await asyncio.to_thread(self.services.get,sid,auth,cap)
                    def confirm():
                        with service.owner.lock, service.session.prayer.state_lock:
                            if (str(form.get('broadcast_session_id')) != service.owner.broadcast_id
                                    or service.owner.state != 'active' or service.owner.uncertain
                                    or time.monotonic() >= service.owner.lease_until
                                    or time.time() >= service.owner.expires_at):
                                raise ValueError('SPEECH_COMPLETION_OWNER_CONFLICT')
                            if path=='/general-speech-context':
                                p=service.session.prayer
                                return dict(success=True,groupId=p.machine.group.identity,
                                    revision=p.revision,transportGeneration=service.generation,
                                    currentState=p.machine.state,structureMode=p.context.structure_mode,
                                    completionAlreadyConfirmed=getattr(p,'speech_confirmation',None) is not None)
                            return service.session.prayer.confirm_general_speech_completion(
                                service.session, form.get('group_id'), int(form['expected_revision']),
                                int(form['expected_generation']), service)
                    reply=await asyncio.to_thread(confirm)
                    return await JSONResponse(reply)(scope,receive,send)
                if path=='/recover-prayer-audio':
                    cancelled=Event()
                    async def watch_recovery_disconnect():
                        while True:
                            if (await receive())['type']=='http.disconnect':cancelled.set();return
                    watcher=asyncio.create_task(watch_recovery_disconnect())
                    try:
                        reply=await asyncio.to_thread(recover,self.services,sid,auth,cap,
                            form.get('broadcast_session_id'),int(form['expected_generation']),form.get('recovery_id'),cancelled)
                    except asyncio.CancelledError:
                        cancelled.set();raise
                    finally:watcher.cancel()
                    return await JSONResponse(reply)(scope,receive,send)
                if path=='/finalize-prayer-audio':
                    service=await asyncio.to_thread(self.services.get,sid,auth,cap)
                    expected=int(form['expected_quran_end']) if form.get('expected_quran_end') is not None else None
                    reply=await asyncio.to_thread(service.finalize,expected_quran_end=expected)
                    return await JSONResponse(reply,200 if reply['success'] else 503)(scope,receive,send)
                if path=='/upload-audio-context':
                    service=await asyncio.to_thread(self.services.get,sid,auth,cap)
                    upload_generation=int(req.headers.get('x-prayer-generation','0'))
                    validate_generation(self.services,service,upload_generation)
                    if not service.source_bound:raise RecoveryError('FRESH_SOURCE_START_REQUIRED')
                    body=await form['audio'].read();info=sf.info(io.BytesIO(body))
                    if (info.samplerate,info.channels,info.subtype)!=(16000,1,'PCM_16'):
                        raise ValueError('PCM_FORMAT')
                    pcm=sf.read(io.BytesIO(body),dtype='int16')[0].astype('<i2').tobytes()
                    origin=int(req.headers['x-quran-capture-start'])
                    admission_started=time.monotonic()
                    try:await asyncio.to_thread(service.ledger.verify_quran,int(form['sequence_number']),origin,pcm)
                    except (TimeoutError,PCMSourceClosed) as exc:
                        with service.ledger.condition:
                            closed=service.ledger.closed
                            admitted=service.ledger.origin+len(service.ledger.pcm)//2
                        detail='PCM_SOURCE_CLOSED' if closed else 'PCM_SOURCE_NOT_AVAILABLE'
                        diagnostics=dict(sessionId=sid,sequenceNumber=int(form['sequence_number']),
                            expectedPcmEndSample=origin+len(pcm)//2,admittedPcmEndSample=admitted,
                            waitedMs=round((time.monotonic()-admission_started)*1000,2),retryable=not closed)
                        logging.getLogger('uvicorn.error').warning('[PCMAdmission] %s %s',detail,json.dumps(diagnostics))
                        return await JSONResponse(dict(success=False,error='AZURE_ADMISSION_FAILED',
                            errorType=type(exc).__name__,detailCode=detail,**diagnostics),409 if closed else 503)(scope,receive,send)
                    except ValueError:
                        service.bridge.error='QURAN_PCM_MISMATCH';raise
                    await asyncio.to_thread(_set_quran_origin,service,origin)
                if path=='/stop-broadcast-publication' and sid in self.services.sessions:
                    service=await asyncio.to_thread(self.services.get,sid,auth,cap)
                    service.ledger.close()  # Explicit stop cancels source waits, not a recoverable delay.
                    stop_finalization=await asyncio.to_thread(service.finalize)
                    # Failed recognition finalization must not prevent stopping
                    # publication ownership and closing the SDK.
                    await asyncio.to_thread(self.services.close,sid)
                if path=='/reset-session' and form.get('quran_previous_session_id'):
                    old=form['quran_previous_session_id']
                    self.server.recognition_sessions.require_reset_proof(old,cap)
                    self.server.registry.access(old,auth,cap,renew=False)
                    await asyncio.to_thread(self.services.close,old)
            except Exception as exc:
                status=getattr(exc,'status',503 if isinstance(exc,(TimeoutError,RuntimeError)) else 409)
                if path=='/initialize-prayer-context':
                    log_context('[PrayerContextRejected]', dict(context_receipt(form.get('context_json')),
                        reason='INVALID_REQUEST_OR_ADMISSION',status=status,stage='AZURE_ADMISSION'))
                return await JSONResponse(dict(success=False,error='AZURE_ADMISSION_FAILED',errorType=type(exc).__name__,detailCode=getattr(exc,'code','ADMISSION_REJECTED'),retryable=getattr(exc,'retryable',False)),status)(scope,receive,send)
        captured=[]
        async def capture(e):captured.append(e)
        def execute():
            if upload_generation is None:return asyncio.run(self.server.app(scope,reader(),capture))
            with gate(self.services,sid):
                validate_generation(self.services,service,upload_generation)
                return asyncio.run(self.server.app(scope,reader(),capture))
        try:
            async with self.slots:await asyncio.to_thread(execute)
        except RecoveryError as exc:
            return await JSONResponse(dict(success=False,error='AZURE_ADMISSION_FAILED',detailCode=exc.code,retryable=False),409)(scope,receive,send)
        except Exception:
            if service is not None:service.bridge.error='QURAN_PROCESSING_FAILED'
            # Input admission and recognition success are different. Keep the
            # source ledger unchanged for an exact retry; never re-feed Azure.
            return await JSONResponse(dict(success=False,error='QURAN_PROCESSING_FAILED'),500)(scope,receive,send)
        code=next(e['status'] for e in captured if e['type']=='http.response.start')
        if upload_generation is not None and code==200:
            reply=json.loads(b''.join(e.get('body',b'') for e in captured))
            if reply.get('success'):
                service.fresh_quran=True;service.check_recovery()
            reply.update(transport_generation=service.generation,recovery_restored=service.restored)
            return await JSONResponse(reply,code)(scope,receive,send)
        if path=='/prayer-state-capabilities' and code==200:
            reply=json.loads(b''.join(e.get('body',b'') for e in captured))
            reply.update(backendRevision=backend_revision(), integrationRevision='azure-release1-readiness-20261030-07',
                repositoryBaseline='3aa55f14c04283ebc35fec1f9266b93f91d9e26e',
                realAzureEnabled=os.environ.get('LAHDAT_ENABLE_REAL_AZURE')=='1',
                azureConfigurationPresent={name:bool(os.environ.get(name,'').strip())
                    for name in ('AZURE_SPEECH_KEY','AZURE_SPEECH_REGION')},
                movementPolicy='AZURE_FINAL_STANDALONE_SOURCE_CONFIRMED',
                fastConformerMovementEvidenceEnabled=False,utteranceRetryPolicy=None,
                movementProvider='AZURE_SPEECH',prayerAudioTransport='PCM16_MONO_16000_WEBSOCKET',
                requiresClientPcmStream=True,eofFinalization=True,automaticRecoveryVersion=1,recoveryEndpoint='/recover-prayer-audio',maxTransportGenerations=8)
            return await JSONResponse(reply)(scope,receive,send)
        if path=='/initialize-prayer-context' and code==200:
            cancelled=Event()
            try:
                async def disconnected():
                    while True:
                        event=await receive()
                        if event['type']=='http.disconnect':cancelled.set();return
                watcher=asyncio.create_task(disconnected())
                try:service=await asyncio.to_thread(self.services.prepare,sid,auth,cap,cancelled)
                except asyncio.CancelledError:
                    cancelled.set();raise
                finally:watcher.cancel()
                if cancelled.is_set():return
                reply=json.loads(b''.join(e.get('body',b'') for e in captured))
                reply.update(azure_recognizer_started=True,azure_authentication_verified=False,
                    prayer_pcm_transport='WEBSOCKET_PCM16_16000_100MS')
                return await JSONResponse(reply)(scope,receive,send)
            except Exception:
                log_context('[PrayerContextRejected]', dict(context_receipt(form.get('context_json')),
                    reason='AZURE_START_FAILED_RESET_REQUIRED',status=503,stage='AZURE_PREPARATION'))
                return await JSONResponse(dict(success=False,error='AZURE_START_FAILED_RESET_REQUIRED',
                    **context_receipt(form.get('context_json'))),503)(scope,receive,send)
        if path=='/stop-broadcast-publication' and code==200:
            await asyncio.to_thread(self.services.close,sid)
            if stop_finalization is not None:
                reply=json.loads(b''.join(e.get('body',b'') for e in captured))
                reply['azure_finalization']=stop_finalization
                return await JSONResponse(reply)(scope,receive,send)
        for e in captured:await send(e)
    async def socket(self,scope,receive,send):
        ws=WebSocket(scope,receive,send)
        if scope['path']=='/runtime-transport-probe':
            # No audio, authentication, session, SDK, or publication operation.
            await ws.accept()
            await ws.send_json(dict(probeVersion=1,transport='WEBSOCKET',recognitionStarted=False))
            return await ws.close(code=1000)
        if scope['path']!='/prayer-pcm':return await ws.close(code=1008)
        try:
            service=await asyncio.to_thread(self.services.get,ws.query_params['session_id'],ws.headers.get('authorization'),ws.headers.get('x-quran-session'))
            if service.owner.broadcast_id!=ws.query_params['broadcast_id'] or service.state!='READY':raise ValueError('BROADCAST_MISMATCH')
            validate_generation(self.services,service,int(ws.query_params.get('transport_generation','0')))
            with service.lock:
                if service.socket_claimed:raise ValueError('PCM_SOCKET_ALREADY_CLAIMED')
                service.socket_claimed=True
        except Exception:return await ws.close(code=1008)
        await ws.accept()
        service.join_pcm_connected=True
        trace=dict(sessionId=service.session.session_id,broadcastSessionId=service.owner.broadcast_id,
            transportGeneration=service.generation,origin_ns=time.perf_counter_ns(),
            rows=deque(maxlen=64),total=0,failure=None,emitted=False)
        service.pcm_ack_trace=trace
        try:
            while True:
                e=await ws.receive()
                received_ns=time.perf_counter_ns()
                if e['type']=='websocket.disconnect':
                    logging.getLogger('uvicorn.error').warning('[PCMStream] disconnect session=%s generation=%s code=%s pcm_end=%s quran_end=%s',
                        service.session.session_id,service.generation,e.get('code'),service.ledger.origin+len(service.ledger.pcm)//2,service.ledger.quran_end)
                    service.bridge.error='PCM_SOCKET_DISCONNECTED';break
                if e.get('text','').startswith('START:'):
                    ack=await asyncio.to_thread(service.bind_source,int(e['text'][6:]))
                    await ws.send_json(ack);continue
                if e.get('bytes') is not None:
                    data=e['bytes']
                    if len(data)<18:raise ValueError('SHORT_FRAME')
                    seq,start,count=struct.unpack('<IQI',data[:16])
                    if count*2!=len(data)-16 or count>1600:raise ValueError('FRAME_LENGTH')
                    row=dict(sequence=seq,startSample=start,samples=count,receive_ns=received_ns,
                        dispatch_ns=time.perf_counter_ns())
                    trace['rows'].append(row);trace['total']+=1
                    ack=await asyncio.to_thread(self._admit_pcm_with_trace,service,seq,start,data[16:],row)
                    row.update(ackSequence=ack.get('sequence'),admittedSamples=ack.get('admitted_samples'),
                        ack_send_start_ns=time.perf_counter_ns())
                    await ws.send_json(ack)
                    row['ack_send_end_ns']=time.perf_counter_ns()
                elif e.get('text')=='EOF' or e.get('text','').startswith('EOF:'):
                    expected=int(e['text'][4:]) if e['text'].startswith('EOF:') else None
                    logging.getLogger('uvicorn.error').info('[PCMStream] eof_received session=%s generation=%s expected_quran_end=%s pcm_end=%s written=%s',service.session.session_id,service.generation,expected,service.ledger.origin+len(service.ledger.pcm)//2,service.feeder.written)
                    reply=await asyncio.to_thread(service.finalize,expected_quran_end=expected)
                    if not reply.get('success'):trace['failure']='FINALIZATION_FAILED'
                    await ws.send_json(reply);await ws.close();return
                else:raise ValueError('PCM_PROTOCOL')
        except Exception as exc:
            logging.getLogger('uvicorn.error').warning('[PCMStream] failed session=%s generation=%s errorType=%s pcm_end=%s quran_end=%s',
                service.session.session_id,service.generation,type(exc).__name__,service.ledger.origin+len(service.ledger.pcm)//2,service.ledger.quran_end)
            service.bridge.error='PCM_STREAM_FAILED'
            try:await ws.close(code=1011)
            except (WebSocketDisconnect,RuntimeError):pass
        finally:
            service.join_pcm_connected=False
            try:
                if service.bridge.error:
                    await asyncio.to_thread(self.services.close,service.session.session_id,expected_service=service)
            finally:
                if service.bridge.error or trace['failure']:
                    trace['failure']=trace['failure'] or service.bridge.error
                    self._emit_pcm_ack_failure(trace)
    def close(self):self.services.close()
