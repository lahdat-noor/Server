"""Nonblocking admitted PCM -> 100ms SDK writes; injected adapter, no cloud calls here."""
from queue import Queue, Full
from threading import Thread, RLock
import time

def bounded_drain(queue,timeout=5):
    deadline=time.monotonic()+timeout
    with queue.all_tasks_done:
        while queue.unfinished_tasks:
            left=deadline-time.monotonic()
            if left<=0:raise RuntimeError('QUEUE_DRAIN_TIMEOUT')
            queue.all_tasks_done.wait(left)


class AzureSessionInput:
    """Decouple admitted PCM ingestion from potentially blocking SDK writes.
    
    The bounded queue belongs to one bridge. Overflow is a source failure, not
    permission to silently drop PCM and preserve a false continuous history."""
    def __init__(self, bridge, adapter, capacity=64):
        self.bridge=bridge
        self.adapter=adapter
        self.queue=Queue(capacity)
        self.error=None
        self.closed=False
        self.lock=RLock()
        self.written=0
        self.worker=Thread(target=self._run,daemon=True,name='azure-pcm-'+bridge.identity[0])
        # Adapter.start is the cloud boundary; caller must separately authorize
        # a real adapter. Tests inject an offline interface double only.
        self.adapter.start(self.bridge.on_azure_observation)
        self.worker.start()

    def submit(self, bridge, pcm):
        """Enqueue PCM only for the current running bridge; fail on overflow.
        
        No recognition is performed here. The caller retains responsibility for
        source order and authenticated admission before submitting bytes."""
        with self.lock:
            if bridge is not self.bridge or self.closed or self.error:
                raise RuntimeError('AZURE_PCM_SESSION_NOT_RUNNING')
            try:self.queue.put_nowait(pcm)
            except Full:
                self.error='AZURE_PCM_QUEUE_OVERFLOW'
                raise RuntimeError(self.error) from None

    def _run(self):
        pending=bytearray()
        while True:
            pcm=self.queue.get()
            try:
                if pcm is None:
                    if pending and not self.error:
                        self.written+=len(pending)//2
                        self.adapter.write(bytes(pending),self.written)
                    return
                if self.error:continue
                pending.extend(pcm)
                while len(pending)>=3200:
                    frame=bytes(pending[:3200]);del pending[:3200]
                    self.written+=1600
                    self.adapter.write(frame,self.written)
            except Exception:
                self.error='AZURE_PCM_FEED_FAILED'
                self.bridge.error=self.error
            finally:self.queue.task_done()

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True
        bounded_drain(self.queue);self.queue.put(None);self.worker.join(5)
        if self.worker.is_alive():raise RuntimeError('AZURE_PCM_SHUTDOWN_TIMEOUT')
        try:self.adapter.close()
        finally:self.bridge.drain()
        if self.error:raise RuntimeError(self.error)
