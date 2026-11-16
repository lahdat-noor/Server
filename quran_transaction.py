"""Concurrency shell only. Does not change Quran recognition algorithms."""
from contextlib import contextmanager
from copy import deepcopy
import types

class QuranTransaction:
    """Snapshot mutable Quran decisions across concurrent prayer callbacks.
    
        session and runtime remain canonical owners. Cache snapshots preserve the
        shared adaptive-recovery instance captured by closures; replacing that
        instance would leave stale decision caches alive in bound methods."""
    def __init__(self,session,runtime):
        self.session=session;self.runtime=runtime;self.revision=runtime.revision
        self.objects=[session.tracker,session.word_progress,session.continuous_audio_context]
        memo={id(session.environment):session.environment}
        for value in session.environment.values():
            if isinstance(value,(dict,type,types.FunctionType)) and value not in self.objects:
                memo[id(value)]=value
        # Keep the session's canonical recovery instance: methods also capture it
        # in closures. Its large reference index is not transaction state; only
        # its mutable decision cache is separately snapshotted/restored below.
        self.caches=[];seen=set()
        adaptive=getattr(session.word_progress,'adaptive_recovery',None)
        if type(adaptive).__name__=='AdaptiveSingleWordRecovery':
            seen.add(id(adaptive));memo[id(adaptive)]=adaptive
            self.caches.append((adaptive,deepcopy(adaptive.cache)))
        for cls in type(session.word_progress).__mro__:
            for method in vars(cls).values():
                for cell in getattr(method,'__closure__',None) or ():
                    value=cell.cell_contents
                    if type(value).__name__=='AdaptiveSingleWordRecovery' and id(value) not in seen:
                        seen.add(id(value));memo[id(value)]=value
                        self.caches.append((value,deepcopy(value.cache)))
        self.saved=[deepcopy(obj.__dict__,memo) for obj in self.objects]
        self.valid=True

    @contextmanager
    def finish(self):
        # Linearization point: a publication already holding the owner lock
        # completes before a new cue commits. Callback ingress remains queued.
        """Yield validity at the publication linearization point under owner lock.
        
                If prayer revision or pipeline health changed during inference, restore
                Quran state and caches before yielding False. Late Quran work must not
                publish over a newer Tasleem or movement transition."""
        with self.runtime.bridge.owner.lock,self.runtime.state_lock:
            self.valid=(self.runtime.revision==self.revision and self.runtime.quran_healthy())
            if not self.valid:
                for obj,saved in zip(self.objects,self.saved):
                    obj.__dict__.clear();obj.__dict__.update(saved)
                for recovery,cache in self.caches:recovery.cache=cache
                if self.runtime.machine.state=='PRAYER_START':
                    self.runtime.next_occurrence_pending=True
            yield self.valid

class QuranRequestGuard(QuranTransaction):
    def __init__(self,session,runtime):
        super().__init__(session,runtime)
        self.evidence=deepcopy(runtime.evidence.__dict__)
        self.publication_started=False
    def rollback(self):
        """Restore pre-request decisions only while publication is still reversible.
        
                Once publication starts its outcome may be unknown, so fail closed
                instead of replaying potentially delivered events. Preserve later cue
                boundaries when restoring earlier acoustic evidence."""
        with self.runtime.state_lock:
            if self.publication_started:
                self.runtime.bridge.error='QURAN_OUTCOME_UNKNOWN_RESET_REQUIRED'
                return
            for obj,saved in zip(self.objects,self.saved):
                obj.__dict__.clear();obj.__dict__.update(saved)
            for recovery,cache in self.caches:recovery.cache=cache
            cue_end=self.runtime.evidence.last_cue_end;cue=self.runtime.evidence.last_cue
            self.runtime.evidence.__dict__.clear();self.runtime.evidence.__dict__.update(self.evidence)
            self.runtime.evidence.last_cue_end=cue_end;self.runtime.evidence.last_cue=cue
