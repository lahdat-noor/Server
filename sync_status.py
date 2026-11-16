"""Internal evidence status only: no publisher, cursor, timers or transport API."""
import logging
from threading import RLock


class SyncStatus:
    """Store independent Quran, prayer and pipeline evidence dimensions.
    
        Aggregate status summarizes uncertainty but is not a movement or network
        detector. The service decides which explicit dimensions to publish. The
        callback wakes that publisher; it does not prove downstream delivery."""
    def __init__(self, on_sync_status_changed=None):
        self.lock = RLock()
        self.values = dict(quran='UNKNOWN', prayer='UNKNOWN', pipeline='SUPPORTED')
        self.reason = 'INITIALIZED'
        self.status = 'UNCERTAIN'
        self.on_sync_status_changed = on_sync_status_changed

    def set_sync_status(self, dimension, value, reason, source):
        """Set one validated dimension and notify only on an actual value change.
        
                reason/source explain evidence provenance; they do not authorize a
                transition. Return False for an unchanged value. Pipeline unavailability
                dominates the aggregate, while UNKNOWN remains conservatively uncertain.
                The reentrant lock permits a callback to inspect a consistent snapshot."""
        if dimension not in self.values or value not in ('UNKNOWN', 'SUPPORTED', 'UNCERTAIN', 'UNAVAILABLE', 'NOT_APPLICABLE'):
            raise ValueError('INVALID_SYNC_STATUS')
        with self.lock:
            if self.values[dimension] == value:
                return False
            previous = self.snapshot()
            self.values[dimension] = value
            self.reason = reason
            self.status = ('AUDIO_UNAVAILABLE' if self.values['pipeline'] == 'UNAVAILABLE' else
                           'UNCERTAIN' if any(v in ('UNKNOWN', 'UNCERTAIN', 'UNAVAILABLE') for v in self.values.values()) else 'SYNCED')
            current = self.snapshot()
            logging.getLogger('uvicorn.error').info('[SyncStatus] %s -> %s dimension=%s reason=%s source=%s',
                previous['status'], self.status, dimension, reason, source)
            if self.on_sync_status_changed:
                self.on_sync_status_changed(previous, current, reason)
            return True

    def snapshot(self):
        with self.lock:
            return dict(status=self.status, dimensions=dict(self.values), reason=self.reason)
