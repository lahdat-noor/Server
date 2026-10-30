from dataclasses import dataclass
RATE=16000
@dataclass(frozen=True)
class Key:
    audio_id: str
    broadcast_id: str
    epoch: int
@dataclass(frozen=True)
class Result:
    key: Key
    result_id: str
    text: str
    final: bool
    offset_ticks: int
    duration_ticks: int
