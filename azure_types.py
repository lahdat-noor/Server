"""Small immutable identity/result records shared by Azure integration code.

These values carry evidence metadata; constructing one does not authenticate
a source or bypass bridge admission."""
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
