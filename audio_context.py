"""Unchanged append-only session audio state, rolling view policy and speech ROI."""
import uuid
import numpy as np
from quran_text import normalize_arabic, contains_basmala

AUDIO_CONTEXT_SAMPLE_RATE = 16000
# Experiment switches. Only the acoustic *inference view* changes;
# the QuranWordProgress tracker, model weights and zero-overlap transport
# stay identical to the baseline for an interpretable A/B test.
ENABLE_ADAPTIVE_ROLLING_CONTEXT = True
ASR_COMPUTE_MAX_SECONDS = 20.0  # Old baseline, kept for A/B rollback.
AUDIO_CONTEXT_WARN_SECONDS = 15.0
# Windows chosen for a controlled trial based on the successful 2.75/3.85s
# diagnostic clips. These are NOT calibrated confidence thresholds.
ROLLING_NORMAL_SECONDS = 2.75
ROLLING_RESCUE_1_SECONDS = 3.85
ROLLING_RESCUE_2_SECONDS = 6.05
ROLLING_RESCUE_3_SECONDS = 8.25
AYAH_BOUNDARY_SILENCE_SECONDS = 0.30
AYAH_BOUNDARY_SILENCE_RMS = 0.002

# Basmala-only diagnostic recovery. Leave Unity, model, Quran verse tracker,
# rolling window sizes and prayer/takbir detection UNCHANGED.
ENABLE_BASMALA_ACOUSTIC_RECOVERY = True
BASMALA_RECOVERY_MIN_NEW_AUDIO_SECONDS = 0.9
BASMALA_RECOVERY_MAX_ATTEMPTS_PER_EPOCH = 3
BASMALA_RECOVERY_MIN_SEGMENT_SECONDS = 1.0
BASMALA_RECOVERY_MAX_SEGMENT_SECONDS = 4.5
# EMPTY-only fallback requires a substantial isolated phrase, not arbitrary noise.
BASMALA_EMPTY_MIN_ISLAND_SECONDS = 1.60
BASMALA_EMPTY_MIN_SOURCE_SECONDS = 2.75
BASMALA_EMPTY_MIN_FRESH_ISLAND_SECONDS = 0.35


def has_partial_basmala_cue(transcription):
    """Trigger only on strong partial TEXT evidence, not arbitrary audio/EMPTY.

    The final display decision still requires a FULL basmala from the second
    acoustic decoding pass; this cue never fills in missing words itself.
    """
    words = normalize_arabic(transcription).split()
    if not words or len(words) > 5 or contains_basmala(transcription):
        return False
    if "بسم" in words and ("الله" in words or "الرحمن" in words):
        return True
    return {"الله", "الرحمن", "الرحيم"}.issubset(set(words))


def select_recent_speech_island(source, sample_rate=AUDIO_CONTEXT_SAMPLE_RATE):
    """Extract last acoustic phrase after a real pause, never alter source.

    Simple energy segmentation, NOT word alignment and NOT a trained VAD.
    Return (segment, start_sample, end_sample) or None if ambiguous.
    Tested against the Oct-11 failed basmala recording (takbir + pause +
    basmala). A valid ROI must be substantially shorter than the source.
    """
    x = np.asarray(source, dtype=np.float32)
    frame_size = max(1, int(round(sample_rate * 0.02)))
    if x.size < int(BASMALA_RECOVERY_MIN_SEGMENT_SECONDS * sample_rate):
        return None
    rms = np.array([
        float(np.sqrt(np.mean(x[i:i + frame_size] ** 2)))
        for i in range(0, x.size, frame_size)
    ])
    # Dynamic but bounded threshold: reject room noise, preserve softer words.
    threshold = max(0.007, min(0.015, float(np.percentile(rms, 95)) * 0.13))
    voiced = np.flatnonzero(rms >= threshold)
    if voiced.size == 0:
        return None
    # Merge speech frames separated by <=200 ms to tolerate intra-word gaps.
    join_gap_frames = max(1, int(round(0.20 * sample_rate / frame_size)))
    runs = []
    run_start = previous = int(voiced[0])
    for index in voiced[1:]:
        index = int(index)
        if index - previous > join_gap_frames:
            runs.append((run_start, previous + 1))
            run_start = index
        previous = index
    runs.append((run_start, previous + 1))
    runs = [pair for pair in runs
            if (pair[1] - pair[0]) * frame_size >= 0.18 * sample_rate]
    if not runs:
        return None
    first_frame, last_frame = runs[-1]
    # Avoid repeatedly analyzing OLD speech after a long trailing silence.
    if x.size - min(x.size, last_frame * frame_size) > 1.0 * sample_rate:
        return None
    # A phrase must follow a measurable pause or begin near buffer start.
    if len(runs) > 1:
        prior_end = runs[-2][1]
        if (first_frame - prior_end) * frame_size < 0.25 * sample_rate:
            return None
    start = max(0, first_frame * frame_size - int(0.42 * sample_rate))
    end = min(x.size, last_frame * frame_size + int(0.08 * sample_rate))
    duration = (end - start) / sample_rate
    if not (BASMALA_RECOVERY_MIN_SEGMENT_SECONDS <= duration <=
            BASMALA_RECOVERY_MAX_SEGMENT_SECONDS):
        return None
    if x.size - (end - start) < int(0.45 * sample_rate):
        # Not meaningfully different from the primary ASR input.
        return None
    return x[start:end], start, end


class ContinuousAudioContext:
    """Own append-only PCM and inference-window bookkeeping for one audio session.
    
    The rolling model view may overlap; admitted transport samples must not.
    Window expansion records failed recognition progress, not elapsed silence or
    prayer posture. The route supplies whether inference was actually attempted."""
    def __init__(self):
        self.reset()

    def reset(self):
        """Create a new audio identity and discard all prior inference bookkeeping.
        
        This resets audio state, not an authenticated prayer lifecycle; transport
        recovery preserves prayer state through its separate existing owner."""
        self.session_id = uuid.uuid4().hex
        self.next_sequence = 1
        self.samples = np.empty(0, dtype=np.float32)
        self.last_normalized_hypothesis = ""
        self.last_transcription = ""
        self.identical_hypothesis_count = 0
        self.last_sequence_response = None
        self.context_epoch = 0
        # Only verified buffer releases may bridge local sample coordinates.
        # Transport recovery increments the epoch without adding such an edge.
        self.verified_pause_boundaries = []
        self.truncated_inference = False
        self.no_new_word_updates = 0
        self.inference_window_start_sample = 0
        self.inference_window_length_samples = 0
        self.inference_window_mode = "NONE"
        self.last_basmala_recovery_at_sample = -1
        self.basmala_recovery_attempts = 0
        self.last_basmala_recovery_island_end_sample = -1

    def append(self, samples):
        # The transport is zero-overlap and idempotency is enforced by the route.
        self.samples = np.concatenate((self.samples, samples))
        return self.samples

    def inference_audio(self):
        """Select a fresh ASR view; NEVER truncate the source recording.

        Transport packets are appended only once. The model gets a *view* of
        the end of the source recording with overlapping acoustic context.
        The next window automatically becomes longer after ASR EMPTY or when
        the tracker cannot confirm new Quran words. This intentionally does
        not equate a text match to an acoustic word boundary.
        """
        if ENABLE_ADAPTIVE_ROLLING_CONTEXT:
            if self.no_new_word_updates >= 4:
                window_seconds = ROLLING_RESCUE_3_SECONDS
                mode = "RESCUE_3"
            elif self.no_new_word_updates >= 2:
                window_seconds = ROLLING_RESCUE_2_SECONDS
                mode = "RESCUE_2"
            elif self.no_new_word_updates >= 1:
                window_seconds = ROLLING_RESCUE_1_SECONDS
                mode = "RESCUE_1"
            else:
                window_seconds = ROLLING_NORMAL_SECONDS
                mode = "NORMAL"
        else:
            window_seconds = ASR_COMPUTE_MAX_SECONDS
            mode = "BASELINE_20S"

        max_samples = int(round(window_seconds * AUDIO_CONTEXT_SAMPLE_RATE))
        self.inference_window_start_sample = max(0, len(self.samples) - max_samples)
        self.inference_window_length_samples = (len(self.samples) -
                                                self.inference_window_start_sample)
        self.truncated_inference = self.inference_window_start_sample > 0
        self.inference_window_mode = mode
        return self.samples[self.inference_window_start_sample:]

    def record_recognition_outcome(self, confirmed_new_words, attempted=True):
        """Update only *after* this packet's ASR/tracker result is known.

        A silent packet does not count as a recognition failure. Failed or
        empty recognition does not erase any previous audio. We never treat
        the number of confirmed words as a model confidence probability.
        """
        if not attempted:
            return
        if confirmed_new_words > 0:
            self.no_new_word_updates = 0
        else:
            self.no_new_word_updates = min(100, self.no_new_word_updates + 1)

    def commit_after_verified_pause(self):
        # A textual 100% similarity score does not tell us where the sound ends.
        # Only a VERIFIED completed ayah followed by actual trailing silence
        # authorizes a reset; never cut a word at an assumed timestamp.
        """Release completed-ayah audio only when the trailing PCM verifies a pause.
        
        The caller must already have confirmed ayah completion. Return False without
        mutation when silence is insufficient; textual similarity is not alignment.
        Record the discarded buffer length before resetting local coordinates.
        Trackers may compose these verified edges to retain canonical context
        across epochs; an unrecorded/transport reset cannot use that authority.
        This releases buffered audio, not prayer history or the Quran cursor."""
        n = int(AYAH_BOUNDARY_SILENCE_SECONDS * AUDIO_CONTEXT_SAMPLE_RATE)
        if len(self.samples) < n:
            return False
        end = self.samples[-n:]
        rms = float(np.sqrt(np.mean(end * end)))
        if rms >= AYAH_BOUNDARY_SILENCE_RMS:
            return False
        self.verified_pause_boundaries.append(dict(
            from_epoch=self.context_epoch, to_epoch=self.context_epoch+1,
            discarded_samples=len(self.samples)))
        self.verified_pause_boundaries = self.verified_pause_boundaries[-64:]
        self.samples = np.empty(0, dtype=np.float32)
        self.last_normalized_hypothesis = ""
        self.last_transcription = ""
        self.context_epoch += 1
        self.no_new_word_updates = 0
        self.inference_window_start_sample = 0
        self.inference_window_length_samples = 0
        self.inference_window_mode = "NONE"
        self.truncated_inference = False
        self.last_basmala_recovery_at_sample = -1
        self.basmala_recovery_attempts = 0
        self.last_basmala_recovery_island_end_sample = -1
        return True
