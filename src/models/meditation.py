from __future__ import annotations

from pydantic import BaseModel, field_validator

# Emotion vector dimension labels
EMOTION_LABELS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]

# Brainwave band classification by target frequency (Hz)
def classify_brainwave(freq: float) -> str:
    if freq < 4:
        return "delta"   # deep sleep
    elif freq < 8:
        return "theta"   # meditation, creativity
    elif freq < 13:
        return "alpha"   # relaxed focus
    else:
        return "beta"    # active thinking


class MeditationSentence(BaseModel):
    text: str
    start_time: float
    end_time: float
    pause_after: float
    emo_vector: list[float] | None = None  # 8-dim: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def dominant_emotion(self) -> str:
        if not self.emo_vector:
            return "calm"
        max_idx = self.emo_vector.index(max(self.emo_vector))
        return EMOTION_LABELS[max_idx]

    @property
    def emotion_intensity(self) -> float:
        if not self.emo_vector:
            return 0.0
        return sum(self.emo_vector)


class BinauralBeats(BaseModel):
    target_freq: float    # Hz (2=delta, 6=theta, 10=alpha)
    carrier_freq: float   # Hz (400 standard)
    amplitude: float      # relative to speech RMS

    @property
    def brainwave_band(self) -> str:
        return classify_brainwave(self.target_freq)


class MeditationProduct(BaseModel):
    product_id: str                    # "01", "17", "kaiqi_demo"
    method_name: str                   # inferred or from meta.json
    youtube_title: str | None = None
    youtube_description: str | None = None
    total_duration: float
    binaural_beats: BinauralBeats | None = None
    sentences: list[MeditationSentence]


class MeditationSegment(BaseModel):
    """A semantically coherent group of sentences stored as one vector DB document."""
    segment_id: str                    # "{product_id}_{phase}_{idx}"
    product_id: str
    method_name: str
    youtube_title: str | None = None

    phase: str                         # intro/setup/breathing/induction/visualization/affirmation/interactive/closing/unknown
    text: str                          # concatenated sentence texts

    start_time: float
    end_time: float
    duration: float
    avg_pause: float
    max_pause: float
    sentence_count: int

    # Flattened emotion fields (Chroma requires scalar metadata)
    emo_happy: float = 0.0
    emo_angry: float = 0.0
    emo_sad: float = 0.0
    emo_afraid: float = 0.0
    emo_disgusted: float = 0.0
    emo_melancholic: float = 0.0
    emo_surprised: float = 0.0
    emo_calm: float = 0.0
    dominant_emotion: str = "calm"
    emotion_intensity: float = 0.0

    brainwave_band: str | None = None
    binaural_target_freq: float | None = None
    total_product_duration: float = 0.0

    def to_chroma_metadata(self) -> dict:
        """Convert to Chroma-compatible metadata dict (scalars only)."""
        return {
            "segment_id": self.segment_id,
            "product_id": self.product_id,
            "method_name": self.method_name,
            "youtube_title": self.youtube_title or "",
            "phase": self.phase,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "avg_pause": self.avg_pause,
            "max_pause": self.max_pause,
            "sentence_count": self.sentence_count,
            "emo_happy": self.emo_happy,
            "emo_angry": self.emo_angry,
            "emo_sad": self.emo_sad,
            "emo_afraid": self.emo_afraid,
            "emo_disgusted": self.emo_disgusted,
            "emo_melancholic": self.emo_melancholic,
            "emo_surprised": self.emo_surprised,
            "emo_calm": self.emo_calm,
            "dominant_emotion": self.dominant_emotion,
            "emotion_intensity": self.emotion_intensity,
            "brainwave_band": self.brainwave_band or "none",
            "binaural_target_freq": self.binaural_target_freq or 0.0,
            "total_product_duration": self.total_product_duration,
        }
