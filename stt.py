import io
import os
import time
import wave
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from groq import Groq


@dataclass
class SpeechSegment:
    """Represents the output of the speech encoder (tokens + text)."""

    text: str
    tokens: Optional[list[int]] = None
    latency_ms: Optional[float] = None


@runtime_checkable
class SpeechEncoder(Protocol):
    """Interface implemented by STT/encoder engines (e.g., Whisper, Mimi)."""

    def encode(self, audio: np.ndarray, sample_rate: int) -> SpeechSegment:
        """Convert PCM audio into semantic tokens."""


class SpeechToText(SpeechEncoder):
    
    def __init__(self, api_key=None, model="whisper-large-v3-turbo"):
        self.groq = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        self.model = model
    
    def encode(self, audio: np.ndarray, sample_rate: int) -> SpeechSegment:
        if audio is None or len(audio) == 0:
            return SpeechSegment(text="")
        
        wav_bytes = self._to_wav(audio, sample_rate)
        start = time.monotonic()
        
        try:
            result = self.groq.audio.transcriptions.create(
                file=("audio.wav", wav_bytes),
                model=self.model,
                language="en",
                temperature=0.0,
                response_format="text",
            )
            latency = (time.monotonic() - start) * 1000
            return SpeechSegment(text=result.strip(), latency_ms=latency)
        except Exception as e:
            print(f"[STT Error] {e}")
            return SpeechSegment(text="")

    def transcribe_bytes(self, audio_bytes: bytes, filename: str = "audio.webm") -> str:
        if not audio_bytes:
            return ""

        try:
            result = self.groq.audio.transcriptions.create(
                file=(filename, audio_bytes),
                model=self.model,
                language="en",
                temperature=0.0,
                response_format="text",
            )
            return result.strip()
        except Exception as e:
            print(f"[STT Bytes Error] {e}")
            return ""
    
    def transcribe(self, audio, sample_rate):
        """Compatibility shim for earlier code paths."""
        return self.encode(audio, sample_rate).text
    
    def _to_wav(self, audio, sample_rate):
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)
        
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(audio_int16.tobytes())
        
        buffer.seek(0)
        return buffer.read()
