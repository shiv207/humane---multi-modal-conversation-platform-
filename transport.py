"""Audio transport abstractions (microphone now, LiveKit later)."""
from __future__ import annotations

import queue
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import sounddevice as sd


class AudioSource(Protocol):
    """Minimal interface for duplex-ready audio sources."""

    sample_rate: int

    def __enter__(self) -> "AudioSource":
        ...

    def __exit__(self, exc_type, exc, tb) -> None:
        ...

    def listen(self) -> Optional[np.ndarray]:
        """Return the next utterance buffer or None if no speech detected."""

    def stop(self) -> None:
        ...


@dataclass
class MicrophoneSource(AudioSource):
    """Energy-gated microphone capture suitable for low-latency prototyping."""

    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "float32"
    chunk_size: int = 1024
    volume_threshold: float = 0.01
    silence_seconds: float = 0.7
    max_seconds: float = 8.0
    pre_buffer_seconds: float = 0.3

    def __post_init__(self) -> None:
        self._stream: Optional[sd.InputStream] = None
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)

    def __enter__(self) -> "MicrophoneSource":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if self._stream:
            return
        self._stream = sd.InputStream(
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype=self.dtype,
            blocksize=self.chunk_size,
            callback=self._on_audio,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._queue.mutex:  # type: ignore[attr-defined]
            self._queue.queue.clear()

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[Audio] {status}")
        try:
            self._queue.put_nowait(indata.copy())
        except queue.Full:
            pass

    def listen(self) -> Optional[np.ndarray]:
        """Return a speech phrase detected via naive RMS gate."""

        if not self._stream:
            raise RuntimeError("Microphone not started")

        phrase = []
        pre_buffer = deque(
            maxlen=int(self.pre_buffer_seconds * self.sample_rate / self.chunk_size)
        )
        is_speaking = False
        silence_start = None
        start_time = time.monotonic()

        while time.monotonic() - start_time < self.max_seconds:
            try:
                chunk = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            volume = float(np.sqrt(np.mean(chunk ** 2)))
            if not is_speaking:
                pre_buffer.append(chunk)
                if volume >= self.volume_threshold:
                    is_speaking = True
                    phrase.extend(list(pre_buffer))
                    pre_buffer.clear()
                continue

            phrase.append(chunk)
            if volume < self.volume_threshold / 2:
                if silence_start is None:
                    silence_start = time.monotonic()
                elif time.monotonic() - silence_start >= self.silence_seconds:
                    break
            else:
                silence_start = None

        if not phrase:
            return None

        return np.concatenate(phrase, axis=0).flatten().astype("float32")


@dataclass
class LiveKitAudioSource(AudioSource):
    """Placeholder for LiveKit/WebRTC ingress (Phase 2)."""

    sample_rate: int = 48000
    room_name: Optional[str] = None

    def __enter__(self) -> "LiveKitAudioSource":
        raise NotImplementedError(
            "LiveKit transport not implemented yet. Integrate LiveKit SDK here."
        )

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def listen(self) -> Optional[np.ndarray]:
        raise NotImplementedError("LiveKit transport pending implementation.")

    def stop(self) -> None:
        pass


def create_audio_source(kind: str = "microphone", **kwargs) -> AudioSource:
    """Factory that returns the requested audio source."""

    if kind == "microphone":
        return MicrophoneSource(**kwargs)
    if kind == "livekit":
        return LiveKitAudioSource(**kwargs)
    raise ValueError(f"Unsupported audio source '{kind}'")
