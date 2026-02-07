import io
import os
import queue
import time
import wave
from collections import deque

import numpy as np
import sounddevice as sd
from groq import Groq


class Microphone:
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self._stream = None
        self._audio_queue = queue.Queue(maxsize=64)
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()
    
    def start(self):
        if self._stream:
            return
            
        self._stream = sd.InputStream(
            channels=1,
            samplerate=self.sample_rate,
            dtype="float32",
            blocksize=1024,
            callback=self._on_audio,
        )
        self._stream.start()
    
    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        
        with self._audio_queue.mutex:
            self._audio_queue.queue.clear()
    
    def _on_audio(self, audio_data, frames, time_info, status):
        if status:
            print(f"[Audio] {status}")
        
        try:
            self._audio_queue.put_nowait(audio_data.copy())
        except queue.Full:
            pass
    
    def listen_for_speech(self, 
                         volume_threshold=0.01,
                         silence_seconds=0.7,
                         max_seconds=8.0):
        if not self._stream:
            raise RuntimeError("Microphone not started")
        
        phrase = []
        pre_buffer = deque(maxlen=int(0.3 * self.sample_rate / 1024))
        is_speaking = False
        silence_start = None
        start_time = time.monotonic()
        
        while time.monotonic() - start_time < max_seconds:
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            volume = float(np.sqrt(np.mean(chunk ** 2)))
            
            if not is_speaking:
                pre_buffer.append(chunk)
                if volume >= volume_threshold:
                    is_speaking = True
                    phrase.extend(list(pre_buffer))
                    pre_buffer.clear()
                continue
            
            phrase.append(chunk)
            
            if volume < volume_threshold / 2:
                if silence_start is None:
                    silence_start = time.monotonic()
                elif time.monotonic() - silence_start >= silence_seconds:
                    break
            else:
                silence_start = None
        
        if not phrase:
            return None
        
        return np.concatenate(phrase, axis=0).flatten().astype("float32")


class SpeechToText:
    
    def __init__(self, api_key=None, model="whisper-large-v3-turbo"):
        self.groq = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        self.model = model
    
    def transcribe(self, audio, sample_rate):
        if audio is None or len(audio) == 0:
            return ""
        
        wav_bytes = self._to_wav(audio, sample_rate)
        
        try:
            result = self.groq.audio.transcriptions.create(
                file=("audio.wav", wav_bytes),
                model=self.model,
                language="en",
                temperature=0.0,
                response_format="text",
            )
            return result.strip()
        except Exception as e:
            print(f"[STT Error] {e}")
            return ""
    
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
