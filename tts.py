import io
import os
import wave
from threading import Event, Lock
from typing import Protocol

import numpy as np
import sounddevice as sd
from groq import Groq


class SpeechDecoder(Protocol):
    """Contract for future Mimi/LiveKit-compatible speech decoders."""

    def speak(self, text: str) -> None:
        ...

    def stop(self) -> None:
        ...


class TextToSpeech(SpeechDecoder):
    
    def __init__(self, api_key=None, model="canopylabs/orpheus-v1-english", voice="troy"):
        self.groq = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        self.model = model
        self.voice = voice
        self._stop_flag = Event()
        self._lock = Lock()
    
    def speak(self, text):
        if not text:
            return
        
        with self._lock:
            self._stop_flag.clear()
            
            try:
                print(f"\n🤖 AI: {text}")
                audio_data = self.synthesize(text)
                
                if self._stop_flag.is_set():
                    return
                
                self._play_audio(audio_data)
                    
            except Exception as e:
                error_msg = str(e)
                if "model_terms_required" in error_msg:
                    print(f"\n⚠️  TTS Error: Model terms not accepted")
                    print(f"👉 Accept terms at: https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english")
                else:
                    print(f"[TTS Error] {e}")

    def synthesize(self, text: str) -> bytes:
        response = self.groq.audio.speech.create(
            model=self.model,
            voice=self.voice,
            input=text,
            response_format="wav"
        )
        return response.read()
    
    def _play_audio(self, audio_data):
        wav_file = io.BytesIO(audio_data)
        
        with wave.open(wav_file, 'rb') as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            
            audio_bytes = wf.readframes(wf.getnframes())
            
            if wf.getsampwidth() == 2:
                audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
            else:
                audio_array = np.frombuffer(audio_bytes, dtype=np.uint8)
            
            audio_float = audio_array.astype(np.float32) / 32768.0
            
            if channels == 2:
                audio_float = audio_float.reshape(-1, 2)
            
            if not self._stop_flag.is_set():
                sd.play(audio_float, sample_rate)
                sd.wait()
    
    def stop(self):
        self._stop_flag.set()
        sd.stop()


class SimpleTTS(SpeechDecoder):
    
    def __init__(self):
        self._stop_flag = Event()
    
    def speak(self, text):
        if not text:
            return
        
        self._stop_flag.clear()
        print(f"\n🤖 AI: {text}")
    
    def stop(self):
        self._stop_flag.set()
