from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from conditioning import SystemConditioning
from llm import ChatBot, Conversation, DEFAULT_MODEL, MODELS
from session import SpeechState
from stt import SpeechSegment, SpeechToText
from transport import AudioSource, create_audio_source
from tts import SimpleTTS, SpeechDecoder, TextToSpeech

load_dotenv()


class VoiceAssistant:
    # Coordinates microphone input, Groq STT/LLM, and Groq/Stub TTS.

    def __init__(
        self,
        *,
        conditioning: SystemConditioning,
        stt: SpeechToText,
        llm: ChatBot,
        tts: SpeechDecoder,
        audio_source: AudioSource,
        max_history: int = 10,
    ) -> None:
        self.conditioning = conditioning
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.audio_source = audio_source

        self.conversation = Conversation(
            max_history=max_history, conditioning=self.conditioning
        )
        self.speech_state: SpeechState = self.conversation.session.speech_state
        self._segments: "asyncio.Queue[SpeechSegment]" = asyncio.Queue()

        self._running = False

    async def run(self) -> None:
        # Start concurrent capture + dialog loops.

        self._running = True
        print("\n🎙️ PersonaPlex loop ready. Speak to start the session.")
        with self.audio_source:
            capture_task = asyncio.create_task(self._capture_loop(), name="capture")
            dialogue_task = asyncio.create_task(
                self._dialogue_loop(), name="dialogue"
            )
            try:
                await asyncio.gather(capture_task, dialogue_task)
            except asyncio.CancelledError:
                pass
            finally:
                capture_task.cancel()
                dialogue_task.cancel()
                await asyncio.gather(capture_task, dialogue_task, return_exceptions=True)

    async def _capture_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            audio = await loop.run_in_executor(None, self.audio_source.listen)
            if audio is None:
                continue

            if self.speech_state.assistant_speaking:
                self.speech_state.request_barge_in()
                print("\n⚡ Barge-in detected. Interrupting TTS.")
                self.tts.stop()

            segment = await loop.run_in_executor(
                None, self.stt.encode, audio, self.audio_source.sample_rate
            )
            if segment.text:
                await self._segments.put(segment)

    async def _dialogue_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            segment = await self._segments.get()
            print(f"\n👤 You: {segment.text}")
            self.conversation.add_user_message(segment.text)

            response = await loop.run_in_executor(
                None, self.llm.chat, self.conversation.get_messages()
            )
            self.conversation.add_assistant_message(response)

            self.speech_state.mark_speaking(True)
            await loop.run_in_executor(None, self.tts.speak, response)
            self.speech_state.mark_speaking(False)

    def stop(self) -> None:
        self._running = False
        self.tts.stop()
        self.audio_source.stop()


def build_tts(use_simple: bool, model: str, voice: str) -> SpeechDecoder:
    if use_simple:
        return SimpleTTS()
    return TextToSpeech(model=model, voice=voice)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PersonaPlex realtime loop")
    parser.add_argument(
        "--groq-model",
        choices=list(MODELS.keys()),
        default=DEFAULT_MODEL,
        help="Groq LLM model ID",
    )
    parser.add_argument(
        "--stt-model",
        default="whisper-large-v3-turbo",
        help="Groq STT model identifier",
    )
    parser.add_argument(
        "--tts-model",
        default="canopylabs/orpheus-v1-english",
        help="Groq TTS model identifier",
    )
    parser.add_argument(
        "--tts-voice",
        default="troy",
        help="Voice preset used by Groq TTS",
    )
    parser.add_argument(
        "--simple-tts",
        action="store_true",
        help="Use console-only TTS stub (no audio playback)",
    )
    parser.add_argument(
        "--conditioning-config",
        type=Path,
        help="Path to JSON config describing voice/text prompts",
    )
    parser.add_argument(
        "--max-history",
        type=int,
        default=10,
        help="Number of conversational turns to retain",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List Groq model descriptions and exit",
    )
    parser.add_argument(
        "--transport",
        choices=["microphone", "livekit"],
        default="microphone",
        help="Audio ingress transport to use",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Capture sample rate (microphone transport)",
    )
    parser.add_argument(
        "--livekit-room",
        default=None,
        help="LiveKit room name (transport=livekit)",
    )
    return parser.parse_args(argv)


def maybe_print_models() -> None:
    print("\nSupported Groq LLM models:\n")
    for model_id, description in MODELS.items():
        print(f" - {model_id:>28}: {description}")


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.list_models:
        maybe_print_models()
        return

    conditioning = (
        SystemConditioning.from_file(args.conditioning_config)
        if args.conditioning_config
        else SystemConditioning.default()
    )

    stt = SpeechToText(model=args.stt_model)
    llm = ChatBot(model=args.groq_model)
    tts = build_tts(args.simple_tts, args.tts_model, args.tts_voice)
    transport_kwargs = {}
    if args.transport == "microphone":
        transport_kwargs["sample_rate"] = args.sample_rate
    elif args.transport == "livekit":
        transport_kwargs["room_name"] = args.livekit_room
    audio_source = create_audio_source(args.transport, **transport_kwargs)

    assistant = VoiceAssistant(
        conditioning=conditioning,
        stt=stt,
        llm=llm,
        tts=tts,
        audio_source=audio_source,
        max_history=args.max_history,
    )

    def handle_interrupt(_sig, _frame):
        assistant.stop()

    signal.signal(signal.SIGINT, handle_interrupt)
    try:
        asyncio.run(assistant.run())
    finally:
        assistant.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
