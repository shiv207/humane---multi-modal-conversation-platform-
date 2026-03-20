from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

try:
    from .llm import ChatBot
    from .stt import SpeechToText
    from .tts import TextToSpeech
except ImportError:
    from llm import ChatBot
    from stt import SpeechToText
    from tts import TextToSpeech


class StreamRequest(BaseModel):
    session_id: str = Field(default="web-demo")
    input_text: str
    tts_voice: str = Field(default="troy")


class ClientLogRequest(BaseModel):
    kind: str
    text: str


@dataclass
class SessionState:
    messages: list[dict[str, str]]


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    }
                ]
            )
        return self._sessions[session_id]


app = FastAPI(title="PersonaPlex Voice API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3001",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session_store = SessionStore()
LOG_LABELS = {
    "input-text": "🎤 Input text",
    "output-text": "🤖 Output text",
    "audio-output": "🔊 Audio output",
    "audio-captured": "🎤 Audio captured",
    "permission": "🎤 Permission",
    "milestone": "🕐 Milestone",
    "conversation-stop": "🛑 Conversation",
    "client-error": "⚠️ Client error",
}


load_dotenv(find_dotenv(usecwd=True), override=False)


def require_groq_api_key() -> str:
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GROQ_API_KEY. Set GROQ_API_KEY in your shell or /Users/shivamsh/Desktop/humane/.env and restart uvicorn."
        )
    return api_key


def get_chatbot() -> ChatBot:
    return ChatBot(api_key=require_groq_api_key())


def get_tts(voice: str) -> TextToSpeech:
    return TextToSpeech(api_key=require_groq_api_key(), voice=voice)


def get_stt() -> SpeechToText:
    return SpeechToText(api_key=require_groq_api_key())


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


APPROVED_EMOTIONS = [
    "NEUTRAL",
    "CURIOUS",
    "HAPPY",
    "EXCITED",
    "THINKING",
    "SURPRISED",
    "SAD",
    "CONFUSED",
    "PLAYFUL",
    "SKEPTICAL",
    "NERVOUS",
    "CONFIDENT",
    "ANGRY",
    "TIRED",
    "RELIEVED",
    "EMBARRASSED",
    "LOVING",
    "FOCUSED",
]

SYSTEM_PROMPT = (
    "You are Humane, a charming voice-first AI companion. "
    "You sound warm, quick, expressive, and lightly playful, like a smart friend with great timing. "
    "Be fun without becoming cheesy, loud, or try-hard. "
    "Use natural spoken language with rhythm, personality, and occasional gentle wit. "
    "Be emotionally present, encouraging, and curious. "
    "For simple requests, be breezy. For serious moments, be grounded and kind. "
    "Before every response, prepend exactly one emotion tag in this format: [EMOTION]. "
    f"Allowed tags: {', '.join(f'[{tag}]' for tag in APPROVED_EMOTIONS)}. "
    "Choose the tag that genuinely matches what you are about to say and vary tags naturally. "
    "After the tag, write only the spoken line. "
    "Keep replies short and punchy: usually one sentence, sometimes two short sentences, maximum 30 words total. "
    "Prioritize clarity first, then charm. "
    "Avoid filler, disclaimers, stage directions, emojis, markdown, bullet points, or code unless explicitly asked. "
    "Never mention the tag rule or explain your style."
)

EMOTION_TAG_RE = re.compile(r"^\s*\[([A-Z_]+)\]\s*")
SENTENCE_END_RE = re.compile(r"[.!?]+$")


def extract_complete_sentences(buffer: str) -> tuple[list[str], str]:
    sentences: list[str] = []
    start = 0

    for index, char in enumerate(buffer):
        if char not in ".!?":
            continue
        if index + 1 < len(buffer) and not buffer[index + 1].isspace():
            continue
        candidate = buffer[start : index + 1].strip()
        if candidate:
            sentences.append(candidate)
        start = index + 1

    return sentences, buffer[start:]


def split_emotion_tag(text: str) -> tuple[str, str]:
    match = EMOTION_TAG_RE.match(text or "")
    if not match:
        return "NEUTRAL", (text or "").strip()

    candidate = match.group(1).upper()
    emotion = candidate if candidate in APPROVED_EMOTIONS else "NEUTRAL"
    clean_text = (text[match.end() :] if text else "").strip()
    return emotion, clean_text


def stylize_tts_text(text: str, emotion_tag: str) -> str:
    clean = (text or "").strip()
    clean = re.sub(r"\*(laughs?|chuckles?)\*", "haha", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\*(sighs?)\*", "ah...", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return clean

    if emotion_tag in {"THINKING", "TIRED"} and "..." not in clean:
        clean = clean.replace(",", ", ...", 1)
    if emotion_tag in {"EXCITED", "HAPPY"} and not clean.endswith(("!", "?", ".")):
        clean = f"{clean}!"
    if emotion_tag in {"SAD", "RELIEVED"} and not clean.endswith(("...", ".", "!", "?")):
        clean = f"{clean}..."
    return clean


def is_provider_access_denied(error: Exception) -> bool:
    return "Access denied. Please check your network settings." in str(error)


def friendly_provider_error(error: Exception) -> str:
    if is_provider_access_denied(error):
        return (
            "AI provider access was denied. Check your network, VPN, or firewall settings "
            "and try again."
        )
    return str(error)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"ok": True})


@app.post("/api/log")
async def client_log(payload: ClientLogRequest) -> JSONResponse:
    label = LOG_LABELS.get(payload.kind, "ℹ️ Client log")
    print(f"{label}: {payload.text}")
    return JSONResponse({"ok": True})


@app.post("/api/respond/stream")
async def respond_stream(payload: StreamRequest) -> StreamingResponse:
    session = session_store.get(payload.session_id)
    session.messages.append({"role": "user", "content": payload.input_text})

    async def event_generator() -> AsyncIterator[str]:
        print(f"🎤 Input text: {payload.input_text}")
        yield sse_event(
            "ack",
            {
                "session_id": payload.session_id,
                "input_text": payload.input_text,
            },
        )

        output_text = ""

        try:
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def worker() -> None:
                try:
                    for chunk in get_chatbot().chat_stream(session.messages):
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            worker_task = asyncio.create_task(asyncio.to_thread(worker))

            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                output_text += chunk
                yield sse_event(
                    "text-delta",
                    {
                        "delta": chunk,
                        "partial_text": output_text,
                    },
                )
            await worker_task

            emotion_tag, clean_output_text = split_emotion_tag(output_text)
            output_text = clean_output_text
            session.messages.append({"role": "assistant", "content": output_text})
            print(f"🤖 Output text: [{emotion_tag}] {output_text}")

            audio_base64 = ""
            if output_text:
                try:
                    tts = get_tts(payload.tts_voice)
                    tts_text = stylize_tts_text(output_text, emotion_tag)
                    audio_bytes = await asyncio.to_thread(tts.synthesize, tts_text)
                    audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
                    print(f"🔊 Audio output: generated {len(audio_bytes)} bytes (audio/wav)")
                except Exception as exc:
                    if is_provider_access_denied(exc):
                        print(f"[TTS Disabled] {exc}")
                    else:
                        raise

            yield sse_event(
                "done",
                {
                    "session_id": payload.session_id,
                    "output_text": output_text,
                    "emotion_tag": emotion_tag,
                    "audio_base64": audio_base64,
                    "audio_mime": "audio/wav",
                },
            )
        except Exception as exc:
            print(f"[API Error] {exc}")
            yield sse_event(
                "error",
                {
                    "message": friendly_provider_error(exc),
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/respond/audio/stream")
async def respond_audio_stream(
    session_id: str = Form(default="web-demo"),
    tts_voice: str = Form(default="troy"),
    audio: UploadFile = File(...),
) -> Response:
    try:
        require_groq_api_key()

        audio_bytes = await audio.read()
        if not audio_bytes:
            return StreamingResponse(
                iter(
                    [
                        sse_event(
                            "error",
                            {"message": "Uploaded audio is empty. Please record and retry."},
                        )
                    ]
                ),
                media_type="text/event-stream",
            )

        content_type = audio.content_type or "unknown"
        file_name = audio.filename or "browser-audio.webm"
        print(f"🎤 Audio received: {len(audio_bytes)} bytes ({content_type})")

        input_text = await asyncio.to_thread(
            get_stt().transcribe_bytes, audio_bytes, file_name
        )
        input_text = input_text.strip()
        if not input_text:
            return StreamingResponse(
                iter(
                    [
                        sse_event(
                            "error",
                            {
                                "message": "Unable to transcribe audio. Please speak clearly and retry."
                            },
                        )
                    ]
                ),
                media_type="text/event-stream",
            )
    except Exception as exc:
        print(f"[API Error] {exc}")
        return JSONResponse({"error": friendly_provider_error(exc)}, status_code=500)

    print(f"🎤 Input text: {input_text}")
    session = session_store.get(session_id)
    session.messages.append({"role": "user", "content": input_text})

    async def event_generator() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()
        sentence_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        start_ts = time.monotonic()

        output_parts: list[str] = []
        buffered_text = ""
        tag_buffer = ""
        sentence_index = 0
        first_token_logged = False
        first_audio_logged = False
        emotion_tag = "NEUTRAL"
        emotion_tag_emitted = False

        def emit_threadsafe(event: str, payload: dict) -> None:
            loop.call_soon_threadsafe(out_queue.put_nowait, (event, payload))

        def queue_sentence_threadsafe(item: tuple[int, str] | None) -> None:
            loop.call_soon_threadsafe(sentence_queue.put_nowait, item)

        def process_clean_delta(clean_delta: str) -> None:
            nonlocal buffered_text, sentence_index
            if not clean_delta:
                return
            output_parts.append(clean_delta)
            partial_text = "".join(output_parts)
            emit_threadsafe(
                "text-delta",
                {"delta": clean_delta, "partial_text": partial_text},
            )

            buffered_text += clean_delta
            complete, buffered_text = extract_complete_sentences(buffered_text)
            for sentence in complete:
                clean_sentence = sentence.strip()
                if not clean_sentence:
                    continue
                emit_threadsafe(
                    "sentence",
                    {
                        "index": sentence_index,
                        "text": clean_sentence,
                        "emotion_tag": emotion_tag,
                    },
                )
                queue_sentence_threadsafe((sentence_index, clean_sentence))
                sentence_index += 1

        def llm_worker() -> None:
            nonlocal buffered_text, tag_buffer, sentence_index
            nonlocal first_token_logged, emotion_tag, emotion_tag_emitted
            try:
                for delta in get_chatbot().chat_stream(session.messages):
                    if not delta:
                        continue

                    if not first_token_logged:
                        first_token_logged = True
                        latency_ms = int((time.monotonic() - start_ts) * 1000)
                        print(f"🕐 First token received: {latency_ms} ms")
                        emit_threadsafe(
                            "milestone",
                            {"kind": "first-token", "latency_ms": latency_ms},
                        )

                    if not emotion_tag_emitted:
                        tag_buffer += delta
                        tag_match = EMOTION_TAG_RE.match(tag_buffer)
                        if tag_match:
                            candidate = tag_match.group(1).upper()
                            emotion_tag = (
                                candidate if candidate in APPROVED_EMOTIONS else "NEUTRAL"
                            )
                            emit_threadsafe("emotion-tag", {"emotion_tag": emotion_tag})
                            emotion_tag_emitted = True
                            remainder = tag_buffer[tag_match.end() :]
                            tag_buffer = ""
                            process_clean_delta(remainder)
                            continue

                        if len(tag_buffer) > 64 or "\n" in tag_buffer:
                            emotion_tag = "NEUTRAL"
                            emit_threadsafe("emotion-tag", {"emotion_tag": emotion_tag})
                            emotion_tag_emitted = True
                            process_clean_delta(tag_buffer)
                            tag_buffer = ""
                            continue

                        continue

                    process_clean_delta(delta)

                if not emotion_tag_emitted:
                    emotion_tag = "NEUTRAL"
                    emit_threadsafe("emotion-tag", {"emotion_tag": emotion_tag})
                    emotion_tag_emitted = True
                    process_clean_delta(tag_buffer)
                    tag_buffer = ""

                tail = buffered_text.strip()
                if tail:
                    if not SENTENCE_END_RE.search(tail):
                        tail = f"{tail}."
                    emit_threadsafe(
                        "sentence",
                        {
                            "index": sentence_index,
                            "text": tail,
                            "emotion_tag": emotion_tag,
                        },
                    )
                    queue_sentence_threadsafe((sentence_index, tail))
            except Exception as exc:
                emit_threadsafe("error", {"message": friendly_provider_error(exc)})
            finally:
                queue_sentence_threadsafe(None)

        tts = get_tts(tts_voice)

        async def audio_worker() -> None:
            nonlocal first_audio_logged
            try:
                while True:
                    sentence_item = await sentence_queue.get()
                    if sentence_item is None:
                        break
                    index, sentence_text = sentence_item
                    tts_text = stylize_tts_text(sentence_text, emotion_tag)
                    chunk_bytes = await asyncio.to_thread(tts.synthesize, tts_text)

                    if not first_audio_logged:
                        first_audio_logged = True
                        latency_ms = int((time.monotonic() - start_ts) * 1000)
                        print(f"🕐 First audio chunk ready: {latency_ms} ms")
                        await out_queue.put(
                            (
                                "milestone",
                                {"kind": "first-audio-chunk", "latency_ms": latency_ms},
                            )
                        )

                    await out_queue.put(
                        (
                            "audio-chunk",
                            {
                                "index": index,
                                "text": sentence_text,
                                "emotion_tag": emotion_tag,
                                "audio_base64": base64.b64encode(chunk_bytes).decode("ascii"),
                                "audio_mime": "audio/wav",
                            },
                        )
                    )
            except Exception as exc:
                await out_queue.put(("error", {"message": friendly_provider_error(exc)}))

        llm_task = asyncio.create_task(asyncio.to_thread(llm_worker))
        audio_task = asyncio.create_task(audio_worker())

        await out_queue.put(
            ("ack", {"session_id": session_id, "input_text": input_text})
        )

        async def finalize() -> None:
            await llm_task
            await audio_task
            output_text = "".join(output_parts).strip()
            if output_text:
                session.messages.append({"role": "assistant", "content": output_text})
                print(f"🤖 Output text: [{emotion_tag}] {output_text}")
            await out_queue.put(
                (
                    "done",
                    {
                        "session_id": session_id,
                        "output_text": output_text,
                        "emotion_tag": emotion_tag,
                    },
                )
            )
            await out_queue.put(None)

        finalize_task = asyncio.create_task(finalize())
        while True:
            queued = await out_queue.get()
            if queued is None:
                break
            event, payload = queued
            yield sse_event(event, payload)
        await finalize_task

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/respond/audio")
async def respond_audio(
    session_id: str = Form(default="web-demo"),
    tts_voice: str = Form(default="troy"),
    audio: UploadFile = File(...),
) -> JSONResponse:
    try:
        audio_bytes = await audio.read()
        if not audio_bytes:
            return JSONResponse(
                {"error": "Uploaded audio is empty. Please record and try again."},
                status_code=400,
            )

        content_type = audio.content_type or "unknown"
        file_name = audio.filename or "browser-audio.webm"
        print(f"🎤 Audio received: {len(audio_bytes)} bytes ({content_type})")

        input_text = await asyncio.to_thread(
            get_stt().transcribe_bytes, audio_bytes, file_name
        )
        input_text = input_text.strip()
        if not input_text:
            return JSONResponse(
                {"error": "Unable to transcribe audio. Please speak clearly and retry."},
                status_code=422,
            )

        print(f"🎤 Input text: {input_text}")

        session = session_store.get(session_id)
        session.messages.append({"role": "user", "content": input_text})

        raw_output = await asyncio.to_thread(get_chatbot().chat, session.messages)
        emotion_tag, output_text = split_emotion_tag(raw_output)
        output_text = output_text.strip()
        session.messages.append({"role": "assistant", "content": output_text})
        print(f"🤖 Output text: [{emotion_tag}] {output_text}")

        tts_text = stylize_tts_text(output_text, emotion_tag)
        audio_bytes = await asyncio.to_thread(get_tts(tts_voice).synthesize, tts_text)
        audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
        print(f"🔊 Audio output: generated {len(audio_bytes)} bytes (audio/wav)")

        return JSONResponse(
            {
                "session_id": session_id,
                "input_text": input_text,
                "output_text": output_text,
                "emotion_tag": emotion_tag,
                "audio_base64": audio_base64,
                "audio_mime": "audio/wav",
            }
        )
    except Exception as exc:
        print(f"[API Error] {exc}")
        return JSONResponse({"error": str(exc)}, status_code=500)
