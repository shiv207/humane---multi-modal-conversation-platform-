from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import json


@dataclass
class VoicePrompt:
    name: str
    embedding_path: Optional[Path] = None
    description: str = "Generic neutral tone"

    def load_embedding(self) -> Optional[bytes]:
        # Load the raw embedding bytes if an embedding file exists.

        if not self.embedding_path:
            return None
        try:
            return self.embedding_path.read_bytes()
        except FileNotFoundError:
            return None


@dataclass
class TextPrompt:

    name: str
    instructions: str


@dataclass
class SystemConditioning:
    # Aggregates audio/text prompts

    voice_prompt: VoicePrompt
    text_prompt: TextPrompt

    @classmethod
    def from_file(cls, config_path: Path) -> "SystemConditioning":
        # Load conditioning metadata from a simple JSON config.

        data: Dict[str, Any] = json.loads(config_path.read_text())
        voice_cfg = data.get("voice_prompt", {})
        text_cfg = data.get("text_prompt", {})
        voice = VoicePrompt(
            name=voice_cfg.get("name", "Default Voice"),
            embedding_path=Path(voice_cfg["embedding_path"])
            if voice_cfg.get("embedding_path")
            else None,
            description=voice_cfg.get("description", "Generic neutral tone"),
        )
        text = TextPrompt(
            name=text_cfg.get("name", "Default Persona"),
            instructions=text_cfg.get(
                "instructions",
                "You are Humane, a warm, playful, concise realtime voice assistant. "
                "Sound natural, emotionally aware, and fun without overdoing it.",
            ),
        )
        return cls(voice_prompt=voice, text_prompt=text)

    @classmethod
    def default(cls) -> "SystemConditioning":
        """Fallback conditioning used when no config is provided."""

        return cls(
            voice_prompt=VoicePrompt(name="Neutral Voice"),
            text_prompt=TextPrompt(
                name="Humane",
                instructions=(
                    "You are Humane, a concise, voice-first assistant with warmth, wit, and clear conversational timing."
                ),
            ),
        )

    def metadata(self) -> Dict[str, Any]:

        return {
            "voice_prompt": {
                "name": self.voice_prompt.name,
                "description": self.voice_prompt.description,
                "has_embedding": self.voice_prompt.embedding_path is not None,
            },
            "text_prompt": {
                "name": self.text_prompt.name,
                "instructions": self.text_prompt.instructions,
            },
        }
