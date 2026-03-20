"""Session memory and speech state tracking for the voice assistant prototype."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Dict, List, Optional

try:
    from .conditioning import SystemConditioning
except ImportError:
    from conditioning import SystemConditioning


@dataclass
class ConversationTurn:
    """Represents a single conversational turn."""

    role: str
    content: str
    timestamp: float = field(default_factory=time)


@dataclass
class SpeechState:
    """Tracks if the assistant is speaking and whether a barge-in is pending."""

    assistant_speaking: bool = False
    barge_in_requested: bool = False

    def mark_speaking(self, speaking: bool) -> None:
        self.assistant_speaking = speaking
        if not speaking:
            self.barge_in_requested = False

    def request_barge_in(self) -> None:
        if self.assistant_speaking:
            self.barge_in_requested = True


class SessionManager:
    """In-memory conversation history with helper utilities for LLM prompts."""

    def __init__(
        self,
        max_turns: int = 10,
        system_prompt: Optional[str] = None,
        conditioning: Optional[SystemConditioning] = None,
    ) -> None:
        self.max_turns = max_turns
        self._history: List[ConversationTurn] = []
        self.speech_state = SpeechState()
        self.conditioning = conditioning or SystemConditioning.default()
        self._system_prompt = (
            system_prompt or self.conditioning.text_prompt.instructions
        )

    def add_user_utterance(self, content: str) -> None:
        """Add the latest user utterance to history."""

        self._append_turn("user", content)

    def add_assistant_response(self, content: str) -> None:
        """Add the assistant response to history."""

        self._append_turn("assistant", content)

    def _append_turn(self, role: str, content: str) -> None:
        content = content.strip()
        if not content:
            return
        self._history.append(ConversationTurn(role=role, content=content))
        # Keep only most recent turns to limit prompt size.
        if len(self._history) > self.max_turns * 2:
            self._history = self._history[-self.max_turns * 2 :]

    def build_messages(self) -> List[Dict[str, str]]:
        """Return chat messages formatted for LLM APIs."""

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._system_prompt}
        ]
        for turn in self._history:
            messages.append({"role": turn.role, "content": turn.content})
        return messages

    def latest_user_message(self) -> Optional[str]:
        """Convenience helper that returns the most recent user utterance."""

        for turn in reversed(self._history):
            if turn.role == "user":
                return turn.content
        return None

    def clear(self) -> None:
        """Reset the session."""

        self._history.clear()
        self.speech_state.mark_speaking(False)
