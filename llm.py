import os
from pathlib import Path
from typing import Iterator, Optional

from groq import Groq

try:
    from .conditioning import SystemConditioning
    from .session import SessionManager
except ImportError:
    from conditioning import SystemConditioning
    from session import SessionManager


MODELS = {
    "llama-3.3-70b-versatile": "Meta Llama 3.3 70B - Best overall",
    "llama-3.1-8b-instant": "Meta Llama 3.1 8B - Fast responses",
    "openai/gpt-oss-120b": "OpenAI GPT-OSS 120B - Advanced reasoning",
    "openai/gpt-oss-20b": "OpenAI GPT-OSS 20B - Low latency",
}

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _friendly_provider_message(error: Exception) -> str:
    message = str(error)
    if "Access denied. Please check your network settings." in message:
        return (
            "I can't reach the AI service right now. Check your network, VPN, or firewall "
            "settings and try again."
        )
    return "Sorry, I encountered an error. Please try again."


class ChatBot:
    
    def __init__(self, api_key=None, model=DEFAULT_MODEL, temperature=0.4):
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Missing GROQ_API_KEY - set it in your environment")
        
        self.groq = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
    
    def chat(self, messages):
        try:
            response = self.groq.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[Chat Error] {e}")
            return _friendly_provider_message(e)

    def chat_stream(self, messages) -> Iterator[str]:
        try:
            stream = self.groq.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    yield delta
        except Exception as e:
            print(f"[Chat Stream Error] {e}")
            yield _friendly_provider_message(e)


class Conversation:

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        max_history: int = 10,
        conditioning: Optional[SystemConditioning] = None,
        conditioning_config: Optional[Path] = None,
    ):
        if conditioning_config:
            conditioning = SystemConditioning.from_file(conditioning_config)
        self.conditioning = conditioning or SystemConditioning.default()
        self.session = SessionManager(
            max_turns=max_history,
            system_prompt=system_prompt,
            conditioning=self.conditioning,
        )

    def add_user_message(self, text: str) -> None:
        self.session.add_user_utterance(text)

    def add_assistant_message(self, text: str) -> None:
        self.session.add_assistant_response(text)

    def get_messages(self):
        return self.session.build_messages()

    def clear(self):
        self.session.clear()
