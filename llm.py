import os

from groq import Groq


MODELS = {
    "llama-3.3-70b": "Meta Llama 3.3 70B - Best overall",
    "llama-3.1-8b": "Meta Llama 3.1 8B - Fast responses",
    "gpt-oss-120b": "OpenAI GPT-OSS 120B - Advanced reasoning",
    "gpt-oss-20b": "OpenAI GPT-OSS 20B - Low latency",
}

DEFAULT_MODEL = "llama-3.3-70b-versatile"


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
            return "Sorry, I encountered an error. Please try again."


class Conversation:
    
    def __init__(self, system_prompt="You are a helpful voice assistant. Keep responses concise.", max_history=10):
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.history = []
    
    def add_user_message(self, text):
        text = text.strip()
        if text:
            self.history.append({"role": "user", "content": text})
            self._trim_history()
    
    def add_assistant_message(self, text):
        text = text.strip()
        if text:
            self.history.append({"role": "assistant", "content": text})
            self._trim_history()
    
    def get_messages(self):
        return [
            {"role": "system", "content": self.system_prompt},
            *self.history
        ]
    
    def clear(self):
        self.history.clear()
    
    def _trim_history(self):
        if len(self.history) > self.max_history * 2:
            self.history = self.history[-self.max_history * 2:]
