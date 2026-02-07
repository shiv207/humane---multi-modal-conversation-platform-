import asyncio
import signal
import sys
from dotenv import load_dotenv

load_dotenv()

from llm import ChatBot, Conversation
from stt import Microphone, SpeechToText
from tts import TextToSpeech


class VoiceAssistant:
    
    def __init__(self):
        print("🎙️  Initializing voice assistant...")
        
        self.mic = Microphone(sample_rate=16000)
        self.stt = SpeechToText()
        self.chatbot = ChatBot()
        self.tts = TextToSpeech()
        self.conversation = Conversation()
        
        self.running = False
        self.is_speaking = False
    
    async def run(self):
        self.running = True
        
        print("\n✅ Voice assistant ready!")
        print("💡 Start speaking to chat with AI")
        print("⏸️  Press Ctrl+C to exit\n")
        
        with self.mic:
            tasks = [
                asyncio.create_task(self._listen_loop()),
                asyncio.create_task(self._respond_loop()),
            ]
            
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                pass
    
    async def _listen_loop(self):
        loop = asyncio.get_running_loop()
        
        while self.running:
            audio = await loop.run_in_executor(None, self.mic.listen_for_speech)
            
            if audio is None:
                continue
            
            if self.is_speaking:
                print("\n⚡ [Interrupted]")
                self.tts.stop()
                self.is_speaking = False
            
            text = await loop.run_in_executor(
                None, 
                self.stt.transcribe, 
                audio, 
                self.mic.sample_rate
            )
            
            if text:
                print(f"\n👤 You: {text}")
                self.conversation.add_user_message(text)
                
                messages = self.conversation.get_messages()
                response = await loop.run_in_executor(
                    None,
                    self.chatbot.chat,
                    messages
                )
                
                self.conversation.add_assistant_message(response)
                
                self.is_speaking = True
                await loop.run_in_executor(None, self.tts.speak, response)
                self.is_speaking = False
    
    async def _respond_loop(self):
        while self.running:
            await asyncio.sleep(0.1)
    
    def stop(self):
        print("\n\n👋 Shutting down...")
        self.running = False
        self.mic.stop()
        self.tts.stop()


def main():
    assistant = VoiceAssistant()
    
    def handle_interrupt(sig, frame):
        assistant.stop()
    
    signal.signal(signal.SIGINT, handle_interrupt)
    
    try:
        asyncio.run(assistant.run())
    except KeyboardInterrupt:
        pass
    finally:
        assistant.stop()


if __name__ == "__main__":
    main()
