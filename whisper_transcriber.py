# File: whisper_transcriber.py
import whisper
import pyaudio
import wave
import numpy as np
class WhisperTranscriber:
    def __init__(self, model_size="base"):
        self.model = whisper.load_model(model_size)
        
    def transcribe_audio_file(self, audio_path):
        """Transcribe pre-recorded audio"""
        result = self.model.transcribe(audio_path)
        return result["text"]
    
    def transcribe_realtime(self, duration=5):
        """Record and transcribe in real-time"""
        # Record audio
        audio = self.record_audio(duration)
        # Transcribe
        result = self.model.transcribe(audio)
        return result["text"]
    
    def record_audio(self, duration):
        """Record audio from microphone"""
        # PyAudio setup for recording
        # Return audio data
        pass