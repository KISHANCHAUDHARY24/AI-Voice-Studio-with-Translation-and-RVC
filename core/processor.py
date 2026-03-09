import librosa
import soundfile as sf
import os
import numpy as np
import asyncio
import edge_tts
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator

class AudioProcessor:
    @staticmethod
    def reduce_noise(input_path, output_path):
        y, sr = librosa.load(input_path, sr=None)
        y_cleaned = librosa.effects.preemphasis(y)
        sf.write(output_path, y_cleaned, sr)
        return output_path

    @staticmethod
    def change_pitch(input_path, output_path, steps):
        y, sr = librosa.load(input_path, sr=None)
        y_pitched = librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)
        sf.write(output_path, y_pitched, sr)
        return output_path
    
    @staticmethod
    def apply_emotion(y, sr, emotion="neutral"):
        if emotion == "angry":
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
            y = librosa.effects.time_stretch(y, rate=1.2)
        elif emotion == "sad":
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
            y = librosa.effects.time_stretch(y, rate=0.8)
        elif emotion == "whisper":
            y = librosa.effects.preemphasis(y)
            noise = np.random.randn(len(y)) * 0.01
            y = y + noise
        return y

    @staticmethod
    def apply_effect(y, sr, effect=None):
        if not effect: return y
        if effect == "robot":
            times = np.arange(len(y)) / sr
            carrier = np.sin(2 * np.pi * 50 * times)
            y = y * carrier
        elif effect == "monster":
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=-5)
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))
        return y

    @staticmethod
    def normalize_audio(input_path, output_path, target_sr=44100):
        try:
            y, sr = librosa.load(input_path, sr=target_sr)
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))
            sf.write(output_path, y, target_sr, subtype='PCM_16')
            return output_path
        except Exception as e:
            raise Exception(f"Audio Loading Failed: {e}")

# --- NEW CLASS FOR TRANSLATION ---
class TranslatorEngine:
    def __init__(self):
        # Uses your RTX 3060 (cuda) for fast transcription
        self.asr_model = WhisperModel("base", device="cuda", compute_type="float16")

    def translate_text(self, input_audio_path, source_lang, target_lang):
        # 1. Speech to Text
        segments, _ = self.asr_model.transcribe(input_audio_path, language=source_lang)
        text = " ".join([seg.text for seg in segments])
        # 2. Translate
        translated = GoogleTranslator(source=source_lang, target=target_lang).translate(text)
        return translated

    async def text_to_speech(self, text, target_lang, output_path):
        # ne-NP-HemkalaNeural is a high quality Nepali voice
        voices = {"ne": "ne-NP-HemkalaNeural", "en": "en-US-GuyNeural", "de": "de-DE-KatjaNeural"}
        voice = voices.get(target_lang, "ne-NP-SagarNeural")
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)