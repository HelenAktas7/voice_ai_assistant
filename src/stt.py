import os
import time
from pathlib import Path

from groq import Groq


class SpeechToText:
    """Groq Whisper API kullanarak sesi (dosya veya bellekten) metne çevirir."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY bulunamadı. .env dosyasını kontrol et.")

        self.model = model or os.getenv("STT_MODEL", "whisper-large-v3-turbo")
        self.client = Groq(api_key=self.api_key)

    def transcribe(self, audio_path: str, language: str | None = "tr") -> tuple[str, float]:
        """Diskteki WAV/MP3 dosyasını yazıya çevirir. Döndürür: (metin, gecikme_ms)"""
        path = Path(audio_path)
        return self.transcribe_bytes(path.read_bytes(), filename=path.name, language=language)

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "recording.wav",
        language: str | None = "tr",
    ) -> tuple[str, float]:
        """Tarayıcıdan gelen ses baytlarını disk yazmadan yazıya çevirir."""
        start = time.perf_counter()

        kwargs = {
            "file": (filename, audio_bytes),
            "model": self.model,
        }
        if language:
            kwargs["language"] = language

        transcription = self.client.audio.transcriptions.create(**kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        text = (getattr(transcription, "text", None) or str(transcription)).strip()
        return text, elapsed_ms