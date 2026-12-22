import asyncio
import os
import tempfile
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import edge_tts
import pygame


FALLBACK_VOICES = {
    "tr-TR-AhmetNeural": "tr-TR-EmelNeural",
    "tr-TR-EmelNeural": "tr-TR-AhmetNeural",
    "en-US-AndrewNeural": "en-US-AriaNeural",
    "en-US-AriaNeural": "en-US-AndrewNeural",
    "en-GB-SoniaNeural": "en-US-AriaNeural",
}


class TextToSpeech:
    """Microsoft edge-tts ile metni doğal sese çevirir (retry + fallback korumalı)."""

    def __init__(self, voice: str | None = None, rate: str = "+0%"):
        self.voice = voice or os.getenv("TTS_VOICE", "tr-TR-AhmetNeural")
        self.rate = rate
        self._mixer_ready = False

    def _ensure_mixer(self) -> None:
        if not self._mixer_ready:
            pygame.mixer.init()
            self._mixer_ready = True

    async def _synthesize(self, text: str, output_path: str, voice: str) -> None:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=self.rate)
        await communicate.save(output_path)

    async def _synthesize_bytes_async(self, text: str, voice: str) -> bytes:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=self.rate)
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    def synthesize_bytes(self, text: str, retries: int = 3) -> tuple[bytes, float]:
        """
        Web arayüzü için metni bellekte MP3 baytlarına çevirir.
        Sunucu anlık koparsa (1006) otomatik tekrar dener ve yedek sese geçer.
        """
        start = time.perf_counter()
        fallback = FALLBACK_VOICES.get(self.voice, "tr-TR-EmelNeural")
        attempts = [self.voice] * retries + [fallback]

        for idx, voice in enumerate(attempts):
            try:
                audio_bytes = asyncio.run(self._synthesize_bytes_async(text, voice))
                if audio_bytes:
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    return audio_bytes, elapsed_ms
            except Exception:
                if idx < len(attempts) - 1:
                    time.sleep(0.4 * (idx + 1))

        # Tüm denemeler başarısız olursa uygulamayı çökertme, yazılı devam et
        elapsed_ms = (time.perf_counter() - start) * 1000
        return b"", elapsed_ms

    def synthesize_to_file(self, text: str, output_path: str, retries: int = 3) -> float:
        """Metni MP3 dosyasına sentezler ve süreyi (ms) döndürür."""
        start = time.perf_counter()
        fallback = FALLBACK_VOICES.get(self.voice, "tr-TR-EmelNeural")
        attempts = [self.voice] * retries + [fallback]

        last_err = None
        for idx, voice in enumerate(attempts):
            try:
                asyncio.run(self._synthesize(text, output_path, voice))
                return (time.perf_counter() - start) * 1000
            except Exception as err:
                last_err = err
                if idx < len(attempts) - 1:
                    time.sleep(0.4 * (idx + 1))

        raise last_err  # type: ignore[misc]

    def speak(self, text: str) -> float:
        """Terminal kullanımı için metni sese çevirir ve hoparlörden oynatır."""
        self._ensure_mixer()

        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        temp_path = tmp.name
        tmp.close()

        try:
            gen_ms = self.synthesize_to_file(text, temp_path)

            pygame.mixer.music.load(temp_path)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                time.sleep(0.05)

            return gen_ms
        finally:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
            except Exception:
                pass

            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def close(self) -> None:
        if self._mixer_ready:
            pygame.mixer.quit()
            self._mixer_ready = False