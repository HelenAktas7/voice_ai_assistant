import tempfile
import wave
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16000  # Whisper için ideal örnekleme hızı (16 kHz)
CHANNELS = 1         # Mono kayıt
DTYPE = "int16"      # 16-bit PCM WAV


def list_input_devices() -> list[dict]:
    """Sistemdeki kullanılabilir mikrofon cihazlarını döndürür."""
    devices = sd.query_devices()
    return [
        {"index": idx, "name": dev["name"], "channels": dev["max_input_channels"]}
        for idx, dev in enumerate(devices)
        if dev["max_input_channels"] > 0
    ]


def record_push_to_talk(
    output_path: Optional[str] = None,
    min_duration_sec: float = 0.3,
) -> Optional[str]:
    """
    Kullanıcı tekrar Enter'a basana kadar mikrofondan ses kaydeder.
    Çok kısa (kazara basılmış) kayıtlar için None döndürür.
    """
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        if status:
            # Buffer uyarısı olursa sessizce devam et
            pass
        chunks.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        callback=callback,
    ):
        input()  # Kullanıcı Enter'a basana kadar kaydet

    if not chunks:
        return None

    audio_data = np.concatenate(chunks, axis=0)
    duration_sec = len(audio_data) / SAMPLE_RATE

    if duration_sec < min_duration_sec:
        return None

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = tmp.name
        tmp.close()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 byte
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data.tobytes())

    return output_path
def record_until_silence(
    output_path: Optional[str] = None,
    silence_threshold: float = 500.0,
    silence_duration: float = 1.5,
    max_duration: float = 20.0,
    min_duration_sec: float = 0.3,
    debug_rms: bool = False,
) -> Optional[str]:
    """
    Konuşma başlayana kadar bekler, kullanıcı sustuğunda (silence_duration sn)
    kaydı otomatik bitirip WAV dosyasına yazar.
    """
    chunk_duration = 0.1  # Her blok 0.1 saniye
    blocksize = int(SAMPLE_RATE * chunk_duration)  # 1600 sample
    max_silent_chunks = int(silence_duration / chunk_duration)  # 1.5 sn -> 15 blok
    max_total_chunks = int(max_duration / chunk_duration)

    # Konuşmanın ilk hecesi kesilmesin diye konuşma öncesi son 0.3 sn'yi tamponda tutarız
    pre_buffer: deque[np.ndarray] = deque(maxlen=3)
    recorded_chunks: list[np.ndarray] = []

    speech_started = False
    silent_chunks = 0
    total_chunks = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        blocksize=blocksize,
    ) as stream:
        while total_chunks < max_total_chunks:
            chunk, _ = stream.read(blocksize)
            total_chunks += 1

            # int16 taşmasını (overflow) önlemek için float32'ye çevirip RMS hesaplıyoruz
            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))

            if debug_rms:
                print(f"RMS: {rms:6.1f} | konuşma={speech_started} | sessiz={silent_chunks}")

            if rms > silence_threshold:
                if not speech_started:
                    speech_started = True
                    recorded_chunks.extend(pre_buffer)
                recorded_chunks.append(chunk.copy())
                silent_chunks = 0
            else:
                if speech_started:
                    recorded_chunks.append(chunk.copy())
                    silent_chunks += 1
                    if silent_chunks >= max_silent_chunks:
                        break
                else:
                    pre_buffer.append(chunk.copy())

    if not recorded_chunks:
        return None

    audio_data = np.concatenate(recorded_chunks, axis=0)
    duration_sec = len(audio_data) / SAMPLE_RATE

    if duration_sec < min_duration_sec:
        return None

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = tmp.name
        tmp.close()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data.tobytes())

    return output_path    