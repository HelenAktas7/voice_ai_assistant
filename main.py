import os
import json
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

from src.audio_recorder import record_push_to_talk, record_until_silence
from src.llm import VoiceLLM
from src.logger import TranscriptLogger
from src.stt import SpeechToText
from src.tts import TextToSpeech

ctx = json.loads(Path("data/context.json").read_text(encoding="utf-8"))
assistant_name = ctx.get("assistant_name", "Asistan")
user_name = ctx.get("user_profile", {}).get("name", "Kullanıcı")

EXIT_COMMANDS = {
    "çıkış",
    "çık",
    "kapat",
    "görüşürüz",
    "hoşça kal",
    "bitir",
    "görüşmeyi bitir",
    "mülakatı bitir",
}

FIRST_MESSAGES = {
    "general": f"Merhaba {user_name} ! Ben sesli yapay zeka asistanın {assistant_name}. Sana bugün nasıl yardımcı olabilirim?",
    "interview": (
        "Merhaba, teknik mülakat pratiğine hoş geldin! "
        "Ben Senior AI Engineer mülakatçınım. Sana sırayla 5 teknik soru soracağım ve her cevabından sonra kısa geri bildirim vereceğim. "
        "Hazırsan ilk soruyla başlayalım: Kısaca kendini ve üzerinde çalıştığın bir yapay zeka projesini anlatır mısın?"
    ),
}


def main() -> None:
    load_dotenv()
    console = Console()

    console.print(
        Panel.fit(
            "[bold cyan]🎙️ Ücretsiz Gerçek Zamanlı Sesli Yapay Zeka Asistanı[/bold cyan]\n"
            "[dim]STT: Groq Whisper | LLM: Groq | TTS: edge-tts[/dim]",
            border_style="cyan",
        )
    )

    assistant_choice = console.input(
        "[bold cyan]Asistan modu seç (1: Genel Asistan, 2: AI Engineer Mülakat Koçu) [2]: [/bold cyan]"
    ).strip()
    assistant_mode = "general" if assistant_choice == "1" else "interview"

    rec_choice = console.input(
        "[bold cyan]Kayıt modu seç (1: Otomatik Sessizlik Algılama [VAD], 2: Bas-Konuş) [1]: [/bold cyan]"
    ).strip()
    use_vad = rec_choice != "2"

    stt = SpeechToText()
    llm = VoiceLLM(context_path="data/context.json", mode=assistant_mode)
    tts = TextToSpeech()
    logger = TranscriptLogger(mode=assistant_mode)

    mode_label = "AI Engineer Mülakat Koçu" if assistant_mode == "interview" else "Genel Asistan"
    console.print(
        f"[dim]Mod: {mode_label} | Ses: {tts.voice} | LLM: {llm.model} | STT: {stt.model}[/dim]\n"
    )

    first_message = FIRST_MESSAGES[assistant_mode]
    # Mülakat modunda ilk soruyu geçmişe ekleyelim ki LLM 2. sorudan devam edebilsin
    if assistant_mode == "interview":
        llm.history.append({"role": "assistant", "content": first_message})

    try:
        console.print(f"[bold green]Asistan:[/bold green] {first_message}")
        tts.speak(first_message)

        while True:
            if use_vad:
                console.print(
                    "\n[bold red]🎙️ Dinliyorum... Konuşabilirsin (çıkmak için 'görüşmeyi bitir' de veya Ctrl+C).[/bold red]"
                )
                audio_path = record_until_silence()
            else:
                command = console.input(
                    "\n[bold yellow]▶ Konuşmak için Enter'a bas (çıkmak için 'q' + Enter): [/bold yellow]"
                ).strip().lower()

                if command in {"q", "quit", "exit", "çık"}:
                    break

                console.print("[bold red]🔴 Dinleniyor... Konuşmanı bitirince tekrar Enter'a bas.[/bold red]")
                audio_path = record_push_to_talk()

            if not audio_path:
                console.print("[dim]Çok kısa kayıt alındı, tekrar deneyelim.[/dim]")
                continue

            try:
                with console.status("[cyan]Ses yazıya çevriliyor (STT)...[/cyan]"):
                    user_text, stt_ms = stt.transcribe(audio_path)
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)

            if not user_text:
                console.print("[dim]Ses algılanamadı, tekrar deneyelim.[/dim]")
                continue

            console.print(f"[bold blue]Sen:[/bold blue] {user_text}")

            normalized = user_text.lower().strip(".,!? ")
            if normalized in EXIT_COMMANDS:
                bye_text = "Görüşme için teşekkürler, şimdi detaylı değerlendirme raporunu hazırlıyorum!"
                console.print(f"[bold green]Asistan:[/bold green] {bye_text}")
                tts.speak(bye_text)
                break

            with console.status("[magenta]Yanıt düşünülüyor (LLM)...[/magenta]"):
                reply, llm_ms = llm.chat(user_text)

            console.print(f"[bold green]Asistan:[/bold green] {reply}")

            with console.status("[green]Ses üretiliyor (TTS)...[/green]"):
                tts_ms = tts.speak(reply)

            logger.add_turn(user_text, reply, stt_ms, llm_ms, tts_ms)

            total_sec = (stt_ms + llm_ms + tts_ms) / 1000
            console.print(
                f"[dim]⏱️ STT: {stt_ms:.0f} ms | LLM: {llm_ms:.0f} ms | "
                f"TTS: {tts_ms:.0f} ms | Toplam: {total_sec:.2f} sn[/dim]"
            )

    except KeyboardInterrupt:
        console.print("\n[yellow]Konuşma sonlandırıldı.[/yellow]")
    finally:
        tts.close()
        if logger.has_turns():
            with console.status("[cyan]Oturum özeti ve rapor hazırlanıyor...[/cyan]"):
                summary = llm.summarize(logger.format_conversation_text())
                saved_path = logger.save_markdown(summary)
            console.print(f"[bold green]💾 Konuşma ve rapor kaydedildi:[/bold green] {saved_path}")
        console.print("[dim]Güle güle![/dim]")


if __name__ == "__main__":
    main()