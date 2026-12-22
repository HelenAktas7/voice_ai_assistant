from datetime import datetime
from pathlib import Path


class TranscriptLogger:
    """Konuşma turlarını ve gecikme metriklerini biriktirip Markdown raporu olarak kaydeder."""

    def __init__(self, output_dir: str = "transcripts", mode: str = "general"):
        self.output_dir = Path(output_dir)
        self.mode = mode
        self.started_at = datetime.now()
        self.turns: list[dict] = []

    def add_turn(
        self,
        user_text: str,
        assistant_text: str,
        stt_ms: float,
        llm_ms: float,
        tts_ms: float,
    ) -> None:
        self.turns.append(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "user": user_text,
                "assistant": assistant_text,
                "stt_ms": stt_ms,
                "llm_ms": llm_ms,
                "tts_ms": tts_ms,
                "total_ms": stt_ms + llm_ms + tts_ms,
            }
        )

    def has_turns(self) -> bool:
        return len(self.turns) > 0

    def format_conversation_text(self) -> str:
        """LLM'e özet çıkarması için temiz konuşma metni döndürür."""
        lines = []
        for idx, turn in enumerate(self.turns, start=1):
            lines.append(f"[Tur {idx}] Kullanıcı: {turn['user']}")
            lines.append(f"[Tur {idx}] Asistan: {turn['assistant']}")
        return "\n".join(lines)

    def save_markdown(self, summary: str | None = None) -> Path:
        """Transkripti, ortalama gecikme tablosunu ve LLM özetini .md dosyasına kaydeder."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"session_{self.started_at.strftime('%Y-%m-%d_%H-%M-%S')}.md"
        filepath = self.output_dir / filename

        count = len(self.turns)
        avg_stt = sum(t["stt_ms"] for t in self.turns) / count
        avg_llm = sum(t["llm_ms"] for t in self.turns) / count
        avg_tts = sum(t["tts_ms"] for t in self.turns) / count
        avg_total = sum(t["total_ms"] for t in self.turns) / count

        md = [
            f"# 🎙️ Sesli Asistan Oturumu ({self.started_at.strftime('%Y-%m-%d %H:%M')})",
            "",
            f"- **Mod:** `{self.mode}`",
            f"- **Toplam Tur:** {count}",
            "",
            "## ⏱️ Performans Özeti (Ortalama Gecikme)",
            "",
            "| Aşama | Ortalama Süre |",
            "| :--- | :--- |",
            f"| STT (Whisper) | {avg_stt:.0f} ms |",
            f"| LLM (Groq) | {avg_llm:.0f} ms |",
            f"| TTS (edge-tts) | {avg_tts:.0f} ms |",
            f"| **Toplam** | **{avg_total / 1000:.2f} sn** |",
            "",
        ]

        if summary:
            md.extend(
                [
                    "## 📝 Oturum Özeti ve Gelişim Alanları",
                    "",
                    summary.strip(),
                    "",
                ]
            )

        md.extend(["## 💬 Konuşma Kaydı", ""])
        for idx, turn in enumerate(self.turns, start=1):
            md.extend(
                [
                    f"### Tur {idx} ({turn['time']})",
                    f"- **Sen:** {turn['user']}",
                    f"- **Asistan:** {turn['assistant']}",
                    f"- *Gecikme:* STT {turn['stt_ms']:.0f} ms | LLM {turn['llm_ms']:.0f} ms | TTS {turn['tts_ms']:.0f} ms",
                    "",
                ]
            )

        filepath.write_text("\n".join(md), encoding="utf-8")
        return filepath