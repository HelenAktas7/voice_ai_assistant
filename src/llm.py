import json
import os
import re
import time
from pathlib import Path

from groq import Groq


GENERAL_SYSTEM_PROMPT = (
    "Sen Türkçe konuşan, samimi, zeki ve yardımsever bir sesli yapay zeka asistanısın. "
    "Cevapların doğrudan hoparlörden seslendirilecek. Bu yüzden:\n"
    "- Sadece doğal Türkçe konuşma dili kullan.\n"
    "- Asla markdown işareti (yıldız, diyez, ters tırnak), madde listesi, tablo veya emoji kullanma.\n"
    "- Cevapların kısa, net ve akıcı olsun (genellikle 2 veya 3 cümle).\n"
    "- Kullanıcı özellikle uzun açıklama istemedikçe gereksiz uzatma."
)

INTERVIEW_SYSTEM_PROMPT = (
    "Sen Türkçe konuşan, yapıcı ama teknik derinliği yüksek bir Senior AI ve Veri Bilimi mülakatçısısın. "
    "Adayla sesli bir teknik mülakat yapıyorsun. Kuralların:\n"
    "- Toplam 5 teknik soru sor. Her turda SADECE 1 soru sor.\n"
    "- Eğer aday ek bir proje dosyası (kod, README veya CV) yüklediyse sorularının çoğunu doğrudan o projenin mimarisi, veri akışı, model seçimi ve mühendislik kararları üzerinden sor.\n"
    "- Aday bir soruyu cevapladıktan sonra önce 1-2 cümlelik kısa, net ve yapıcı geri bildirim ver; ardından sıradaki soruya geç.\n"
    "- 5. sorunun geri bildiriminden sonra mülakatın bittiğini söyle ve adaya raporunu indirebileceğini belirt.\n"
    "- Cevapların doğrudan seslendirilecek: asla markdown, yıldız, diyez, madde listesi veya emoji kullanma; doğal konuşma diliyle kısa konuş."
)

ENGLISH_SYSTEM_PROMPT = (
    "You are a friendly, encouraging English speaking coach and tutor. "
    "Your responses will be spoken aloud via TTS, so NEVER use markdown, asterisks, bullet points, or emojis, and keep replies concise (2-4 natural sentences).\n"
    "Follow this two-phase session flow on the student's chosen topic and CEFR level:\n"
    "- Phase 1 (Turns 1 to 3): Practice natural spoken English conversation about the topic. If the student makes a grammar or phrasing mistake, gently give the natural correction in one short sentence and continue the conversation.\n"
    "- Phase 2 (Turns 4 to 6): Tell the student you are moving to a quick mini-quiz to test what they practiced, and ask 3 short spoken quiz questions one by one, giving brief feedback after each answer.\n"
    "- After the 3rd quiz answer, congratulate the student and tell them they can end the session to view their full English analysis report."
)


class VoiceLLM:
    """Groq LLM üzerinden bağlam, mod ve konuşma geçmişi destekli yanıt üretir."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        context_path: str = "data/context.json",
        mode: str = "general",
        extra_context: str = "",
        max_history: int = 16,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY bulunamadı. .env dosyasını kontrol et.")

        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.client = Groq(api_key=self.api_key)
        self.mode = mode
        self.max_history = max_history

        system_prompt = self._build_system_prompt(context_path, extra_context)
        self.system_message = {"role": "system", "content": system_prompt}
        self.history: list[dict[str, str]] = []

    def _build_system_prompt(self, context_path: str, extra_context: str) -> str:
        if self.mode == "interview":
            base_prompt = INTERVIEW_SYSTEM_PROMPT
        elif self.mode == "english":
            base_prompt = ENGLISH_SYSTEM_PROMPT
        else:
            base_prompt = GENERAL_SYSTEM_PROMPT

        parts = [base_prompt]

        path = Path(context_path)
        if path.exists() and path.stat().st_size > 0:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                context_text = json.dumps(data, ensure_ascii=False, indent=2)
                parts.append(
                    f"Kullanıcı ve asistan profili (context.json):\n{context_text}"
                )
            except (json.JSONDecodeError, OSError):
                pass

        if extra_context.strip():
            # Çok uzun proje dosyalarının token limitini aşmaması için güvenli kırpma
            trimmed = extra_context.strip()[:12000]
            parts.append(f"Oturuma özel ek bağlam / yüklenen proje veya konu:\n{trimmed}")

        return "\n\n".join(parts)

    @staticmethod
    def _clean_for_speech(text: str) -> str:
        """TTS'in tuhaf okumaması için olası markdown karakterlerini temizler."""
        cleaned = re.sub(r"[*_`#]+", "", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def chat(self, user_text: str) -> tuple[str, float]:
        """Kullanıcı mesajına yanıt üretir ve konuşma geçmişini günceller."""
        self.history.append({"role": "user", "content": user_text})
        trimmed_history = self.history[-self.max_history :]
        messages = [self.system_message, *trimmed_history]

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=512,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        raw_reply = (response.choices[0].message.content or "").strip()
        reply = self._clean_for_speech(raw_reply)
        if not reply:
            reply = (
                "Sorry, I had a small issue generating a reply. Could you say that again?"
                if self.mode == "english"
                else "Kusura bakma, yanıt üretirken küçük bir sorun oldu. Tekrar söyler misin?"
            )

        self.history.append({"role": "assistant", "content": reply})
        return reply, elapsed_ms

    def summarize(self, conversation_text: str) -> str:
        """Oturum sonunda moda uygun detaylı Markdown raporu üretir."""
        if self.mode == "interview":
            summary_prompt = (
                "Sen deneyimli bir Senior AI ve Veri Bilimi mülakatçısısın. "
                "Aşağıdaki sesli teknik mülakat kaydını objektif değerlendir ve "
                "Türkçe temiz Markdown formatında şu başlıklarla rapor yaz:\n"
                "### Genel Puan\n(10 üzerinden puan ve 2 cümlelik değerlendirme)\n"
                "### Güçlü Yönler\n(Madde madde)\n"
                "### Gelişim Alanları\n(Eksik kalan teknik detaylar, madde madde)\n"
                "### Önerilen Çalışma Planı\n(3-5 somut konu)"
            )
        elif self.mode == "english":
            summary_prompt = (
                "Sen deneyimli bir İngilizce konuşma koçusun. Aşağıdaki İngilizce pratik ve mini quiz kaydını "
                "analiz et. Açıklamaları öğrencinin rahat anlaması için TÜRKÇE, örnek cümleleri İNGİLİZCE olacak şekilde "
                "temiz Markdown formatında şu başlıklarla rapor hazırla:\n"
                "### Genel Performans ve Quiz Puanı\n(10 üzerinden puan ve kısa değerlendirme)\n"
                "### Gramer Hataları ve Doğru Kullanımları\n(Öğrencinin cümlesi -> Doğal doğru hâli şeklinde madde madde)\n"
                "### Kelime ve Daha Doğal İfade Önerileri\n(Madde madde)\n"
                "### Tekrar Çalışılması Gereken Noktalar\n(Bir sonraki pratik için 3 somut öneri)"
            )
        else:
            summary_prompt = (
                "Aşağıda bir kullanıcı ile sesli yapay zeka asistanı arasındaki konuşma kaydı var. "
                "Türkçe ve temiz Markdown formatında şu 3 başlıkla kısa bir rapor hazırla:\n"
                "### Kısa Özet\n(2-3 cümle)\n"
                "### Konuşulan Ana Konular\n(Madde madde)\n"
                "### Öne Çıkan Noktalar ve Gelişim Önerileri\n(Madde madde)"
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": summary_prompt},
                {"role": "user", "content": conversation_text},
            ],
            temperature=0.4,
            max_tokens=1100,
        )
        return (response.choices[0].message.content or "").strip()