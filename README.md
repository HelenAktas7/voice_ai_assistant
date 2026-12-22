# 🎙️ Zekai — Custom Voice AI Assistant & Coaching Platform

Mikrofondan konuştuğunda seni gerçek zamanlı dinleyen, konuşmanı yazıya çeviren (**STT**), dil modeliyle bağlama duyarlı yanıt üreten (**LLM**) ve doğal nöral insan sesiyle geri okuyan (**TTS**) **%100 ücretsiz**, modüler ve çok modlu sesli yapay zeka asistanı.

Hazır tek-kutu ses ajanları (ör. kredi limitli servisler) yerine tüm **STT → LLM → TTS** ses boru hattı (*pipeline*) uçtan uca Python ile sıfırdan tasarlanmıştır.

---

## ✨ Öne Çıkan Özellikler

### 3 Farklı Sesli Asistan Modu
1. **💬 Genel Sesli Asistan (Türkçe):** Günlük sorular, teknik kavram açıklamaları ve konuşma geçmişini hatırlayan (*sliding window*) doğal sesli sohbet.
2. **🎯 Proje & Teknik Mülakat Koçu (AI / Veri Bilimi):**
   - Senior AI & Veri Bilimi mülakatçısı rolünde **5 adaptif teknik soru** sorar ve her cevaptan sonra kısa, yapıcı geri bildirim verir.
   - **Dinamik Proje Yükleme (*Context Injection*):** Başka herhangi bir projenin `.md`, `.py`, `.txt` veya `.json` dosyasını (README, kaynak kod, CV) arayüzden sürükle-bırak ile yükleyerek asistanı projeye gömmeden doğrudan o proje üzerinden teknik mülakata girebilirsin.
   - Kapanışta **10 üzerinden Genel Puan, Güçlü Yönler, Gelişim Alanları ve Çalışma Planı** içeren Markdown raporu üretir.
3. **🇬🇧 İngilizce Konuşma Pratiği & Mini Quiz Koçu:**
   - Seçtiğin konu *(ör. Present Perfect vs Past Simple)* ve CEFR seviyesine (`A2–C1`) göre önce doğal İngilizce sesli diyalog pratiği yapar, ardından 3 soruluk sözlü mini quiz ile öğrendiklerini test eder.
   - Kapanışta **Quiz Puanı, Gramer Hataları & Doğruları, Doğal İfade Önerileri ve Tekrar Planı** içeren analiz raporu oluşturur.

### İki Çalışma Arayüzü
- **🌸 Web Arayüzü (`app.py` — Streamlit):** Özel toz pembe chatbox tasarımı, tarayıcı mikrofon butonu (`st.audio_input`), canlı sohbet balonları, anlık gecikme kartları, dosya yükleme ve tek tıkla Markdown rapor indirme.
- **🖥️ Terminal Arayüzü (`main.py` — Rich):** RMS tabanlı **Otomatik Sessizlik Algılama (VAD)** veya **Bas-Konuş** desteği ile konsoldan gerçek zamanlı sesli kullanım.

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart LR
    A["🎤 Mikrofon<br/>(Streamlit Web / sounddevice VAD)"] --> B["📝 STT<br/>Groq Whisper v3 Turbo"]
    B --> C["🧠 LLM + Bağlam<br/>Groq openai/gpt-oss-120b"]
    E[("📄 context.json +<br/>Yüklenen Proje Dosyası")] --> C
    C --> F["🔊 TTS<br/>Microsoft edge-tts (TR & EN)"]
    F --> G["📢 Hoparlör / Tarayıcı<br/>(MP3 Stream / pygame)"]
    B -.-> H[("💾 transcripts/<br/>Rapor & Performans .md")]
    C -.-> H
```

---

## 🛠️ Teknoloji Yığını

| Katman | Teknoloji | Görev |
| :--- | :--- | :--- |
| **Dil** | Python 3.11+ | Çekirdek uygulama ve asenkron ses akışı |
| **Web Arayüzü** | `streamlit` | Tarayıcı mikrofonu, canlı chatbox, dosya yükleme, rapor indirme |
| **Terminal UI** | `rich` | Durum göstergeleri ve renkli terminal akışı |
| **Ses Kaydı & VAD** | `sounddevice`, `numpy`, `wave` | 16 kHz mono WAV kayıt ve RMS tabanlı sessizlik algılama |
| **STT (Ses → Yazı)** | **Groq API** (`whisper-large-v3-turbo`) | Yüksek doğruluklu, düşük gecikmeli Türkçe & İngilizce transkripsiyon |
| **LLM (Beyin)** | **Groq API** (`openai/gpt-oss-120b`) | Adaptif diyalog, mülakat değerlendirmesi ve oturum raporlama |
| **TTS (Yazı → Ses)** | **`edge-tts`** (`tr-TR-*`, `en-US-*`, `en-GB-*`) | %100 ücretsiz, API anahtarsız doğal nöral Türkçe ve İngilizce sesler |
| **Ses Çalma** | `pygame` (CLI) / HTML5 Audio (Web) | `ffmpeg` gerektirmeden Windows uyumlu MP3 oynatma |
| **Konfigürasyon** | `python-dotenv` | Gizli anahtarların `.env` üzerinden güvenli yönetimi |

---

## ⚙️ Mühendislik Detayları ve Performans

Canlı testlerde ölçülen tipik uçtan uca gecikme (*latency*) değerleri:

| Aşama | Ortalama Süre | Gözlem |
| :--- | :--- | :--- |
| **STT (Groq Whisper v3 Turbo)** | ~480 ms | 16 kHz mono WAV doğrudan bellekten gönderilir |
| **LLM (Groq `gpt-oss-120b`)** | ~400–810 ms | Kayan pencere (*sliding window*) ile token boyutu kontrollü tutulur |
| **TTS (`edge-tts`)** | ~1.8–3.8 sn | Toplam sürenin ana darboğazı; cümle bazlı streaming veya lokal Piper TTS ile daha da düşürülebilir |

**Uygulanan Kritik Çözümler:**
- **RMS `int16` Taşma Koruması & Pre-Buffer VAD:** `src/audio_recorder.py` içinde ses enerjisi hesaplanırken `int16` taşmasını (*integer overflow*) önlemek için `float32` dönüşümü yapılır ve konuşmanın ilk hecesi kesilmesin diye `deque(maxlen=3)` ile 0.3 saniyelik ön tampon (*pre-buffer*) tutulur.
- **Hata Toleranslı TTS (`Retry + Fallback`):** `src/tts.py` içinde ücretsiz WebSocket bağlantısının anlık kopmalarına (`close code 1006`) karşı artan beklemeli yeniden deneme ve otomatik yedek ses (*fallback voice*) mekanizması bulunur.
- **Konuşma Diline Özel Temizleme:** System prompt kurallarına ek olarak regex tabanlı `_clean_for_speech()` filtresi ile markdown karakterleri temizlenir; böylece TTS sembolleri sesli okumaz.
- **Bellek İçi Web Akışı:** Web arayüzünde hem STT (`transcribe_bytes`) hem TTS (`synthesize_bytes`) diskte geçici dosya oluşturmadan doğrudan bellek üzerinden çalışır.

---

## 📁 Proje Klasör Yapısı

```text
voice-ai-assistant/
├── .env.example            # Ortam değişkeni şablonu (.env .gitignore içindedir)
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                  # Streamlit web arayüzü (3 mod, dosya yükleme, rapor indirme)
├── main.py                 # Terminal uygulaması (VAD + Bas-Konuş)
├── data/
│   └── context.json        # Asistan adı, kullanıcı profili ve mülakat konu havuzu
├── transcripts/            # Otomatik kaydedilen konuşma ve değerlendirme raporları (.md)
└── src/
    ├── __init__.py
    ├── audio_recorder.py   # Mikrofon kaydı (Bas-Konuş + RMS tabanlı VAD)
    ├── stt.py              # Groq Whisper STT (dosya & bellek içi bayt desteği)
    ├── llm.py              # 3 modlu LLM yöneticisi, context injection ve raporlama
    ├── tts.py              # edge-tts sentezleyici (retry + fallback + MP3 stream)
    └── logger.py           # Konuşma geçmişi, latency tablosu ve Markdown kayıt
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonla ve Sanal Ortam Oluştur
```powershell
git clone <repo-url>
cd voice-ai-assistant
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Ortam Değişkenlerini Ayarla
[Groq Console](https://console.groq.com/keys) üzerinden ücretsiz bir API anahtarı oluştur. Ardından `.env.example` dosyasını `.env` olarak kopyalayıp anahtarını ekle:

```env
GROQ_API_KEY=gsk_buraya_kendi_anahtarini_yaz
TTS_VOICE=tr-TR-AhmetNeural
LLM_MODEL=openai/gpt-oss-120b
STT_MODEL=whisper-large-v3-turbo
```

### 3. Uygulamayı Başlat

**Web Arayüzü (Önerilen):**
```powershell
.\venv\Scripts\streamlit.exe run app.py
```

**Terminal Arayüzü (VAD / Bas-Konuş):**
```powershell
.\venv\Scripts\python.exe main.py
```

---

## 🔒 Güvenlik Notu
Gerçek API anahtarlarını içeren `.env` dosyası, `venv/` klasörü ve kişisel `transcripts/` kayıtları `.gitignore` ile Git takibinin dışında tutulur.
