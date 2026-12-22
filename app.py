import html
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.llm import VoiceLLM
from src.logger import TranscriptLogger
from src.stt import SpeechToText
from src.tts import TextToSpeech

load_dotenv()

st.set_page_config(
    page_title="Zekai — Sesli Yapay Zeka Asistanı",
    page_icon="🌸",
    layout="centered",
)

VOICES = {
    "🇹🇷 Ahmet (Türkçe Erkek)": "tr-TR-AhmetNeural",
    "🇹🇷 Emel (Türkçe Kadın)": "tr-TR-EmelNeural",
    "🇺🇸 Andrew (İngilizce US Erkek)": "en-US-AndrewNeural",
    "🇺🇸 Aria (İngilizce US Kadın)": "en-US-AriaNeural",
    "🇬🇧 Sonia (İngilizce UK Kadın)": "en-GB-SoniaNeural",
}

MODES = {
    "💬 Genel Asistan": "general",
    "🎯 Proje & Teknik Mülakat Koçu": "interview",
    "🇬🇧 İngilizce Pratik & Quiz Koçu": "english",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Çok çok açık pembe ana arka plan */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #FFF7FA 0%, #FDECF3 100%);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        /* Sol panel yumuşak pembe */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FCEAF1 0%, #F8DCE8 100%);
            border-right: 1px solid #F2C6D8;
        }

        [data-testid="stSidebar"] * {
            color: #5C223A;
        }

        /* Ortalanmış Chatbox genişliği */
        .block-container {
            max-width: 840px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }

        /* Parlak yansımalı, kalın toz pembe başlık */
        .hero-wrap {
            text-align: center;
            margin-bottom: 1.1rem;
        }

        .zekai-title {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(
                110deg,
                #D97A9E 0%,
                #E898B5 28%,
                #FFF0F6 48%,
                #E285A8 68%,
                #C9658B 100%
            );
            background-size: 220% auto;
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0 3px 10px rgba(217, 122, 158, 0.35));
            animation: pinkShine 10s linear infinite;
            margin: 0;
        }

        @keyframes pinkShine {
            0% { background-position: 200% center; }
            100% { background-position: -20% center; }
        }

        .zekai-mic-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 50%;
            background: linear-gradient(135deg, #F5B8CE, #DC7FA3);
            box-shadow: 0 4px 14px rgba(217, 122, 158, 0.42), inset 0 1px 2px rgba(255, 255, 255, 0.7);
            vertical-align: middle;
            margin-right: 6px;
        }

        .zekai-subtitle {
            color: #9C5A75;
            font-size: 0.82rem;
            font-weight: 500;
            margin-top: 0.3rem;
        }

        /* Oval toz pembe küçük metrik kutucukları */
        .metrics-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
            margin: 0.7rem 0 1.15rem 0;
        }

        .metric-pill {
            background: linear-gradient(135deg, #FCE2EC 0%, #F6C8DA 100%);
            border: 1.5px solid #ECAEC6;
            border-radius: 22px;
            padding: 10px 14px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(212, 106, 146, 0.12), inset 0 1px 1px rgba(255, 255, 255, 0.75);
        }

        .metric-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: #964968;
            letter-spacing: 0.02em;
            margin-bottom: 2px;
        }

        .metric-value {
            font-size: 1.08rem;
            font-weight: 800;
            color: #6B2140;
        }

        /* Chatbox ana çerçevesi */
        .chat-container {
            background: rgba(255, 255, 255, 0.72);
            border: 1.5px solid #F5C9DA;
            border-radius: 26px;
            padding: 20px 18px;
            box-shadow: 0 10px 30px rgba(212, 106, 146, 0.10);
            margin-bottom: 1rem;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }

        .msg-row {
            display: flex;
            flex-direction: column;
            max-width: 78%;
        }

        .msg-row.user {
            align-self: flex-end;
            align-items: flex-end;
        }

        .msg-row.assistant {
            align-self: flex-start;
            align-items: flex-start;
        }

        .msg-sender {
            font-size: 0.72rem;
            font-weight: 700;
            color: #9A4E6C;
            margin: 0 10px 4px 10px;
        }

        /* Kullanıcı (Helen) balonu: daha koyu pembe */
        .bubble-user {
            background: linear-gradient(135deg, #D86C95 0%, #BE4A77 100%);
            color: #FFFFFF;
            padding: 12px 16px;
            border-radius: 22px 22px 6px 22px;
            font-size: 0.94rem;
            line-height: 1.55;
            box-shadow: 0 5px 14px rgba(190, 74, 119, 0.28);
            word-wrap: break-word;
        }

        /* Asistan (Zekai) balonu: tok koyu toz pembe */
        .bubble-assistant {
            background: linear-gradient(135deg, #F3BFD3 0%, #E7A2BE 100%);
            color: #4A152B;
            padding: 12px 16px;
            border-radius: 22px 22px 22px 6px;
            font-size: 0.94rem;
            line-height: 1.55;
            box-shadow: 0 5px 14px rgba(212, 106, 146, 0.22);
            word-wrap: break-word;
        }

        .msg-meta {
            font-size: 0.68rem;
            color: #A2607A;
            margin: 4px 10px 0 10px;
        }

        /* Mikrofon ve ses oynatıcı kutusunu pembe oval yap */
        [data-testid="stAudioInput"] {
            background: rgba(255, 245, 249, 0.92);
            border: 1.5px solid #EBAAC2;
            border-radius: 22px;
            padding: 10px 14px;
            box-shadow: 0 4px 14px rgba(212, 106, 146, 0.12);
        }

        [data-testid="stAudioInput"] label {
            color: #7D2D4E !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
        }

        [data-testid="stChatInput"] > div {
            border-radius: 22px !important;
            border: 1.5px solid #EBAAC2 !important;
            background: #FFFFFF !important;
        }

        /* Pembe butonlar */
        button[kind="primary"] {
            background: linear-gradient(135deg, #DC739B 0%, #C24D7A 100%) !important;
            border: none !important;
            border-radius: 18px !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 12px rgba(194, 77, 122, 0.28) !important;
        }

        button[kind="secondary"] {
            background: #FFF0F5 !important;
            border: 1.5px solid #EBAAC2 !important;
            border-radius: 18px !important;
            color: #7D2D4E !important;
            font-weight: 600 !important;
        }

        .empty-state {
            background: linear-gradient(135deg, #FCE6EF 0%, #F9D5E4 100%);
            border: 1.5px dashed #E59BB7;
            border-radius: 24px;
            padding: 28px 24px;
            text-align: center;
            color: #732746;
            font-size: 0.95rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(assistant_name: str) -> None:
    mic_svg = (
        '<span class="zekai-mic-badge">'
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" '
        'stroke="white" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="9" y="2" width="6" height="12" rx="3"></rect>'
        '<path d="M5 10a7 7 0 0 0 14 0"></path>'
        '<line x1="12" y1="19" x2="12" y2="22"></line>'
        '<line x1="8" y1="22" x2="16" y2="22"></line>'
        '</svg></span>'
    )
    safe_name = html.escape(assistant_name)
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div>
                {mic_svg}
                <span class="zekai-title">{safe_name} — Sesli Yapay Zeka Asistanı</span>
            </div>
            <div class="zekai-subtitle">
                STT: Groq Whisper v3 Turbo &nbsp;•&nbsp; LLM: Groq &nbsp;•&nbsp; TTS: Microsoft edge-tts (%100 Ücretsiz)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(metrics: dict) -> None:
    total_sec = (metrics["stt"] + metrics["llm"] + metrics["tts"]) / 1000
    st.markdown(
        f"""
        <div class="metrics-row">
            <div class="metric-pill">
                <div class="metric-label">STT (Whisper)</div>
                <div class="metric-value">{metrics['stt']:.0f} ms</div>
            </div>
            <div class="metric-pill">
                <div class="metric-label">LLM (Groq)</div>
                <div class="metric-value">{metrics['llm']:.0f} ms</div>
            </div>
            <div class="metric-pill">
                <div class="metric-label">TTS (edge-tts)</div>
                <div class="metric-value">{metrics['tts']:.0f} ms</div>
            </div>
            <div class="metric-pill">
                <div class="metric-label">Toplam</div>
                <div class="metric-value">{total_sec:.2f} sn</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chatbox(messages: list[dict], assistant_name: str, user_name: str) -> None:
    blocks = []
    for msg in messages:
        role = msg["role"]
        sender = html.escape(assistant_name if role == "assistant" else user_name)
        safe_text = html.escape(msg["content"]).replace("\n", "<br>")
        bubble_cls = "bubble-assistant" if role == "assistant" else "bubble-user"

        meta_html = ""
        if msg.get("metrics"):
            mm = msg["metrics"]
            meta_html = (
                f'<div class="msg-meta">'
                f'STT {mm["stt"]:.0f} ms · LLM {mm["llm"]:.0f} ms · TTS {mm["tts"]:.0f} ms'
                f'</div>'
            )

        blocks.append(
            f'<div class="msg-row {role}">'
            f'  <div class="msg-sender">{sender}</div>'
            f'  <div class="{bubble_cls}">{safe_text}</div>'
            f'  {meta_html}'
            f'</div>'
        )

    st.markdown(
        f'<div class="chat-container">{"".join(blocks)}</div>',
        unsafe_allow_html=True,
    )


def load_profile() -> tuple[str, str]:
    path = Path("data/context.json")
    if path.exists() and path.stat().st_size > 0:
        try:
            ctx = json.loads(path.read_text(encoding="utf-8"))
            return (
                ctx.get("assistant_name", "Zekai"),
                ctx.get("user_profile", {}).get("name", "Helen"),
            )
        except (json.JSONDecodeError, OSError):
            pass
    return "Zekai", "Helen"


def build_first_message(
    mode: str,
    assistant_name: str,
    user_name: str,
    english_topic: str = "",
    english_level: str = "B1",
    uploaded_filename: str = "",
) -> str:
    if mode == "interview":
        if uploaded_filename:
            return (
                f"Merhaba {user_name}! Ben {assistant_name}, teknik mülakatçınım. "
                f"Yüklediğin {uploaded_filename} projesini inceledim. Sana 5 teknik soru soracağım ve her cevabından sonra kısa geri bildirim vereceğim. "
                f"İlk soruyla başlayalım: Bu projede çözdüğün temel problemi ve seçtiğin mimariyi kısaca özetler misin?"
            )
        return (
            f"Merhaba {user_name}! Ben {assistant_name}, Senior AI Engineer mülakatçınım. "
            f"Sana sırayla 5 teknik soru soracağım ve her cevabından sonra kısa geri bildirim vereceğim. "
            f"Hazırsan ilk soruyla başlayalım: Kısaca kendini ve üzerinde çalıştığın bir yapay zeka projesini anlatır mısın?"
        )

    if mode == "english":
        topic_text = english_topic.strip() or "daily conversation and technology"
        return (
            f"Hi {user_name}! I am {assistant_name}, your English speaking coach. "
            f"Today we will practice {topic_text} at {english_level} level, and then do a quick mini quiz. "
            f"Let's start! Can you tell me in two or three sentences what you already know or want to practice about {topic_text}?"
        )

    return f"Merhaba {user_name}! Ben sesli yapay zeka asistanın {assistant_name}. Sana bugün nasıl yardımcı olabilirim?"


def init_session(
    mode: str,
    voice: str,
    extra_context: str,
    english_topic: str,
    english_level: str,
    uploaded_filename: str,
) -> None:
    assistant_name, user_name = load_profile()

    stt = SpeechToText()
    llm = VoiceLLM(context_path="data/context.json", mode=mode, extra_context=extra_context)
    tts = TextToSpeech(voice=voice)
    logger = TranscriptLogger(mode=mode)

    first_msg = build_first_message(
        mode=mode,
        assistant_name=assistant_name,
        user_name=user_name,
        english_topic=english_topic,
        english_level=english_level,
        uploaded_filename=uploaded_filename,
    )
    if mode in {"interview", "english"}:
        llm.history.append({"role": "assistant", "content": first_msg})

    audio_bytes, tts_ms = tts.synthesize_bytes(first_msg)

    st.session_state.started = True
    st.session_state.mode = mode
    st.session_state.voice = voice
    st.session_state.stt = stt
    st.session_state.llm = llm
    st.session_state.tts = tts
    st.session_state.logger = logger
    st.session_state.messages = [{"role": "assistant", "content": first_msg, "metrics": None}]
    st.session_state.latest_audio = audio_bytes
    st.session_state.autoplay_pending = True
    st.session_state.audio_key = st.session_state.get("audio_key", 0) + 1
    st.session_state.report_md = None
    st.session_state.report_filename = None
    st.session_state.last_metrics = {"stt": 0.0, "llm": 0.0, "tts": tts_ms}


def process_user_input(user_text: str, stt_ms: float) -> None:
    llm: VoiceLLM = st.session_state.llm
    tts: TextToSpeech = st.session_state.tts
    logger: TranscriptLogger = st.session_state.logger

    st.session_state.messages.append({"role": "user", "content": user_text, "metrics": None})

    with st.spinner("Yanıt hazırlanıyor (LLM)..."):
        reply, llm_ms = llm.chat(user_text)

    with st.spinner("Ses sentezleniyor (TTS)..."):
        audio_bytes, tts_ms = tts.synthesize_bytes(reply)

    logger.add_turn(user_text, reply, stt_ms, llm_ms, tts_ms)

    metrics = {"stt": stt_ms, "llm": llm_ms, "tts": tts_ms}
    st.session_state.messages.append({"role": "assistant", "content": reply, "metrics": metrics})
    st.session_state.latest_audio = audio_bytes
    st.session_state.autoplay_pending = True
    st.session_state.last_metrics = metrics
    st.session_state.audio_key += 1


# --- TEMA & BAŞLIK ---
inject_custom_css()
assistant_name, user_name = load_profile()
render_header(assistant_name)

# --- SOL PANEL (SIDEBAR) ---
with st.sidebar:
    st.header("⚙️ Oturum Ayarları")

    selected_mode_label = st.selectbox("Asistan Modu", list(MODES.keys()), index=1)
    selected_mode = MODES[selected_mode_label]

    default_voice_idx = 2 if selected_mode == "english" else 0
    selected_voice_label = st.selectbox("Ses Seçimi", list(VOICES.keys()), index=default_voice_idx)
    selected_voice = VOICES[selected_voice_label]

    extra_context = ""
    english_topic = ""
    english_level = "B1"
    uploaded_filename = ""

    if selected_mode == "interview":
        st.subheader("📄 Proje / CV Yükle")
        uploaded_file = st.file_uploader(
            "Başka bir projenin README, kod veya özet dosyasını yükle",
            type=["md", "txt", "py", "json"],
        )
        if uploaded_file is not None:
            uploaded_filename = uploaded_file.name
            extra_context = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            st.success(f"Yüklendi: {uploaded_filename} ({len(extra_context)} karakter)")

    elif selected_mode == "english":
        st.subheader("📚 İngilizce Çalışma Konusu")
        english_topic = st.text_input(
            "Bugün hangi konuyu çalışıyorsun?",
            value="Present Perfect vs Past Simple",
        )
        english_level = st.selectbox("Seviye (CEFR)", ["A2", "B1", "B2", "C1"], index=1)
        extra_context = (
            f"Today's English study topic: {english_topic}\n"
            f"Student CEFR level: {english_level}"
        )

    if st.button("🚀 Oturumu Başlat / Sıfırla", type="primary", use_container_width=True):
        with st.spinner("Oturum başlatılıyor..."):
            init_session(
                mode=selected_mode,
                voice=selected_voice,
                extra_context=extra_context,
                english_topic=english_topic,
                english_level=english_level,
                uploaded_filename=uploaded_filename,
            )
        st.rerun()

    st.divider()

    if st.session_state.get("started") and st.session_state.logger.has_turns():
        if st.button("📝 Oturumu Bitir ve Rapor Üret", use_container_width=True):
            with st.spinner("LLM değerlendirme raporunu hazırlıyor..."):
                llm: VoiceLLM = st.session_state.llm
                logger: TranscriptLogger = st.session_state.logger
                summary = llm.summarize(logger.format_conversation_text())
                saved_path = logger.save_markdown(summary)
                st.session_state.report_md = saved_path.read_text(encoding="utf-8")
                st.session_state.report_filename = saved_path.name
                st.session_state.autoplay_pending = False
            st.success(f"Kaydedildi: transcripts/{saved_path.name}")

    if st.session_state.get("report_md"):
        st.download_button(
            label="⬇️ Markdown Raporunu İndir (.md)",
            data=st.session_state.report_md,
            file_name=st.session_state.report_filename,
            mime="text/markdown",
            use_container_width=True,
        )

# --- ANA CHATBOX EKRANI ---
if not st.session_state.get("started"):
    st.markdown(
        """
        <div class="empty-state">
            <strong>Hoş geldin! 🌸</strong><br/>
            Sol panelden modunu seç (Genel Asistan, Proje Mülakatı veya İngilizce Pratik),<br/>
            istersen başka bir projenin dosyasını yükle ve <strong>Oturumu Başlat</strong> butonuna bas.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

render_metrics(st.session_state.last_metrics)

# Son asistan sesini çalan kompakt oynatıcı
if st.session_state.get("latest_audio"):
    should_autoplay = st.session_state.get("autoplay_pending", False)
    st.audio(st.session_state.latest_audio, format="audio/mp3", autoplay=should_autoplay)
    st.session_state.autoplay_pending = False

# Sağlı-sollu pembe mesajlaşma balonları
render_chatbox(st.session_state.messages, assistant_name, user_name)

# Rapor önizlemesi
if st.session_state.get("report_md"):
    with st.expander("📄 Oluşturulan Oturum Raporu (Önizleme)", expanded=True):
        st.markdown(st.session_state.report_md)

# Sesli mikrofon girişi + yazılı sohbet girişi
audio_value = st.audio_input(
    "Konuşmak için mikrofona bas, bitince durdur:",
    key=f"mic_{st.session_state.audio_key}",
)

if audio_value is not None:
    stt_lang = "en" if st.session_state.mode == "english" else "tr"
    with st.spinner("Ses yazıya çevriliyor (STT)..."):
        user_text, stt_ms = st.session_state.stt.transcribe_bytes(
            audio_value.getvalue(),
            filename="recording.wav",
            language=stt_lang,
        )
    if user_text:
        process_user_input(user_text, stt_ms)
        st.rerun()
    else:
        st.warning("Ses algılanamadı, tekrar dene.")

typed_text = st.chat_input("Veya buradan yazarak devam et...")
if typed_text:
    process_user_input(typed_text, stt_ms=0.0)
    st.rerun()