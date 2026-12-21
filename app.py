import gc
import html
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. 기존에 적어두신 본인 허깅페이스 모델 주소로 꼭 바꿔 주세요!
MODEL_NAME = "jungbin12/my-nllb-translator"
BASE_MODEL = "facebook/nllb-200-distilled-600M"

# 사이트 이름·설명·포인트 색상 (원하는 대로 수정 가능)
APP_TITLE = "나만의 AI 번역기"
APP_SUBTITLE = "파인튜닝된 NLLB-200 엔진으로 작동하는 한↔영 양방향 번역 서비스"
ACCENT_COLOR = "#2563EB"  # 파랑: #2563EB / 초록: #03C75A / 보라: #7C3AED

# 화면 아래 예시 버튼 문구 (발표·시연에 보여줄 문장으로 자유롭게 교체)
EXAMPLES = [
    ("오늘 인공지능 번역기를 직접 만들어 웹사이트로 배포했어.", "ko_to_en"),
    ("정말 그렇게 생각하는 거야?", "ko_to_en"),
    ("Do you really think so?", "en_to_ko"),
]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

torch.set_num_threads(2)

# 2. 커스텀 CSS (카드형 디자인 & 불필요한 기본 메뉴 숨김)
st.markdown(
    f"""
    <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

    html, body, [class*="css"] {{
        font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, 'Malgun Gothic', sans-serif;
    }}

    .stApp {{
        background: linear-gradient(180deg, #EFF4FF 0%, #F8FAFC 45%, #FFFFFF 100%);
    }}
    #MainMenu, footer, header {{
        visibility: hidden;
    }}
    .block-container {{
        max-width: 980px;
        padding-top: 2.2rem;
        padding-bottom: 3.5rem;
    }}

    /* 상단 타이틀 영역 */
    .hero-wrap {{
        text-align: center;
        margin-bottom: 1.8rem;
    }}
    .hero-badge {{
        display: inline-block;
        background: #E0E7FF;
        color: {ACCENT_COLOR};
        font-size: 0.78rem;
        font-weight: 700;
        padding: 5px 14px;
        border-radius: 999px;
        letter-spacing: 0.03em;
        margin-bottom: 0.65rem;
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }}
    .hero-sub {{
        font-size: 0.98rem;
        color: #64748B;
        margin: 0;
    }}

    /* 언어 표시 배지 */
    .lang-pill {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 11px 16px;
        text-align: center;
        font-size: 1rem;
        font-weight: 700;
        color: #1E293B;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}

    /* 원문 입력창 */
    div[data-testid="stTextArea"] textarea {{
        background: #FFFFFF !important;
        border: 1.5px solid #E2E8F0 !important;
        border-radius: 16px !important;
        padding: 18px !important;
        font-size: 1.05rem !important;
        line-height: 1.65 !important;
        color: #0F172A !important;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }}
    div[data-testid="stTextArea"] textarea:focus {{
        border-color: {ACCENT_COLOR} !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }}

    /* 번역 결과 카드 */
    .result-card {{
        background: #FFFFFF;
        border: 1.5px solid #DBEAFE;
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 220px;
        margin-bottom: 12px;
        font-size: 1.05rem;
        line-height: 1.65;
        color: #0F172A;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.06);
        word-break: break-word;
    }}
    .result-placeholder {{
        color: #94A3B8;
        font-size: 0.98rem;
    }}
    .panel-label {{
        font-size: 0.82rem;
        font-weight: 700;
        color: #64748B;
        margin: 0.4rem 0 0.45rem 4px;
        letter-spacing: 0.02em;
    }}

    /* 일반 버튼 */
    div.stButton > button {{
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease !important;
        border: 1px solid #E2E8F0 !important;
        background: #FFFFFF !important;
        color: #334155 !important;
    }}
    div.stButton > button:hover {{
        border-color: {ACCENT_COLOR} !important;
        color: {ACCENT_COLOR} !important;
        transform: translateY(-1px);
    }}

    /* 메인 번역하기 버튼 */
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="baseButton-primary"],
    div.stButton > button[data-testid="stBaseButton-primary"] {{
        background: {ACCENT_COLOR} !important;
        border-color: {ACCENT_COLOR} !important;
        color: #FFFFFF !important;
        padding: 0.65rem 1.2rem !important;
        font-size: 1rem !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.25) !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[data-testid="baseButton-primary"]:hover,
    div.stButton > button[data-testid="stBaseButton-primary"]:hover {{
        filter: brightness(0.92);
        color: #FFFFFF !important;
    }}

    /* 최근 번역 기록 카드 */
    .history-item {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }}
    .history-meta {{
        font-size: 0.76rem;
        font-weight: 700;
        color: {ACCENT_COLOR};
        margin-bottom: 4px;
    }}
    .history-src {{
        font-size: 0.9rem;
        color: #64748B;
        margin-bottom: 3px;
    }}
    .history-tgt {{
        font-size: 0.98rem;
        color: #0F172A;
        font-weight: 600;
    }}

    .custom-footer {{
        text-align: center;
        color: #94A3B8;
        font-size: 0.8rem;
        margin-top: 2.5rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. AI 엔진 로딩 (토크나이저 버전 충돌 방지 + 캐싱)
@st.cache_resource(show_spinner="AI 번역 엔진을 불러오는 중입니다 (첫 접속 시 1~2분 소요)...")
def load_engine():
    tok_ko = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang="kor_Hang")
    tok_en = AutoTokenizer.from_pretrained(BASE_MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tok_ko, tok_en, model

# 4. 화면 상태 초기화 및 버튼 동작
if "direction" not in st.session_state:
    st.session_state.direction = "ko_to_en"
if "source_text" not in st.session_state:
    st.session_state.source_text = ""
if "translated_text" not in st.session_state:
    st.session_state.translated_text = ""
if "history" not in st.session_state:
    st.session_state.history = []

def swap_direction():
    st.session_state.direction = (
        "en_to_ko" if st.session_state.direction == "ko_to_en" else "ko_to_en"
    )
    old_src = st.session_state.source_text
    old_tgt = st.session_state.translated_text
    if old_tgt:
        st.session_state.source_text = old_tgt
        st.session_state.translated_text = old_src

def clear_all():
    st.session_state.source_text = ""
    st.session_state.translated_text = ""

def load_example(text, direction):
    st.session_state.direction = direction
    st.session_state.source_text = text
    st.session_state.translated_text = ""

# 5. 헤더
st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="hero-badge">CUSTOM NLLB-200 AI</div>
        <h1 class="hero-title">{html.escape(APP_TITLE)}</h1>
        <p class="hero-sub">{html.escape(APP_SUBTITLE)}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. 언어 선택 및 방향 전환 바
is_ko_to_en = st.session_state.direction == "ko_to_en"
src_label = "🇰🇷 한국어" if is_ko_to_en else "🇺🇸 영어"
tgt_label = "🇺🇸 영어" if is_ko_to_en else "🇰🇷 한국어"
dir_badge = "한국어 → 영어" if is_ko_to_en else "영어 → 한국어"

bar_l, bar_mid, bar_r = st.columns([5, 1.3, 5], vertical_alignment="center")
with bar_l:
    st.markdown(f'<div class="lang-pill">{src_label}</div>', unsafe_allow_html=True)
with bar_mid:
    st.button("⇄", on_click=swap_direction, use_container_width=True, help="번역 방향 바꾸기")
with bar_r:
    st.markdown(f'<div class="lang-pill">{tgt_label}</div>', unsafe_allow_html=True)

st.write("")

# 7. 좌우 2단 번역기 영역
col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.markdown('<div class="panel-label">원문 입력</div>', unsafe_allow_html=True)
    st.text_area(
        "원문 입력",
        key="source_text",
        height=220,
        max_chars=500,
        placeholder="번역할 문장을 입력해 주세요.",
        label_visibility="collapsed",
    )
    btn_tr, btn_cl = st.columns([3, 1])
    with btn_tr:
        translate_clicked = st.button("번역하기", type="primary", use_container_width=True)
    with btn_cl:
        st.button("지우기", on_click=clear_all, use_container_width=True)

if translate_clicked:
    src = st.session_state.source_text.strip()
    if not src:
        st.warning("번역할 문장을 먼저 입력해 주세요.")
    else:
        tok_ko, tok_en, model = load_engine()
        if is_ko_to_en:
            tokenizer, tgt_lang = tok_ko, "eng_Latn"
        else:
            tokenizer, tgt_lang = tok_en, "kor_Hang"

        with st.spinner("AI가 문맥을 분석해 번역하는 중입니다..."):
            inputs = tokenizer(
                src,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            target_lang_id = tokenizer.convert_tokens_to_ids(tgt_lang)
            with torch.inference_mode():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=target_lang_id,
                    max_length=128,
                )
            result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            del inputs, generated_tokens
            gc.collect()

        st.session_state.translated_text = result
        st.session_state.history.insert(
            0, {"dir": dir_badge, "src": src, "tgt": result}
        )
        st.session_state.history = st.session_state.history[:5]

with col_right:
    st.markdown('<div class="panel-label">번역 결과</div>', unsafe_allow_html=True)
    if st.session_state.translated_text:
        safe_result = html.escape(st.session_state.translated_text).replace("\n", "<br>")
        st.markdown(
            f'<div class="result-card">{safe_result}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("📋 한 번에 복사하기"):
            st.code(st.session_state.translated_text, language=None)
    else:
        st.markdown(
            '<div class="result-card"><span class="result-placeholder">번역 결과가 여기에 표시됩니다.</span></div>',
            unsafe_allow_html=True,
        )

# 8. 예시 문장 버튼
st.write("")
st.markdown('<div class="panel-label">예시 문장으로 바로 테스트하기</div>', unsafe_allow_html=True)
ex_cols = st.columns(len(EXAMPLES))
for i, (ex_text, ex_dir) in enumerate(EXAMPLES):
    short_label = ex_text if len(ex_text) <= 20 else ex_text[:20] + "…"
    with ex_cols[i]:
        st.button(
            short_label,
            key=f"ex_{i}",
            on_click=load_example,
            args=(ex_text, ex_dir),
            use_container_width=True,
        )

# 9. 최근 번역 기록 (방문자 브라우저 세션 내 최대 5개 유지)
if st.session_state.history:
    st.write("")
    with st.expander(f"🕘 최근 번역 기록 ({len(st.session_state.history)})"):
        for item in st.session_state.history:
            st.markdown(
                f"""
                <div class="history-item">
                    <div class="history-meta">{html.escape(item['dir'])}</div>
                    <div class="history-src">{html.escape(item['src'])}</div>
                    <div class="history-tgt">{html.escape(item['tgt'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.markdown(
    f'<div class="custom-footer">Engine: {html.escape(MODEL_NAME)} · Built with Streamlit</div>',
    unsafe_allow_html=True,
)
