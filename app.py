import gc
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 반드시 본인 허깅페이스 모델 주소로 변경하세요 (토큰 입력 불필요)
MODEL_NAME = "jungbin12/my-nllb-translator"
BASE_MODEL = "facebook/nllb-200-distilled-600M"
st.set_page_config(page_title="나만의 AI 번역기", page_icon="🌐", layout="centered")
torch.set_num_threads(2)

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

st.title("🌐 나만의 NLLB AI 번역기")
st.caption(f"연결된 엔진: `{MODEL_NAME}`")

direction = st.radio(
    "번역 방향",
    ["한국어 → 영어", "영어 → 한국어"],
    horizontal=True,
)

source_text = st.text_area(
    "원문 입력",
    height=150,
    placeholder="번역할 문장을 입력하세요.",
)

if st.button("번역하기", type="primary", use_container_width=True):
    if not source_text.strip():
        st.warning("번역할 문장을 먼저 입력해 주세요.")
    else:
        tok_ko, tok_en, model = load_engine()
        if direction == "한국어 → 영어":
            tokenizer, tgt_lang = tok_ko, "eng_Latn"
        else:
            tokenizer, tgt_lang = tok_en, "kor_Hang"

        with st.spinner("번역 중입니다..."):
            inputs = tokenizer(
                source_text,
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

        st.text_area("번역 결과", value=result, height=150)
