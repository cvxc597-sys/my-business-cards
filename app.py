import streamlit as st
from google import genai
from google.genai import types
import gspread
from oauth2client.service_account import ServiceAccountCredentials
import pandas as pd
from PIL import Image
import json
from datetime import datetime

st.set_page_config(page_title="스마트 현장 명함집", page_icon="📇", layout="centered")

@st.cache_resource
def init_gsheet():
    scope = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive"
    ]
    creds_dict = dict(st.secrets["gcp_service_account"])
    creds = ServiceAccountCredentials.from_json_keyfile_dict(creds_dict, scope)
    client = gspread.authorize(creds)
    sheet = client.open("내_명함집_DB").sheet1
    return sheet

api_key = st.secrets["GEMINI_API_KEY"].strip()
client = genai.Client(api_key=api_key)

# 멀티 폴백 + 사용 가능 모델 자동 탐색 생성 함수 (lite 모델 제외)
def generate_safe(contents, config=None):
    preferred_models = [
        "gemini-3.8-flash",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-2.5-pro"
    ]
    errors = []

    for model_name in preferred_models:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config
            )
        except Exception as e:
            errors.append(f"[{model_name}] {str(e)}")

    # 기본 목록이 모두 실패할 경우 현재 API 키에서 사용 가능한 비-lite 모델 자동 탐색
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and "lite" not in name and name not in preferred_models:
                try:
                    return client.models.generate_content(
                        model=name,
                        contents=contents,
                        config=config
                    )
                except Exception as e:
                    errors.append(f"[{name}] {str(e)}")
    except Exception as e:
        errors.append(f"[모델목록조회실패] {str(e)}")

    raise RuntimeError("모든 모델 호출 실패:\n" + "\n".join(errors))

def parse_business_card(image: Image.Image):
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    prompt = """
    이 명함 이미지에서 정보를 추출해 반드시 아래 JSON 형식으로만 응답해. 마크다운 코드블록(```json) 없이 순수 JSON 텍스트만 출력해.
    정보가 없는 항목은 빈 문자열("")로 둬.
    {
        "name": "이름",
        "title": "직책/부서",
        "company": "회사명",
        "mobile": "휴대폰 번호 (010-XXXX-XXXX 형식)",
        "tel": "유선전화/팩스 번호",
        "email": "이메일 주소",
        "tag": "업종이나 취급 품목 추정 (예: 전기자재, 발주처, 감리단, 설비, 토목 등)"
    }
    """
    response = generate_safe(
        contents=[image, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1
        )
    )
    return json.loads(response.text)

@st.cache_data(ttl=60)
def load_cards():
    sheet = init_gsheet()
    records = sheet.get_all_records()
    return pd.DataFrame(records)

st.title("📇 나만의 스마트 명함집")

tab1, tab2, tab3 = st.tabs(["📸 명함 등록", "🔍 명함 검색 & 조회", "🤖 AI 비서 찾기"])

with tab1:
    st.subheader("새 명함 스캔 및 저장")
    input_method = st.radio("입력 방식 선택", ["앨범에서 사진 업로드", "카메라로 직접 촬영"], horizontal=True)
    
    uploaded_file = None
    if input_method == "앨범에서 사진 업로드":
        uploaded_file = st.file_uploader("명함 사진을 선택하세요", type=["jpg", "jpeg", "png"])
    else:
        uploaded_file = st.camera_input("명함을 프레임에 맞춰 촬영하세요")

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="업로드된 명함", use_container_width=True)
        
        if st.button("✨ AI로 명함 정보 추출하기", type="primary", use_container_width=True):
            with st.spinner("제미나이가 명함을 읽고 있습니다..."):
                try:
                    parsed = parse_business_card(img)
                    st.session_state["parsed_card"] = parsed
                    st.success("인식 완료! 아래 내용을 확인하고 저장하세요.")
                except Exception as e:
                    st.error(str(e))

    if "parsed_card" in st.session_state:
        data = st.session_state["parsed_card"]
        with st.form("save_card_form"):
            col1, col2 = st.columns(2)
            name = col1.text_input("이름 *", value=data.get("name", ""))
            title = col2.text_input("직책/부서", value=data.get("title", ""))
            company = st.text_input("회사명", value=data.get("company", ""))
            
            col3, col4 = st.columns(2)
            mobile = col3.text_input("휴대폰", value=data.get("mobile", ""))
            tel = col4.text_input("유선전화", value=data.get("tel", ""))
            
            email = st.text_input("이메일", value=data.get("email", ""))
            tag = st.text_input("공종/분류 태그 (예: 전기자재, 감리단, 소방, 스노우멜팅)", value=data.get("tag", ""))
            memo = st.text_area("현장 미팅 메모 / 취급 품목", placeholder="예: 26년 11월 현장 미팅, 난연전선 및 ELP관 단가 문의")
            
            submitted = st.form_submit_button("💾 구글 시트에 영구 저장", type="primary", use_container_width=True)
            if submitted:
                if not name:
                    st.warning("이름은 필수 입력 항목입니다.")
                else:
                    sheet = init_gsheet()
                    today = datetime.now().strftime("%Y-%m-%d")
                    row = [today, name, title, company, mobile, tel, email, tag, memo]
                    sheet.append_row(row)
                    st.cache_data.clear()
                    del st.session_state["parsed_card"]
                    st.success(f"**{name}**님의 명함이 저장되었습니다!")
                    st.rerun()

with tab2:
    df = load_cards()
    if df.empty:
        st.info("아직 저장된 명함이 없습니다. '명함 등록' 탭에서 첫 명함을 추가해보세요.")
    else:
        search_q = st.text_input("빠른 키워드 검색 (이름, 회사, 태그, 메모 등)", placeholder="예: 전기, 김부장, 케이블...")
        if search_q:
            mask = df.astype(str).apply(lambda x: x.str.contains(search_q, case=False, na=False)).any(axis=1)
            filtered_df = df[mask]
        else:
            filtered_df = df

        st.caption(f"총 {len(filtered_df)}명의 명함")
        
        for idx, row in filtered_df.iloc[::-1].iterrows():
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {row['이름']} `{row['직책']}`")
                c1.markdown(f"**{row['회사명']}** | 🏷️ `{row['공종태그']}`")
                if row['메모']:
                    c1.caption(f"📝 {row['메모']}")
                
                phone_clean = str(row['휴대폰']).replace("-", "").strip()
                if phone_clean:
                    c2.link_button("📞 전화", f"tel:{phone_clean}", use_container_width=True)
                if row['이메일']:
                    c2.caption(f"✉️ {row['이메일']}")

        csv = filtered_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 전체 명함 엑셀(CSV) 다운로드", data=csv, file_name="내_명함집_백업.csv", mime="text/csv")

with tab3:
    st.subheader("자연어로 명함 찾기")
    st.caption("예: '스노우멜팅 히팅케이블 견적 받았던 곳 연락처 알려줘', '감리단 소속 사람들 쭉 뽑아줘'")
    ai_query = st.text_input("무엇을 찾아드릴까요?")
    
    if st.button("🔎 AI에게 물어보기", type="primary") and ai_query:
        df = load_cards()
        if df.empty:
            st.warning("저장된 명함 데이터가 없습니다.")
        else:
            with st.spinner("명함첩을 뒤져보는 중..."):
                cards_json = df.to_json(orient="records", force_ascii=False)
                prompt = f"""
                아래는 사용자의 명함 데이터베이스(JSON)입니다.
                사용자의 질문에 가장 적합한 명함을 찾아 이름, 직책, 회사, 연락처, 관련 메모를 깔끔하게 정리해서 답변해줘.
                
                [명함 데이터]
                {cards_json}
                
                [사용자 질문]
                {ai_query}
                """
                res = generate_safe(contents=prompt)
                st.markdown(res.text)
