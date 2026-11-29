import os
import re
import io
import json
import time
import base64
import hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
from google import genai
from google.genai import types
import gspread
from oauth2client.service_account import ServiceAccountCredentials
import pandas as pd
from PIL import Image

KST = ZoneInfo("Asia/Seoul")

# icon.png(WebP 포함)가 있으면 이미지 객체로 로드, 없으면 기본 이모지 사용
APP_ICON = "📇"
if os.path.exists("icon.png"):
    try:
        APP_ICON = Image.open("icon.png")
    except Exception:
        pass

st.set_page_config(page_title="스마트 현장 명함집", page_icon=APP_ICON, layout="centered")

# 리런 직후 완료 알림 표시
if "flash_msg" in st.session_state:
    st.toast(st.session_state.pop("flash_msg"), icon="✅")

# 기존 A~K열 순서를 유지하고 L열에 즐겨찾기 추가 (기존 데이터 100% 호환)
EXPECTED_COLS = [
    "등록일", "이름", "직책", "회사명", "휴대폰",
    "회사전화", "이메일", "공종태그", "메모", "사진데이터",
    "현장명", "즐겨찾기"
]
DEFAULT_TAGS = [
    "전기자재", "감리단", "발주처", "설비", "소방",
    "토목", "건축", "통신", "스노우멜팅", "협력업체"
]

@st.cache_resource
def init_gsheet():
    scope = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive"
    ]
    creds_dict = dict(st.secrets["gcp_service_account"])
    creds = ServiceAccountCredentials.from_json_keyfile_dict(creds_dict, scope)
    gclient = gspread.authorize(creds)
    sheet = gclient.open("내_명함집_DB").sheet1
    return sheet

api_key = st.secrets["GEMINI_API_KEY"].strip()
client = genai.Client(api_key=api_key)

@st.cache_data(ttl=3600)
def get_usable_models():
    usable = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            methods = getattr(m, "supported_generation_methods", []) or []
            if (
                "gemini" in name
                and "lite" not in name
                and "embedding" not in name
                and "imagen" not in name
                and "veo" not in name
                and "audio" not in name
                and "tts" not in name
            ):
                if not methods or "generateContent" in methods:
                    usable.append(name)
    except Exception:
        pass
    usable.sort(key=lambda x: (0 if "flash" in x else 1, x))
    return usable

def generate_fast(contents, is_json=False):
    candidates = get_usable_models()
    if not candidates:
        candidates = ["gemini-3.8-flash"]

    errors = []
    for model_name in candidates:
        try:
            cfg = types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json" if is_json else None,
            )
            res = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=cfg
            )
            return res, model_name
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg:
                errors.append(f"[{model_name}] 일일 무료 한도 초과(429)")
            else:
                errors.append(f"[{model_name}] {err_msg[:120]}")

    raise RuntimeError("사용 가능한 모든 모델의 한도가 소진되었거나 실패했습니다:\n" + "\n".join(errors))

def encode_card_thumbnail(image: Image.Image) -> str:
    """명함 이미지를 400px JPEG로 가볍게 압축해 구글 시트 J열 저장용 Base64 문자열로 변환"""
    if image.mode != "RGB":
        image = image.convert("RGB")
    thumb = image.copy()
    thumb.thumbnail((400, 400))

    for q in (75, 60, 45):
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=q, optimize=True)
        b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
        if len(b64_str) <= 45000:
            return b64_str
    return ""

def decode_card_thumbnail(b64_str: str):
    if not b64_str or not str(b64_str).strip():
        return None
    try:
        img_bytes = base64.b64decode(str(b64_str).strip())
        return Image.open(io.BytesIO(img_bytes))
    except Exception:
        return None

def parse_business_card(image: Image.Image):
    if image.mode != "RGB":
        image = image.convert("RGB")

    img_resized = image.copy()
    img_resized.thumbnail((960, 960))
    buf = io.BytesIO()
    img_resized.save(buf, format="JPEG", quality=85)
    img_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    prompt = """
    이 명함 이미지에서 정보를 추출해 반드시 아래 JSON 형식으로만 응답해.
    정보가 없는 항목은 빈 문자열("")로 둬.
    {
        "name": "이름",
        "title": "직책/부서",
        "company": "회사명",
        "mobile": "휴대폰 번호 (010-XXXX-XXXX 형식)",
        "tel": "유선전화/팩스 번호",
        "email": "이메일 주소",
        "tag": "업종이나 취급 품목 추정 (예: 전기자재, 발주처, 감리단, 설비, 토목, 소방, 스노우멜팅 등)"
    }
    """
    response, used_model = generate_fast(contents=[img_part, prompt], is_json=True)
    return json.loads(response.text), used_model

def parse_contact_text(raw_text: str):
    prompt = f"""
    아래 카카오톡이나 문자로 전달받은 연락처 텍스트에서 정보를 추출해 반드시 아래 JSON 형식으로만 응답해.
    정보가 없는 항목은 빈 문자열("")로 둬.
    {{
        "name": "이름",
        "title": "직책/부서",
        "company": "회사명",
        "mobile": "휴대폰 번호 (010-XXXX-XXXX 형식)",
        "tel": "유선전화/팩스 번호",
        "email": "이메일 주소",
        "site": "언급된 공사 현장명 또는 프로젝트명 (없으면 빈 문자열)",
        "tag": "업종이나 취급 품목 추정 (예: 전기자재, 발주처, 감리단, 설비, 토목, 소방, 스노우멜팅 등)",
        "memo": "연락처 외에 텍스트에 포함된 용건, 취급 품목 등 참고 메모"
    }}

    [전달받은 텍스트]
    {raw_text}
    """
    response, used_model = generate_fast(contents=prompt, is_json=True)
    return json.loads(response.text), used_model

@st.cache_data(ttl=60)
def load_cards():
    sheet = init_gsheet()
    all_values = sheet.get_all_values()
    if len(all_values) <= 1:
        return pd.DataFrame(columns=EXPECTED_COLS)

    rows = []
    for row_vals in all_values[1:]:
        padded = (row_vals + [""] * len(EXPECTED_COLS))[:len(EXPECTED_COLS)]
        rows.append(padded)

    df = pd.DataFrame(rows, columns=EXPECTED_COLS)
    df["_sheet_row"] = range(2, len(df) + 2)
    return df

def is_favorite_val(val) -> bool:
    return str(val or "").strip().upper() in ("Y", "TRUE", "1", "⭐", "O")

def toggle_favorite(sheet_row: int, new_state: bool):
    sheet = init_gsheet()
    sheet.update(range_name=f"L{sheet_row}", values=[["Y" if new_state else ""]])
    load_cards.clear()

def get_all_tags(df: pd.DataFrame, include_defaults: bool = True) -> list:
    tag_set = set(DEFAULT_TAGS) if include_defaults else set()
    if not df.empty and "공종태그" in df.columns:
        for raw_tag in df["공종태그"].dropna().astype(str):
            for t in raw_tag.split(","):
                t_clean = t.strip()
                if t_clean:
                    tag_set.add(t_clean)
    return sorted(tag_set)

def get_all_sites(df: pd.DataFrame) -> list:
    site_set = set()
    if not df.empty and "현장명" in df.columns:
        for s in df["현장명"].dropna().astype(str):
            s_clean = s.strip()
            if s_clean:
                site_set.add(s_clean)
    return sorted(site_set)

def normalize_phone(phone_str: str) -> str:
    return re.sub(r"\D", "", str(phone_str or ""))

def find_duplicates(df: pd.DataFrame, name: str, mobile: str):
    if df.empty:
        return []
    clean_name = str(name or "").strip()
    clean_mobile = normalize_phone(mobile)
    matches = []

    for _, r in df.iterrows():
        ex_name = str(r.get("이름", "")).strip()
        ex_mobile = normalize_phone(r.get("휴대폰", ""))
        reasons = []
        if clean_mobile and ex_mobile and clean_mobile == ex_mobile:
            reasons.append("동일 휴대폰 번호")
        if clean_name and ex_name and clean_name == ex_name:
            reasons.append("동일 이름")
        if reasons:
            matches.append({
                "reason": " + ".join(reasons),
                "name": ex_name,
                "title": str(r.get("직책", "")).strip(),
                "company": str(r.get("회사명", "")).strip(),
                "mobile": str(r.get("휴대폰", "")).strip(),
                "tag": str(r.get("공종태그", "")).strip(),
                "site": str(r.get("현장명", "")).strip(),
            })
    return matches

def render_card(row: pd.Series, key_prefix: str):
    """즐겨찾기 탭과 전체 조회 탭에서 공통으로 사용하는 명함 카드 UI"""
    sheet_row = int(row["_sheet_row"])
    is_fav = is_favorite_val(row.get("즐겨찾기", ""))

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"### {row.get('이름', '')} `{row.get('직책', '')}`")

        meta_parts = [f"**{row.get('회사명', '')}**"]
        if str(row.get("현장명", "")).strip():
            meta_parts.append(f"🏗️ `{row.get('현장명', '').strip()}`")
        if str(row.get("공종태그", "")).strip():
            meta_parts.append(f"🏷️ `{row.get('공종태그', '').strip()}`")
        c1.markdown(" | ".join(meta_parts))

        if row.get("메모"):
            c1.caption(f"📝 {row.get('메모')}")
        if row.get("회사전화"):
            c1.caption(f"☎️ 유선: {row.get('회사전화')}")

        # 우측 상단 즐겨찾기 별표 토글 버튼
        star_label = "⭐" if is_fav else "☆"
        star_help = "즐겨찾기 해제" if is_fav else "즐겨찾기에 추가"
        if c2.button(star_label, key=f"{key_prefix}_fav_{sheet_row}", help=star_help, use_container_width=True):
            toggle_favorite(sheet_row, not is_fav)
            action = "추가" if not is_fav else "해제"
            st.session_state["flash_msg"] = f"{row.get('이름', '')}님 즐겨찾기 {action}"
            st.rerun()

        phone_clean = normalize_phone(row.get("휴대폰", ""))
        if phone_clean:
            c2.link_button("📞 전화", f"tel:{phone_clean}", use_container_width=True)
            c2.link_button("💬 문자", f"sms:{phone_clean}", use_container_width=True)
        if row.get("이메일"):
            c2.caption(f"✉️ {row.get('이메일')}")

        # J열에 저장된 명함 원본 사진 보기
        card_img = decode_card_thumbnail(row.get("사진데이터", ""))
        if card_img is not None:
            with st.expander("🖼️ 명함 원본 보기"):
                st.image(card_img, use_container_width=True)

        with st.expander("✏️ 수정 / 🗑️ 삭제"):
            with st.form(key=f"{key_prefix}_edit_form_{sheet_row}"):
                ec1, ec2 = st.columns(2)
                e_name = ec1.text_input("이름 *", value=str(row.get("이름", "")))
                e_title = ec2.text_input("직책/부서", value=str(row.get("직책", "")))

                ec_comp, ec_site = st.columns(2)
                e_company = ec_comp.text_input("회사명", value=str(row.get("회사명", "")))
                e_site = ec_site.text_input("🏗️ 현장명", value=str(row.get("현장명", "")))

                ec3, ec4 = st.columns(2)
                e_mobile = ec3.text_input("휴대폰", value=str(row.get("휴대폰", "")))
                e_tel = ec4.text_input("유선전화", value=str(row.get("회사전화", "")))

                e_email = st.text_input("이메일", value=str(row.get("이메일", "")))
                e_tag = st.text_input("공종/분류 태그", value=str(row.get("공종태그", "")))
                e_memo = st.text_area("현장 미팅 메모", value=str(row.get("메모", "")))

                update_btn = st.form_submit_button("💾 수정 내용 저장", type="primary", use_container_width=True)
                if update_btn:
                    if not e_name.strip():
                        st.warning("이름은 비워둘 수 없습니다.")
                    else:
                        sheet = init_gsheet()
                        sheet.batch_update([
                            {
                                "range": f"B{sheet_row}:I{sheet_row}",
                                "values": [[
                                    e_name.strip(), e_title.strip(), e_company.strip(),
                                    e_mobile.strip(), e_tel.strip(), e_email.strip(),
                                    e_tag.strip(), e_memo.strip()
                                ]]
                            },
                            {
                                "range": f"K{sheet_row}",
                                "values": [[e_site.strip()]]
                            }
                        ])
                        load_cards.clear()
                        st.session_state["flash_msg"] = f"{e_name.strip()}님의 정보가 수정되었습니다."
                        st.rerun()

            dc1, dc2 = st.columns([2, 1])
            confirm_del = dc1.checkbox("이 명함을 영구 삭제합니다", key=f"{key_prefix}_confirm_del_{sheet_row}")
            if dc2.button("🗑️ 삭제", key=f"{key_prefix}_del_btn_{sheet_row}", use_container_width=True, disabled=not confirm_del):
                sheet = init_gsheet()
                sheet.delete_rows(sheet_row)
                load_cards.clear()
                st.session_state["flash_msg"] = f"{row.get('이름', '')}님의 명함이 삭제되었습니다."
                st.rerun()

# 상단 타이틀
if isinstance(APP_ICON, Image.Image):
    h_col1, h_col2 = st.columns([1, 7])
    h_col1.image(APP_ICON, width=52)
    h_col2.title("나만의 스마트 명함집")
else:
    st.title("📇 나만의 스마트 명함집")

tab1, tab2, tab3, tab4 = st.tabs(["📸 명함 등록", "⭐ 즐겨찾기", "🔍 명함 검색 & 조회", "🤖 AI 비서 찾기"])

# --- 탭 1: 명함 등록 ---
with tab1:
    st.subheader("새 명함 등록")
    input_method = st.radio(
        "입력 방식 선택",
        ["앨범에서 사진 업로드", "카메라로 직접 촬영", "✍️ 사진 없이 직접 입력"],
        horizontal=True
    )

    is_manual_mode = (input_method == "✍️ 사진 없이 직접 입력")
    uploaded_file = None

    if is_manual_mode:
        with st.container(border=True):
            raw_contact_text = st.text_area(
                "📋 카톡·문자 연락처 붙여넣기 (선택사항)",
                placeholder="예: 홍길동 과장 / (주)한국전기 / 010-1234-5678 / OO지구 도로열선 현장 F-CV 케이블 견적",
                height=95
            )
            if st.button("✨ 텍스트에서 정보 자동 추출하기", use_container_width=True):
                if not raw_contact_text.strip():
                    st.warning("붙여넣은 연락처 텍스트가 없습니다.")
                else:
                    with st.spinner("텍스트에서 이름·회사·연락처를 분류하고 있습니다..."):
                        try:
                            t0 = time.time()
                            parsed_txt, used_model = parse_contact_text(raw_contact_text.strip())
                            elapsed = time.time() - t0
                            st.session_state["manual_parsed_card"] = parsed_txt
                            st.session_state["manual_parse_cnt"] = st.session_state.get("manual_parse_cnt", 0) + 1
                            st.success(f"자동 분류 완료! ({elapsed:.1f}초 소요 / {used_model})")
                        except Exception as e:
                            st.error(str(e))
    else:
        if input_method == "앨범에서 사진 업로드":
            uploaded_file = st.file_uploader("명함 사진을 선택하세요", type=["jpg", "jpeg", "png"])
        else:
            uploaded_file = st.camera_input("명함을 프레임에 맞춰 촬영하세요")

        if uploaded_file is not None:
            file_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
            if st.session_state.get("last_uploaded_hash") != file_hash:
                st.session_state["last_uploaded_hash"] = file_hash
                st.session_state.pop("parsed_card", None)
                st.session_state.pop("card_thumb_b64", None)

            img = Image.open(uploaded_file)
            st.image(img, caption="업로드된 명함", use_container_width=True)

            if st.button("✨ AI로 명함 정보 추출하기", type="primary", use_container_width=True):
                with st.spinner("명함 텍스트를 빠르게 읽고 있습니다..."):
                    try:
                        t0 = time.time()
                        parsed, used_model = parse_business_card(img)
                        elapsed = time.time() - t0
                        st.session_state["parsed_card"] = parsed
                        st.session_state["card_thumb_b64"] = encode_card_thumbnail(img)
                        st.session_state["photo_parse_cnt"] = st.session_state.get("photo_parse_cnt", 0) + 1
                        st.success(f"인식 완료! ({elapsed:.1f}초 소요 / {used_model})")
                    except Exception as e:
                        st.error(str(e))
        else:
            st.session_state.pop("last_uploaded_hash", None)
            st.session_state.pop("parsed_card", None)
            st.session_state.pop("card_thumb_b64", None)

    show_form = is_manual_mode or ("parsed_card" in st.session_state)

    if show_form:
        if is_manual_mode:
            data = st.session_state.get("manual_parsed_card", {})
        else:
            data = st.session_state.get("parsed_card", {})

        existing_df = load_cards()

        # AI 추출 데이터가 있을 때 사전 중복 감지 안내
        if data:
            pre_dups = find_duplicates(existing_df, data.get("name", ""), data.get("mobile", ""))
            if pre_dups:
                dup_lines = [
                    f"- **[{d['reason']}]** {d['name']} {d['title']} ({d['company']} / {d['mobile']}"
                    + (f" / {d['site']}" if d["site"] else "") + ")"
                    for d in pre_dups
                ]
                st.warning("⚠️ 이미 명함집에 유사한 연락처 또는 이름이 등록되어 있습니다:\n" + "\n".join(dup_lines))

        available_tags = get_all_tags(existing_df, include_defaults=True)
        ai_tags_raw = [t.strip() for t in str(data.get("tag", "")).split(",") if t.strip()]
        preselected_tags = [t for t in ai_tags_raw if t in available_tags]
        extra_ai_tags = ", ".join([t for t in ai_tags_raw if t not in available_tags])

        existing_sites = get_all_sites(existing_df)
        ai_site = str(data.get("site", "")).strip()

        manual_cnt = st.session_state.get("manual_parse_cnt", 0)
        photo_cnt = st.session_state.get("photo_parse_cnt", 0)
        form_key = f"save_manual_card_form_{manual_cnt}" if is_manual_mode else f"save_card_form_{photo_cnt}"

        with st.form(form_key, clear_on_submit=False):
            col1, col2 = st.columns(2)
            name = col1.text_input("이름 *", value=data.get("name", ""), placeholder="예: 홍길동")
            title = col2.text_input("직책/부서", value=data.get("title", ""), placeholder="예: 공무과장 / 현장소장")

            c_col1, c_col2 = st.columns(2)
            company = c_col1.text_input("회사명", value=data.get("company", ""), placeholder="예: (주)한국전기")
            site_name = c_col2.text_input(
                "🏗️ 현장명 (신규 입력)",
                value=ai_site,
                placeholder="예: OO지구 전기공사"
            )

            selected_existing_site = "(직접 입력한 현장명 사용)"
            if existing_sites:
                selected_existing_site = st.selectbox(
                    "🏗️ 기존 등록 현장명에서 빠른 선택 (선택 시 위 입력칸 대신 적용)",
                    options=["(직접 입력한 현장명 사용)"] + existing_sites
                )

            col3, col4 = st.columns(2)
            mobile = col3.text_input("휴대폰", value=data.get("mobile", ""), placeholder="010-0000-0000")
            tel = col4.text_input("유선전화", value=data.get("tel", ""), placeholder="02-0000-0000")

            email = st.text_input("이메일", value=data.get("email", ""), placeholder="example@company.co.kr")

            t_col1, t_col2 = st.columns([3, 2])
            selected_tags = t_col1.multiselect(
                "🏷️ 공종/분류 태그 선택 (복수 선택 가능)",
                options=available_tags,
                default=preselected_tags,
                placeholder="자주 쓰는 공종을 선택하세요"
            )
            custom_tag_input = t_col2.text_input(
                "새 공종태그 추가 입력",
                value=extra_ai_tags,
                placeholder="예: 수배전반, 조명"
            )

            memo = st.text_area(
                "현장 미팅 메모 / 취급 품목",
                value=data.get("memo", ""),
                placeholder="예: F-CV 케이블 및 ELP관 단가 문의"
            )

            opt_col1, opt_col2 = st.columns(2)
            add_to_fav = opt_col1.checkbox("⭐ 즐겨찾기에 바로 추가")
            allow_duplicate = opt_col2.checkbox("중복 확인 완료 (동명이인/새로 저장 허용)")

            btn_label = "💾 구글 시트에 영구 저장" if is_manual_mode else "💾 구글 시트에 영구 저장 (사진 포함)"
            submitted = st.form_submit_button(btn_label, type="primary", use_container_width=True)
            if submitted:
                if not name.strip():
                    st.warning("이름은 필수 입력 항목입니다.")
                else:
                    dups = find_duplicates(existing_df, name, mobile)
                    if dups and not allow_duplicate:
                        dup_details = "\n".join([
                            f"- **[{d['reason']}]** {d['name']} {d['title']} | {d['company']} | {d['mobile']} (`{d['tag']}`)"
                            for d in dups
                        ])
                        st.error(
                            "🚨 **중복된 명함이 발견되어 저장이 보류되었습니다!**\n\n"
                            f"{dup_details}\n\n"
                            "기존 정보를 수정하려면 **'🔍 명함 검색 & 조회'** 탭을 이용하시고, "
                            "새로 추가해야 한다면 위 **'중복 확인 완료'** 체크박스를 선택한 뒤 다시 저장해 주세요."
                        )
                    else:
                        merged_tags = list(selected_tags)
                        for ct in custom_tag_input.split(","):
                            ct_clean = ct.strip()
                            if ct_clean and ct_clean not in merged_tags:
                                merged_tags.append(ct_clean)
                        final_tag_str = ", ".join(merged_tags)

                        final_site = (
                            selected_existing_site
                            if selected_existing_site != "(직접 입력한 현장명 사용)"
                            else site_name.strip()
                        )

                        if is_manual_mode:
                            thumb_b64 = ""
                        else:
                            thumb_b64 = st.session_state.get("card_thumb_b64", "")
                            if not thumb_b64 and uploaded_file is not None:
                                thumb_b64 = encode_card_thumbnail(Image.open(uploaded_file))

                        sheet = init_gsheet()
                        today = datetime.now(KST).strftime("%Y-%m-%d")
                        row = [
                            today,
                            name.strip(),
                            title.strip(),
                            company.strip(),
                            mobile.strip(),
                            tel.strip(),
                            email.strip(),
                            final_tag_str,
                            memo.strip(),
                            thumb_b64,
                            final_site,
                            "Y" if add_to_fav else ""
                        ]
                        sheet.append_row(row)
                        load_cards.clear()
                        st.session_state.pop("parsed_card", None)
                        st.session_state.pop("manual_parsed_card", None)
                        st.session_state.pop("card_thumb_b64", None)
                        if is_manual_mode:
                            st.session_state["manual_parse_cnt"] = manual_cnt + 1
                        else:
                            st.session_state["photo_parse_cnt"] = photo_cnt + 1
                        st.session_state["flash_msg"] = f"{name.strip()}님의 연락처가 저장되었습니다!"
                        st.rerun()

# --- 탭 2: 즐겨찾기 ---
with tab2:
    df = load_cards()
    if df.empty:
        st.info("아직 저장된 명함이 없습니다.")
    else:
        fav_df = df[df["즐겨찾기"].apply(is_favorite_val)]
        if fav_df.empty:
            st.info("⭐ 즐겨찾기한 명함이 없습니다. '🔍 명함 검색 & 조회' 탭에서 명함 우측 상단의 ☆ 버튼을 눌러 추가해 보세요.")
        else:
            st.caption(f"⭐ 즐겨찾기 등록 인원: 총 {len(fav_df)}명")
            for _, row in fav_df.iloc[::-1].iterrows():
                render_card(row, key_prefix="fav_tab")

# --- 탭 3: 명함 검색 & 조회 ---
with tab3:
    df = load_cards()
    if df.empty:
        st.info("아직 저장된 명함이 없습니다. '명함 등록' 탭에서 첫 명함을 추가해보세요.")
    else:
        registered_tags = get_all_tags(df, include_defaults=False)
        tag_options = ["전체 공종"] + registered_tags

        registered_sites = get_all_sites(df)
        site_options = ["전체 현장"] + registered_sites

        search_q = st.text_input("빠른 키워드 검색", placeholder="이름, 회사, 현장명, 메모 등...")
        f_col1, f_col2 = st.columns(2)
        selected_site = f_col1.selectbox("🏗️ 현장별 필터", site_options)
        selected_tag = f_col2.selectbox("🏷️ 공종별 필터", tag_options)

        filtered_df = df.copy()
        if selected_site != "전체 현장":
            filtered_df = filtered_df[
                filtered_df["현장명"].astype(str).str.strip() == selected_site
            ]

        if selected_tag != "전체 공종":
            filtered_df = filtered_df[
                filtered_df["공종태그"].astype(str).apply(
                    lambda x: selected_tag in [t.strip() for t in x.split(",")]
                )
            ]

        if search_q:
            search_cols = [c for c in filtered_df.columns if c not in ("_sheet_row", "사진데이터", "즐겨찾기")]
            mask = filtered_df[search_cols].astype(str).apply(
                lambda x: x.str.contains(search_q, case=False, na=False)
            ).any(axis=1)
            filtered_df = filtered_df[mask]

        active_filters = []
        if selected_site != "전체 현장":
            active_filters.append(f"현장: {selected_site}")
        if selected_tag != "전체 공종":
            active_filters.append(f"공종: {selected_tag}")
        filter_suffix = f" ({', '.join(active_filters)})" if active_filters else ""
        st.caption(f"총 {len(filtered_df)}명의 명함{filter_suffix}")

        for _, row in filtered_df.iloc[::-1].iterrows():
            render_card(row, key_prefix="all_tab")

        export_df = filtered_df.drop(columns=["_sheet_row", "사진데이터"], errors="ignore")
        csv = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 현재 목록 엑셀(CSV) 다운로드", data=csv, file_name="내_명함집_백업.csv", mime="text/csv")

# --- 탭 4: AI 자연어 비서 ---
with tab4:
    st.subheader("자연어로 명함 찾기")
    st.caption("예: 'OO현장 감리단 연락처 알려줘', '스노우멜팅 히팅케이블 견적 받았던 곳 쭉 뽑아줘'")
    ai_query = st.text_input("무엇을 찾아드릴까요?")

    if st.button("🔎 AI에게 물어보기", type="primary") and ai_query:
        df = load_cards()
        if df.empty:
            st.warning("저장된 명함 데이터가 없습니다.")
        else:
            with st.spinner("명함첩을 뒤져보는 중..."):
                try:
                    clean_df = df.drop(columns=["_sheet_row", "사진데이터"], errors="ignore")
                    cards_json = clean_df.to_json(orient="records", force_ascii=False)
                    prompt = f"""
                    아래는 사용자의 명함 데이터베이스(JSON)입니다.
                    사용자의 질문에 가장 적합한 명함을 찾아 이름, 직책, 회사, 현장명, 연락처, 관련 메모를 깔끔하게 정리해서 답변해줘.

                    [명함 데이터]
                    {cards_json}

                    [사용자 질문]
                    {ai_query}
                    """
                    res, used_model = generate_fast(contents=prompt, is_json=False)
                    st.session_state["ai_search_result"] = (res.text, used_model)
                except Exception as e:
                    st.error(f"AI 검색 중 오류가 발생했습니다: {e}")

    if "ai_search_result" in st.session_state:
        ans_text, ans_model = st.session_state["ai_search_result"]
        st.caption(f"사용 모델: `{ans_model}`")
        st.markdown(ans_text)
