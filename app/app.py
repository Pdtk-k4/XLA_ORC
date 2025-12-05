import streamlit as st
import sys, os
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# Ensure project root is in path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocess import preprocess_image
from src.preprocess_detailed import preprocess_image_detailed
from src.ocr_extract import parse_info
from src.predict import load_model_and_predict


# ------------------ AGE CALC ------------------
def calculate_age(birthday_str):
    """birthday_str dạng dd/mm/yyyy → trả về tuổi"""
    try:
        dob = datetime.strptime(birthday_str, "%d/%m/%Y")
        today = datetime.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return age
    except:
        return None


# ------------------ UI SETTINGS ------------------
st.set_page_config(page_title="Dự đoán Bảo Hiểm AI", page_icon="🏥", layout="wide")
st.markdown("""
<style>
body {background: #eef2f7;}
.round-box {background: white; padding: 18px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08);}
.stButton>button {width:100%; background:#1a73e8; color:white; height:3rem; font-weight:bold; border-radius:8px;}
</style>
""", unsafe_allow_html=True)


# SessionState defaults
for k, v in {
    "ocr_name": "", "ocr_birthday": "", "ocr_gender": "", "ocr_id": "",
    "ocr_hometown": "",
    "ocr_age": None,
    "prediction_result": None, "prediction_prob": None
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


st.title("Dự đoán khả năng mua bảo hiểm - Naïve Bayes + OCR")
st.markdown("---")


col1, col2, col3 = st.columns([1.1, 1.2, 1])


# ===========================================================
#                     COLUMN 1: OCR
# ===========================================================
with col1:
    st.subheader("TẢI ẢNH & OCR")
    st.markdown('<div class="round-box">', unsafe_allow_html=True)

    uploaded = st.file_uploader("Tải ảnh CCCD/CMND", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded)

        # Fix RGBA
        if img.mode == "RGBA":
            img = img.convert("RGB")

        st.image(img, use_container_width=True, caption="Ảnh tải lên")

        temp_path = str(project_root / "temp_cccd.jpg")
        img.save(temp_path)

        if st.button("Thực hiện OCR"):
            with st.spinner("Đang OCR..."):
                try:
                    processed = preprocess_image(temp_path)

                    # Parse OCR
                    name, birthday, gender, id_num, hometown = parse_info(processed)

                    st.session_state["ocr_name"] = name
                    st.session_state["ocr_birthday"] = birthday
                    st.session_state["ocr_gender"] = gender
                    st.session_state["ocr_id"] = id_num
                    st.session_state["ocr_hometown"] = hometown

                    # Auto calculate age
                    if birthday:
                        st.session_state["ocr_age"] = calculate_age(birthday)
                    else:
                        st.session_state["ocr_age"] = None

                    st.success("OCR thành công!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Lỗi OCR: {e}")

    else:
        st.info("Vui lòng tải ảnh CCCD/CMND.")

    # OCR Results
    st.markdown("Kết quả OCR:")
    st.text_input("Họ tên:", value=st.session_state["ocr_name"], disabled=True)
    st.text_input("Số CCCD:", value=st.session_state["ocr_id"], disabled=True)
    st.text_input("Giới tính:", value=st.session_state["ocr_gender"], disabled=True)
    st.text_input("Ngày sinh:", value=st.session_state["ocr_birthday"], disabled=True)
    st.text_input("Tuổi (tự tính):", value=str(st.session_state.get("ocr_age") or ""), disabled=True)
    st.text_input("Quê quán:", value=st.session_state.get("ocr_hometown", ""), disabled=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Hiển thị các bước xử lý ảnh
    if uploaded and st.session_state.get("ocr_id"):
        with st.expander("📊 Xem chi tiết các bước xử lý ảnh"):
            try:
                processing_steps = preprocess_image_detailed(temp_path)

                # Tạo grid hiển thị các bước
                col_step1, col_step2 = st.columns(2)

                with col_step1:
                    st.markdown("**Step 1: Original Image**")
                    st.image(processing_steps['original'], use_container_width=True)

                with col_step2:
                    st.markdown("**Step 2: Image Resizing (1200px)**")
                    st.image(processing_steps['resized'], use_container_width=True)

                col_step3, col_step4 = st.columns(2)

                with col_step3:
                    st.markdown("**Step 3: Grayscale Conversion**")
                    st.image(processing_steps['grayscale'], use_container_width=True, channels="GRAY")

                with col_step4:
                    st.markdown("**Step 4: Non-local Means Denoising (h=20)**")
                    st.image(processing_steps['denoised'], use_container_width=True, channels="GRAY")

                col_step5 = st.columns(1)
                with col_step5[0]:
                    st.markdown("**Step 5: Image Sharpening (Kernel Filter)**")
                    st.image(processing_steps['sharpened'], use_container_width=True, channels="GRAY")

            except Exception as e:
                st.error(f"Lỗi hiển thị các bước xử lý: {e}")






# ===========================================================
#                     COLUMN 2: INPUT FORM
# ===========================================================
with col2:
    st.subheader("THÔNG TIN KHÁCH HÀNG")
    st.markdown('<div class="round-box">', unsafe_allow_html=True)

    default_age = st.session_state.get("ocr_age", 30)
    try:
        default_age = int(default_age)
    except:
        default_age = 30

    if default_age < 18 or default_age > 100:
        default_age = 30

    age = st.slider("Tuổi:", 18, 100, default_age)

    gender = st.selectbox(
        "Giới tính:",
        ["male", "female"],
        index=0 if str(st.session_state.get("ocr_gender", "")).lower() in ["male", "nam", "m"] else 1,
        format_func=lambda x: "Nam" if x == "male" else "Nữ"
    )

    income = st.slider("Thu nhập (triệu VNĐ/tháng):", 10, 150, 50)

    location_options = [
        "HCM", "Hanoi", "Danang", "CanTho",
        "An Giang", "Bac Giang", "Bac Kan", "Bac Lieu", "Bac Ninh",
        "Ben Tre", "Binh Dinh", "Binh Duong", "Binh Phuoc", "Binh Thuan",
        "Ca Mau", "Cao Bang", "Dak Lak", "Dak Nong", "Dien Bien",
        "Dong Nai", "Dong Thap", "Gia Lai", "Ha Giang", "Ha Nam",
        "Ha Tay", "Ha Tinh", "Hai Duong", "Hai Phong", "Hau Giang",
        "Hoa Binh", "Hung Yen", "Kien Giang", "Kon Tum", "Lai Chau",
        "Lam Dong", "Lang Son", "Lao Cai", "Long An", "Nam Dinh",
        "Nghe An", "Ninh Binh", "Ninh Thuan", "Phu Tho", "Phu Yen",
        "Quang Binh", "Quang Nam", "Quang Ngai", "Quang Ninh", "Quang Tri",
        "Soc Trang", "Son La", "Tay Ninh", "Thai Binh", "Thai Nguyen",
        "Thanh Hoa", "Thua Thien Hue", "Tien Giang", "Tra Vinh", "Tuyen Quang",
        "Vinh Long", "Vinh Phuc", "Yen Bai"
    ]

    # Tự động chọn quê quán nếu có từ OCR
    default_location_idx = 0
    ocr_hometown = st.session_state.get("ocr_hometown", "")
    if ocr_hometown and ocr_hometown != "Không rõ":
        # Cố gắng tìm quê quán trong danh sách
        for idx, loc in enumerate(location_options):
            if ocr_hometown.lower() in loc.lower() or loc.lower() in ocr_hometown.lower():
                default_location_idx = idx
                break

    location = st.selectbox(
        "Địa điểm:",
        location_options,
        index=default_location_idx
    )

    driving_experience = st.slider("Kinh nghiệm lái xe (năm):", 0, 50, 5)

    car_value = st.slider("Giá trị xe (triệu VNĐ):", 200, 5000, 1500, step=100)

    car_age = st.slider("Tuổi xe (năm):", 0, 30, 5)

    mileage = st.slider("Số km đã chạy:", 0, 300000, 100000, step=10000)

    vehicle_type = st.selectbox(
        "Loại xe:",
        ["sedan", "hatchback", "suv", "pickup", "truck"],
        index=0
    )

    car_usage_purpose = st.selectbox(
        "Mục đích sử dụng:",
        ["work", "travel", "service"],
        index=0
    )

    accident_history = st.slider("Số tai nạn trong quá khứ:", 0, 10, 1)

    violation_count = st.slider("Số lần vi phạm:", 0, 10, 2)

    maintenance_frequency = st.slider("Tần suất bảo dưỡng (lần/năm):", 0, 12, 2)

    previous_insurance = st.selectbox(
        "Đã mua bảo hiểm trước đó:",
        [1, 0],
        index=0,
        format_func=lambda x: "Có" if x == 1 else "Không"
    )

    claim_history = st.slider("Số lần claim:", 0, 10, 0)

    predict_btn = st.button("DỰ ĐOÁN")

    st.markdown("</div>", unsafe_allow_html=True)



# ===========================================================
#                     COLUMN 3: RESULT
# ===========================================================
with col3:
    st.subheader("KẾT QUẢ DỰ ĐOÁN")
    st.markdown('<div class="round-box">', unsafe_allow_html=True)

    if predict_btn:
        with st.spinner("Đang dự đoán..."):
            try:
                # Chuẩn bị data cho dự đoán
                prediction_data = {
                    'age': age,
                    'gender': gender,
                    'income': income,
                    'location': location,
                    'driving_experience': driving_experience,
                    'car_value': car_value,
                    'car_age': car_age,
                    'mileage': mileage,
                    'vehicle_type': vehicle_type,
                    'car_usage_purpose': car_usage_purpose,
                    'accident_history': accident_history,
                    'violation_count': violation_count,
                    'maintenance_frequency': maintenance_frequency,
                    'previous_insurance': previous_insurance,
                    'claim_history': claim_history
                }

                label, conf = load_model_and_predict(prediction_data)

                st.session_state["prediction_result"] = label
                st.session_state["prediction_prob"] = conf

                # Check if prediction was successful (conf should be int, not error message)
                if isinstance(conf, int) and conf >= 0:
                    # conf luôn là xác suất MUA
                    mua_percent = conf
                    khong_mua_percent = 100 - conf

                    # Determine if customer will buy insurance
                    will_buy = "MUA" in label.upper()

                    if will_buy:
                        st.success("✅ KHÁCH HÀNG TIỀM NĂNG - Xác suất MUA")
                    else:
                        st.warning("⚠️ KHÔNG TIỀM NĂNG - Xác suất KHÔNG MUA")

                    # Display prediction confidence (luôn hiển thị tỷ lệ MUA với xanh lá)
                    st.markdown(
                        f"<div style='text-align:center'><p style='font-size:1.2rem'>Khả năng mua bảo hiểm:</p>"
                        f"<h1 style='color:#00b359; font-size:3rem; margin:10px 0'>{mua_percent}%</h1>"
                        f"<p style='color:gray; font-size:0.9rem'>({label})</p></div>",
                        unsafe_allow_html=True
                    )

                    # Pie chart: xanh lá = mua (mua_percent), xám = không mua (khong_mua_percent)
                    fig, ax = plt.subplots(figsize=(4, 4))

                    # Đảm bảo thứ tự: [Mua, Không mua] với [xanh lá, xám]
                    pie_values = [mua_percent, khong_mua_percent]
                    pie_labels = ["Mua", "Không mua"]
                    pie_colors = ['#00b359', '#d0d0d0']  # Xanh lá, xám nhạt

                    # Vẽ pie chart
                    wedges, texts, autotexts = ax.pie(
                        pie_values,
                        labels=pie_labels,
                        autopct="%1.0f%%",
                        startangle=90,
                        colors=pie_colors,
                        textprops={'fontsize': 11}
                    )

                    # Đảm bảo text hiển thị đúng
                    for i, autotext in enumerate(autotexts):
                        autotext.set_color('white' if i == 0 else 'black')
                        autotext.set_weight('bold')

                    ax.axis("equal")
                    st.pyplot(fig, use_container_width=True)

                    # Additional info
                    st.markdown("---")
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Tuổi", age)
                    with col_b:
                        st.metric("Thu nhập", f"{income}M")
                else:
                    st.error(f"❌ Lỗi dự đoán: {label}")

            except Exception as e:
                st.error(f"❌ Có lỗi xảy ra: {str(e)}")

    else:
        if st.session_state["prediction_result"] is not None:
            st.info("Nhấn DỰ ĐOÁN để chạy lại.")
        else:
            st.info("Nhấn DỰ ĐOÁN để xem kết quả.")

    st.markdown("</div>", unsafe_allow_html=True)
