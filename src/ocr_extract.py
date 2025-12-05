import re
import unicodedata
import easyocr

reader = easyocr.Reader(['vi','en'], gpu=False)

VIETNAMESE_SURNAME = ["PHAM","NGUYEN","TRAN","LE","HOANG","PHAN","VU",
                      "VO","BUI","DO","HO","NGO","DANG","DUONG",
                      "DINH","MAI","CAO","CHU","TRUONG"]

REMOVE_WORDS = [
    "CAN CUOC CONG DAN", "CONG HOA XA HOI CHU NGHIA VIET NAM",
    "DOC LAP TU DO HANH PHUC", "SOCIALIST", "REPUBLIC", "OF",
    "VIET NAM", "SO", "HO VA TEN", "FULL NAME",
    "NGAY SINH", "DATE OF BIRTH", "GIOI TINH", "SEX",
    "QUOC TICH", "NATIONALITY", "QUE QUAN", "PLACE OF ORIGIN",
    "NOI THUONG TRU", "PLACE OF RESIDENCE"
]

def normalize(txt):
    if not txt: return ""
    nfkd = unicodedata.normalize('NFD', txt)
    no_diac = ''.join(c for c in nfkd if unicodedata.category(c) != 'Mn')
    no_diac = no_diac.replace("Đ", "D").replace("đ", "d")
    return no_diac.upper().strip()

def parse_info(img):

    # -------- OCR raw text ----------
    result = reader.readtext(img, detail=1, paragraph=False)
    raw_lines = [t[1] for t in result]

    clean = []
    for t in raw_lines:
        tn = normalize(t)
        if tn and not any(w in tn for w in REMOVE_WORDS):
            clean.append(t.strip())

    clean_norm = " ".join(normalize(t) for t in clean)

    # ======================================
    # 1️⃣ LẤY SỐ CCCD
    # ======================================
    fixed = (clean_norm.replace("O","0")
                        .replace("I","1")
                        .replace("B","8")
                        .replace("S","5"))

    m = re.search(r"\b\d{12}\b", fixed)
    cccd = m.group(0) if m else None

    # ======================================
    # 2️⃣ LẤY NGÀY SINH
    # ======================================
    dob = None
    m = re.search(r"\b(\d{2}[\/\-\.]\d{2}[\/\-\.]\d{4})\b", clean_norm)
    if m:
        d = m.group(1).replace(".", "/").replace("-", "/")
        dob = d

    # ======================================
    # 3️⃣ LẤY GIỚI TÍNH (CHỐNG NHẦM "NAM" TRONG "VIET NAM")
    # ======================================
    gender = "Không rõ"
    # Tách từ để tránh dính "NAM" từ "VIET NAM"
    tokens = clean_norm.split()

    if "NU" in tokens:
        gender = "Nữ"
    elif "NAM" in tokens and "VIET" not in tokens:
        gender = "Nam"

    # ======================================
    # 4️⃣ LẤY HỌ TÊN CHÍNH XÁC
    # ======================================
    name = None

    # Rule 1: dòng có đủ 2-5 từ, không có số -> ưu tiên
    candidates = [t for t in clean if 2 <= len(t.split()) <= 5 and not re.search(r"\d", t)]

    # Rule 2: Ưu tiên họ Việt
    for t in candidates:
        parts = t.split()
        if normalize(parts[0]) in VIETNAMESE_SURNAME:
            name = " ".join(p.capitalize() for p in parts)
            break

    # Rule 3: fallback
    if not name and candidates:
        t = candidates[0]
        name = " ".join(p.capitalize() for p in t.split())

    # ======================================
    # 5️⃣ LẤY QUÊ QUÁN
    # ======================================
    hometown = "Không rõ"

    # Tìm từ "Quê quán" hoặc "Place of origin" trong dữ liệu gốc
    for i, line in enumerate(clean):
        if "que quan" in normalize(line).lower() or "place of origin" in normalize(line).lower():
            # Lấy dòng tiếp theo (thường chứa quê quán)
            if i + 1 < len(clean):
                hometown = clean[i + 1].strip()
            break

    # Nếu không tìm được, cố gắng lấy từ dòng có tên tỉnh/thành phố
    if hometown == "Không rõ":
        provinces = ["Ha Noi", "Ho Chi Minh", "Da Nang", "Can Tho", "Hai Phong",
                    "Thai Nguyen", "Quang Ninh", "Bac Kan", "Tuyen Quang", "Lao Cai",
                    "Dien Bien", "Lai Chau", "Son La", "Yen Bai", "Hoa Binh",
                    "Thai Binh", "Hai Duong", "Hung Yen", "Ha Nam", "Nam Dinh",
                    "Ninh Binh", "Thanh Hoa", "Nghe An", "Ha Tinh", "Quang Binh",
                    "Quang Tri", "Thua Thien Hue", "Quang Nam", "Quang Ngai", "Binh Dinh",
                    "Phu Yen", "Khanh Hoa", "Ninh Thuan", "Binh Thuan", "Dong Nai",
                    "Ba Ria Vung Tau", "Ho Chi Minh City", "Long An", "Tien Giang",
                    "Ben Tre", "Tra Vinh", "Vinh Long", "Hau Giang", "Soc Trang",
                    "Bac Lieu", "Ca Mau", "An Giang", "Kien Giang", "Can Tho City",
                    "Dong Thap", "Lam Dong", "Dak Lak", "Dak Nong", "Gia Lai", "Kon Tum"]

        for province in provinces:
            if normalize(province) in clean_norm:
                hometown = province
                break

    return name, dob, gender, cccd, hometown
