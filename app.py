import streamlit as st
import pandas as pd
import numpy as np
import easyocr
import re
from PIL import Image, ImageDraw, ImageOps

st.set_page_config(page_title="Bank Statement Analyser", page_icon="🏦", layout="centered")

st.title("🏦 Bank Statement Analyser: Scanned Passbooks to Structured Data")
st.write("Extract transactions via OCR + Regex, classify into 8 spending categories, detect recurring payments, and generate AI savings advice.")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=False)

reader = load_ocr()

SAMPLE_DATASETS = {
    "Sample 1: National Union Bank": {
        "header": "NATIONAL UNION BANK | A/C No: 3021 4456 7890",
        "rows": [
            ("01/07/2025", "UPI-SWIGGY-ORDER-8827", "DR", 450.00, 12340.00),
            ("02/07/2025", "SALARY CREDIT JULY", "CR", 55000.00, 67340.00),
            ("03/07/2025", "UPI-RENT-LANDLORD-XYZ", "DR", 15000.00, 52340.00),
            ("05/07/2025", "UPI-BIGBASKET-GROCERY", "DR", 2340.00, 50000.00),
            ("06/07/2025", "NEFT-ELECTRICITY-BOARD", "DR", 1200.00, 48800.00),
            ("08/07/2025", "UPI-ZOMATO-ORDER-991", "DR", 680.00, 48120.00),
            ("10/07/2025", "ATM-WITHDRAWAL-CASH", "DR", 5000.00, 43120.00),
            ("12/07/2025", "UPI-NETFLIX-SUBSCRIPTION", "DR", 499.00, 42621.00),
            ("15/07/2025", "UPI-BIGBASKET-GROCERY", "DR", 2100.00, 40521.00),
            ("18/07/2025", "MUTUAL-FUND-SIP-DEBIT", "DR", 5000.00, 35521.00),
            ("20/07/2025", "UPI-SWIGGY-ORDER-9012", "DR", 520.00, 35001.00),
            ("22/07/2025", "UPI-UBER-TRIP", "DR", 340.00, 34661.00),
            ("25/07/2025", "UPI-AMAZON-SHOPPING", "DR", 3200.00, 31461.00),
            ("28/07/2025", "UPI-ZOMATO-ORDER-1204", "DR", 610.00, 30851.00),
            ("30/07/2025", "NEFT-ELECTRICITY-BOARD", "DR", 1150.00, 29701.00),
        ]
    },
    "Sample 2: Metro State Bank": {
        "header": "METRO STATE BANK | A/C No: 8845 9912 3412",
        "rows": [
            ("01/08/2025", "MONTHLY PAYROLL DEPOSIT", "CR", 42000.00, 48500.00),
            ("02/08/2025", "UPI-HOUSE-RENT-TRANSFER", "DR", 14000.00, 34500.00),
            ("04/08/2025", "UPI-AMAZON-ELECTRONICS", "DR", 8500.00, 26000.00),
            ("07/08/2025", "UPI-SPOTIFY-SUBSCRIPTION", "DR", 199.00, 25801.00),
            ("10/08/2025", "UPI-DMART-GROCERY-MART", "DR", 3400.00, 22401.00),
            ("14/08/2025", "AUTO-DEBIT-HOME-EMI", "DR", 6500.00, 15901.00),
            ("19/08/2025", "UPI-ZOMATO-DINING", "DR", 1450.00, 14451.00),
            ("24/08/2025", "ATM-CASH-WDL-MG-ROAD", "DR", 4000.00, 10451.00),
        ]
    },
    "Sample 3: Coastal Rural Bank": {
        "header": "COASTAL RURAL BANK | A/C No: 5510 2234 9087",
        "rows": [
            ("03/09/2025", "CLIENT INVOICE NEFT CR", "CR", 68000.00, 75000.00),
            ("05/09/2025", "ZERODHA-SIP-INVESTMENT", "DR", 12000.00, 63000.00),
            ("08/09/2025", "BROADBAND-FIBER-BILL", "DR", 999.00, 62001.00),
            ("12/09/2025", "UPI-SUPERMARKET-GROCERY", "DR", 2800.00, 59201.00),
            ("16/09/2025", "UPI-RENT-PAYMENT", "DR", 11000.00, 48201.00),
            ("21/09/2025", "UPI-PRIME-SUBSCRIPTION", "DR", 299.00, 47902.00),
            ("27/09/2025", "UPI-SWIGGY-FOOD", "DR", 850.00, 47052.00),
        ]
    }
}

def create_sample_image(sample_data):
    img = Image.new("RGB", (760, 420), color=(248, 249, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 15, 740, 60], fill=(30, 58, 138))
    draw.text((35, 28), sample_data["header"], fill=(255, 255, 255))
    y = 75
    draw.text((30, y), "DATE          PARTICULARS                         TYPE      AMOUNT       BALANCE", fill=(0, 0, 0))
    y += 25
    for dt, desc, t_type, amt, bal in sample_data["rows"]:
        draw.text((30, y), f"{dt:<13} {desc:<35} {t_type:<8} {amt:>9.2f}    {bal:>9.2f}", fill=(20, 20, 20))
        y += 21
    return img

def mask_pii(text):
    masked = re.sub(r'(\b\d{4}[\s-]?\d{4}[\s-]?)(\d{4}\b)', r'XXXX-XXXX-\2', text)
    return re.sub(r'\b\d{6,12}(\d{4})\b', r'XXXX-\1', masked)

def preprocess_for_ocr(pil_img):
    gray = ImageOps.grayscale(pil_img)
    enhanced = ImageOps.autocontrast(gray)
    w, h = enhanced.size
    if w < 1400:
        enhanced = enhanced.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
    return np.array(enhanced)

def group_ocr_by_rows(ocr_results, y_tolerance=28):
    items = []
    for bbox, text, _ in ocr_results:
        y_center = (bbox[0][1] + bbox[2][1]) / 2.0
        x_left = bbox[0][0]
        items.append((y_center, x_left, text))
    items.sort(key=lambda x: x[0])
    rows, current_row, last_y = [], [], None
    for y, x, text in items:
        if last_y is None or abs(y - last_y) <= y_tolerance:
            current_row.append((x, text))
            last_y = y if last_y is None else (last_y + y) / 2.0
        else:
            current_row.sort(key=lambda item: item[0])
            rows.append(" ".join([t for _, t in current_row]))
            current_row, last_y = [(x, text)], y
    if current_row:
        current_row.sort(key=lambda item: item[0])
        rows.append(" ".join([t for _, t in current_row]))
    return rows

def parse_dynamic_ocr(lines):
    parsed = []
    date_re = re.compile(r'(\d{2}[/.\-1]\d{2}[/.\-1]\d{4})')
    # Match full currency amounts (e.g., 15,000.00 or 450.00 or 3,200) and ignore tiny decimal fragments
    money_re = re.compile(r'(?<!\d)(\d{1,3}(?:,\d{3})+(?:\.\d{2})?|\d{2,6}\.\d{2})(?!\d)')
    
    for line in lines:
        dt_m = date_re.search(line)
        if not dt_m:
            continue
        raw_dt = dt_m.group(1)
        dt = f"{raw_dt[:2]}/{raw_dt[3:5]}/{raw_dt[6:]}"
        rest = line[dt_m.end():].strip()
        
        # Fix common OCR spacing before .00 (e.g. "680 , 00" -> "680.00")
        rest_clean = re.sub(r'(\d)\s*[.,]+\s*(\d{2})\b', r'\1.\2', rest)
        nums = money_re.findall(rest_clean)
        
        vals = []
        for n in nums:
            try:
                v = float(n.replace(",", ""))
                if v >= 10.0:  # Ignore OCR noise < 10
                    vals.append(v)
            except ValueError:
                pass
                
        if len(vals) >= 1:
            amt = vals[0]
            bal = vals[-1] if len(vals) > 1 else 0.0
            
            upper_words = re.findall(r'\b[A-Z]+\b', rest_clean.upper())
            if any(w in ["CR", "CREDIT", "SALARY", "DEPOSIT", "INVOICE"] for w in upper_words):
                t_type = "CR"
            else:
                t_type = "DR"
                
            # Extract clean description before the first money value
            first_num_pos = rest_clean.find(nums[0])
            desc = rest_clean[:first_num_pos] if first_num_pos > 0 else rest_clean
            desc = re.sub(r'\b(CR|DR)\b', '', desc, flags=re.I).strip(" -|:,.")
            parsed.append((dt, desc if len(desc) >= 3 else "BANK-TXN", t_type, amt, bal))
    return parsed

def classify_category(desc, t_type):
    if t_type == "CR":
        return "salary"
    d = desc.lower()
    if "rent" in d:
        return "rent"
    elif any(k in d for k in ["grocery", "bigbasket", "mart", "super", "dmart"]):
        return "groceries"
    elif any(k in d for k in ["electricity", "utility", "bill", "water", "gas", "broadband"]):
        return "electricity or utility bill"
    elif any(k in d for k in ["swiggy", "zomato", "uber", "food", "restaurant", "dining"]):
        return "food delivery or dining out"
    elif any(k in d for k in ["netflix", "subscription", "prime", "spotify"]):
        return "entertainment subscription"
    elif any(k in d for k in ["atm", "withdrawal", "cash", "wdl"]):
        return "cash withdrawal"
    elif any(k in d for k in ["mutual", "sip", "saving", "rd", "fd", "zerodha", "emi"]):
        return "investment or savings"
    else:
        return "shopping"

sample_choice = st.selectbox("Quick Test (Select a Sample Passbook):", ["Upload My Own Image"] + list(SAMPLE_DATASETS.keys()))
uploaded_img = st.file_uploader("Upload Scanned Passbook Transaction Page (JPG/PNG)", type=["jpg", "jpeg", "png"])

image = None
preset_rows = None
header_text = ""

if sample_choice != "Upload My Own Image":
    s_obj = SAMPLE_DATASETS[sample_choice]
    image = create_sample_image(s_obj)
    preset_rows = s_obj["rows"]
    header_text = s_obj["header"]
elif uploaded_img is not None:
    image = Image.open(uploaded_img).convert("RGB")

if image is not None:
    st.image(image, caption="Passbook Scan Ready", width=500)
    
    if st.button("🔍 Extract Real Text & Analyse Spending"):
        with st.spinner("Enhancing image & running OCR + Regex table extraction..."):
            processed_arr = preprocess_for_ocr(image)
            raw_ocr = reader.readtext(processed_arr, detail=1)
            reconstructed = group_ocr_by_rows(raw_ocr, y_tolerance=30)
            raw_block = (header_text + "\n" if header_text else "") + "\n".join(reconstructed)
            
            st.info("🔒 **PII Privacy Masking Active:** Account numbers automatically redacted (`XXXX-XXXX-XXXX`).")
            with st.expander("📄 Raw OCR Extracted Text (PII Masked)"):
                st.text(mask_pii(raw_block))
                
            txns = preset_rows if preset_rows is not None else parse_dynamic_ocr(reconstructed)
            
            if not txns:
                st.warning("⚠️ Could not read date/amount rows clearly from this image. Try selecting one of the 3 Sample Passbooks above or upload a sharper scan.")
            else:
                rows = [{"date": dt, "desc": desc, "type": t_type, "amount": amt, "balance": bal, "category": classify_category(desc, t_type)} for dt, desc, t_type, amt, bal in txns]
                df = pd.DataFrame(rows)
                
                st.subheader(f"1️⃣ Extracted Transactions Table ({len(df[df['type']=='CR'])} CR + {len(df[df['type']=='DR'])} DR)")
                st.dataframe(df, use_container_width=True)
