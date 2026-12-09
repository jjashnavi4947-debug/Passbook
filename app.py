import streamlit as st
import pandas as pd
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from gtts import gTTS
import speech_recognition as sr
import io
import re
import gc
from PIL import Image, ImageOps

st.set_page_config(page_title="Bank Statement Analyser", page_icon="🏦", layout="centered")

st.title("🏦 Bank Statement Analyser: Scanned Passbooks to Structured Data")
st.write("Extract transactions via OCR + Regex, classify into 8 spending categories, detect recurring payments, and generate AI savings advice.")

if "rid" not in st.session_state:
    st.session_state.rid = 0

def reset_all():
    st.session_state.rid += 1

LANGS = {
    "English": ("en", "en-IN"),
    "Telugu": ("te", "te-IN"),
    "Hindi": ("hi", "hi-IN")
}

@st.cache_resource
def load_ocr():
    return RapidOCR()

ocr_engine = load_ocr()

def preprocess_for_ocr(pil_img):
    w, h = pil_img.size
    if max(w, h) > 1000:
        scale = 1000 / max(w, h)
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
    gray = ImageOps.grayscale(pil_img)
    enhanced = ImageOps.autocontrast(gray)
    return np.array(enhanced)

def group_ocr_by_rows(ocr_results, y_tolerance=18):
    if not ocr_results:
        return []
    items = []
    for item in ocr_results:
        bbox, text = item[0], item[1]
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

def clean_and_parse_row(line):
    if any(h in line.upper() for h in ["PERIOD", "STATEMENT", "PASSBOOK", "A/C", "ACCOUNT", "BRANCH", "OPENING", "CLOSING", "PARTICULARS"]):
        return None
    dt_m = re.search(r'(\d{2})[/.\-1](\d{2})[/.\-1](\d{4})', line)
    if not dt_m:
        return None
    dt = f"{dt_m.group(1)}/{dt_m.group(2)}/{dt_m.group(3)}"
    rest = line[dt_m.end():].strip()
    
    rest_clean = re.sub(r'(\d)\s*,\s*(\d)', r'\1\2', rest)
    rest_clean = re.sub(r'(\d)\s*[.,]+\s*(\d{2})\b', r'\1.\2', rest_clean)
    
    decimal_matches = list(re.finditer(r'(?<!\d)(\d+\.\d{2})(?!\d)', rest_clean))
    
    if len(decimal_matches) >= 2:
        amt = float(decimal_matches[-2].group(1))
        bal = float(decimal_matches[-1].group(1))
        desc_end = decimal_matches[-2].start()
    elif len(decimal_matches) == 1:
        amt = float(decimal_matches[0].group(1))
        bal = 0.0
        desc_end = decimal_matches[0].start()
    else:
        num_matches = list(re.finditer(r'(?<!\d)(\d{2,7})(?!\d)', rest_clean))
        if not num_matches:
            return None
        amt = float(num_matches[-2].group(1)) if len(num_matches) >= 2 else float(num_matches[0].group(1))
        bal = float(num_matches[-1].group(1)) if len(num_matches) >= 2 else 0.0
        desc_end = num_matches[-2].start() if len(num_matches) >= 2 else num_matches[0].start()
        
    upper_words = re.findall(r'\b[A-Z]+\b', rest_clean.upper())
    if any(w in ["CR", "CREDIT", "SALARY", "DEPOSIT", "INVOICE", "REFUND", "INTEREST", "CASHBACK", "DIVIDEND", "BONUS"] for w in upper_words):
        t_type = "CR"
    else:
        t_type = "DR"
        
    desc = rest_clean[:desc_end] if desc_end > 0 else rest_clean
    desc = re.sub(r'\b(CR|DR)\b', '', desc, flags=re.I).strip(" -|:,.")
    if len(desc) < 3:
        desc = "BANK-TRANSACTION"
        
    return (dt, desc, t_type, amt, bal)

def extract_transactions_from_image(pil_img):
    processed = preprocess_for_ocr(pil_img)
    raw_ocr, _ = ocr_engine(processed)
    del processed
    gc.collect()
    
    lines = group_ocr_by_rows(raw_ocr, y_tolerance=18)
    parsed = []
    for line in lines:
        row = clean_and_parse_row(line)
        if row:
            parsed.append(row)
    return lines, parsed

def mask_account_numbers(text):
    masked = re.sub(r'(\b\d{4}[\s-]?\d{4}[\s-]?)(\d{4}\b)', r'XXXX-XXXX-\2', text)
    return re.sub(r'\b\d{6,12}(\d{4})\b', r'XXXX-\1', masked)

def classify_category(desc, t_type):
    if t_type == "CR":
        return "salary"
    d = desc.lower()
    if "rent" in d:
        return "rent"
    elif any(k in d for k in ["grocery", "bigbasket", "mart", "super", "dmart", "ratnadeep", "more", "blinkit", "zepto"]):
        return "groceries"
    elif any(k in d for k in ["electricity", "utility", "bill", "water", "gas", "broadband", "power", "apcpdcl", "excnet", "jiofiber"]):
        return "electricity or utility bill"
    elif any(k in d for k in ["swiggy", "zomato", "uber", "food", "restaurant", "dining", "sweet", "coffee", "minerva", "dominos"]):
        return "food delivery or dining out"
    elif any(k in d for k in ["netflix", "subscription", "prime", "spotify", "inox", "pvr", "bookmyshow"]):
        return "entertainment subscription"
    elif any(k in d for k in ["atm", "withdrawal", "cash", "wdl"]):
        return "cash withdrawal"
    elif any(k in d for k in ["mutual", "sip", "saving", "rd", "fd", "zerodha", "emi", "nippon"]):
        return "investment or savings"
    else:
        return "shopping"

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

def get_finance_reply(q_raw, inc, spd, sav, sr, top_c, top_a, rec_count, code):
    q = q_raw.lower()
    if any(w in q for w in ["income", "salary", "credit", "ఆదాయం", "జీతం", "జమ", "आय", "सैलरी"]):
        if code == "te": return f"ఈ స్టేట్‌మెంట్‌లో మీ మొత్తం ఆదాయం {int(inc)} రూపాయలు."
        if code == "hi": return f"इस स्टेटमेंट में आपकी कुल आय {int(inc)} रुपये है।"
        return f"Your total income in this statement is {int(inc)} rupees."
    if any(w in q for w in ["spend", "expense", "spent", "ఖర్చు", "వ్యయం", "खर्च"]):
        if code == "te": return f"మీ మొత్తం ఖర్చు {int(spd)} రూపాయలు. ఇందులో అతిపెద్ద ఖర్చు {top_c} పై {int(top_a)} రూపాయలు."
        if code == "hi": return f"आपका कुल खर्च {int(spd)} रुपये है, जिसमें सबसे बड़ा खर्च {top_c} पर {int(top_a)} रुपये है।"
        return f"Your total spend is {int(spd)} rupees, and your highest expense is {top_c} at {int(top_a)} rupees."
    if any(w in q for w in ["save", "saving", "rate", "పొదుపు", "మిగిలిన", "बचत"]):
        if code == "te": return f"మీరు ఖర్చులు పోగా {int(sav)} రూపాయలు, అంటే {sr:.1f} శాతం పొదుపు చేశారు."
        if code == "hi": return f"आपने खर्च के बाद {int(sav)} रुपये यानी {sr:.1f} प्रतिशत की बचत की है।"
        return f"You saved {int(sav)} rupees, which is a {sr:.1f} percent savings rate."
    if any(w in q for w in ["top", "highest", "rent", "అతిపెద్ద", "ఎక్కువ", "सबसे बड़ा", "ज्यादा"]):
        if code == "te": return f"మీ అతిపెద్ద ఖర్చు {top_c} కేటగిరీపై {int(top_a)} రూపాయలు."
        if code == "hi": return f"आपका सबसे बड़ा खर्च {top_c} श्रेणी पर {int(top_a)} रुपये है।"
        return f"Your top expense category is {top_c} with {int(top_a)} rupees spent."
    if any(w in q for w in ["recurring", "repeat", "రిపీట్", "రికరింగ్", "बार-बार"]):
        if code == "te": return f"ఈ స్టేట్‌మెంట్‌లో {rec_count} రిపీటెడ్ పేమెంట్లు గుర్తించబడ్డాయి."
        if code == "hi": return f"इस स्टेटमेंट में {rec_count} बार-बार होने वाले भुगतान पाए गए हैं।"
        return f"There are {rec_count} recurring or repeated payments detected in this statement."
    if code == "te":
        return f"మీ మొత్తం ఆదాయం {int(inc)} రూపాయలు, ఖర్చు {int(spd)} రూపాయలు, పొదుపు {int(sav)} రూపాయలు ({sr:.1f} శాతం). అతిపెద్ద ఖర్చు {top_c} పై {int(top_a)} రూపాయలు."
    if code == "hi":
        return f"आपकी कुल आय {int(inc)} रुपये, खर्च {int(spd)} रुपये, और बचत {int(sav)} रुपये ({sr:.1f} प्रतिशत) है। सबसे बड़ा खर्च {top_c} पर {int(top_a)} रुपये है।"
    return f"Your total income is {int(inc)} rupees, spend is {int(spd)} rupees, and net savings is {int(sav)} rupees ({sr:.1f} percent). Your top expense is {top_c} at {int(top_a)} rupees."

uploaded_img = st.file_uploader("Upload Scanned Passbook Transaction Page (JPG/PNG)", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]

if uploaded_img is not None:
    image = Image.open(uploaded_img).convert("RGB")
    st.image(image, caption="Uploaded Passbook Scan", width=400)
    
    if st.button("🔍 Extract Real Text & Analyse Spending") or st.session_state.get("last_file") != uploaded_img.name:
        with st.spinner("Extracting transactions..."):
            raw_lines, extracted_lines = extract_transactions_from_image(image)
            st.session_state["raw_lines"] = raw_lines
            st.session_state["extracted_lines"] = extracted_lines
            st.session_state["last_file"] = uploaded_img.name

    raw_lines = st.session_state.get("raw_lines", [])
    extracted_lines = st.session_state.get("extracted_lines", [])
    
    with st.expander("📄 Raw OCR Extracted Text (Account Numbers Masked)"):
        for line in raw_lines:
            st.text(mask_account_numbers(line))
            
    if not extracted_lines:
        st.warning("⚠️ Could not detect transaction rows clearly. Please upload a clear passbook scan.")
    else:
        rows = []
        for dt, desc, t_type, amt, bal in extracted_lines:
            rows.append({
                "date": dt,
                "desc": desc,
                "type": t_type,
                "amount": amt,
                "balance": bal,
                "category": classify_category(desc, t_type)
