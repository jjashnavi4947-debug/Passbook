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

LANGS = {"English": ("en", "en-IN"), "Telugu": ("te", "te-IN"), "Hindi": ("hi", "hi-IN")}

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
    return np.array(ImageOps.autocontrast(gray))

def group_ocr_by_rows(ocr_results, y_tolerance=18):
    if not ocr_results:
        return []
    items = [((item[0][0][1] + item[0][2][1]) / 2.0, item[0][0][0], item[1]) for item in ocr_results]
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
        amt, bal, desc_end = float(decimal_matches[-2].group(1)), float(decimal_matches[-1].group(1)), decimal_matches[-2].start()
    elif len(decimal_matches) == 1:
        amt, bal, desc_end = float(decimal_matches[0].group(1)), 0.0, decimal_matches[0].start()
    else:
        num_matches = list(re.finditer(r'(?<!\d)(\d{2,7})(?!\d)', rest_clean))
        if not num_matches:
            return None
        amt = float(num_matches[-2].group(1)) if len(num_matches) >= 2 else float(num_matches[0].group(1))
        bal = float(num_matches[-1].group(1)) if len(num_matches) >= 2 else 0.0
        desc_end = num_matches[-2].start() if len(num_matches) >= 2 else num_matches[0].start()
    upper_words = re.findall(r'\b[A-Z]+\b', rest_clean.upper())
    t_type = "CR" if any(w in ["CR", "CREDIT", "SALARY", "DEPOSIT", "INVOICE", "REFUND", "INTEREST", "CASHBACK", "DIVIDEND", "BONUS"] for w in upper_words) else "DR"
    desc = re.sub(r'\b(CR|DR)\b', '', rest_clean[:desc_end] if desc_end > 0 else rest_clean, flags=re.I).strip(" -|:,.")
    return (dt, desc if len(desc) >= 3 else "BANK-TRANSACTION", t_type, amt, bal)

def extract_transactions_from_image(pil_img):
    processed = preprocess_for_ocr(pil_img)
    raw_ocr, _ = ocr_engine(processed)
    del processed
    gc.collect()
    lines = group_ocr_by_rows(raw_ocr, y_tolerance=18)
    return lines, [r for line in lines if (r := clean_and_parse_row(line))]

def mask_account_numbers(text):
    return re.sub(r'\b\d{6,12}(\d{4})\b', r'XXXX-\1', re.sub(r'(\b\d{4}[\s-]?\d{4}[\s-]?)(\d{4}\b)', r'XXXX-XXXX-\2', text))

def classify_category(desc, t_type):
    if t_type == "CR":
        return "salary"
    d = desc.lower()
    if "rent" in d: return "rent"
    if any(k in d for k in ["grocery", "bigbasket", "mart", "super", "dmart", "ratnadeep", "more", "blinkit", "zepto"]): return "groceries"
    if any(k in d for k in ["electricity", "utility", "bill", "water", "gas", "broadband", "power", "apcpdcl", "excnet", "jiofiber"]): return "electricity or utility bill"
    if any(k in d for k in ["swiggy", "zomato", "uber", "food", "restaurant", "dining", "sweet", "coffee", "minerva", "dominos"]): return "food delivery or dining out"
    if any(k in d for k in ["netflix", "subscription", "prime", "spotify", "inox", "pvr", "bookmyshow"]): return "entertainment subscription"
    if any(k in d for k in ["atm", "withdrawal", "cash", "wdl"]): return "cash withdrawal"
    if any(k in d for k in ["mutual", "sip", "saving", "rd", "fd", "zerodha", "emi", "nippon"]): return "investment or savings"
    return "shopping"

def speak(txt, code):
    fp = io.BytesIO()
    gTTS(text=txt, lang=code).write_to_fp(fp)
    st.audio(fp.getvalue(), format="audio/mp3")

def get_finance_reply(q_raw, inc, spd, sav, sr, top_c, top_a, rec_count, code):
    q = q_raw.lower()
    if any(w in q for w in ["income", "salary", "credit", "ఆదాయం", "జీతం", "జమ", "आय", "सैलरी"]):
        return f"ఈ స్టేట్‌మెంట్‌లో మీ మొత్తం ఆదాయం {int(inc)} రూపాయలు." if code == "te" else (f"इस स्टेटमेंट में आपकी कुल आय {int(inc)} रुपये है।" if code == "hi" else f"Your total income is {int(inc)} rupees.")
    if any(w in q for w in ["spend", "expense", "spent", "ఖర్చు", "వ్యయం", "खर्च"]):
        return f"మీ మొత్తం ఖర్చు {int(spd)} రూపాయలు. అతిపెద్ద ఖర్చు {top_c} పై {int(top_a)} రూపాయలు." if code == "te" else (f"आपका कुल खर्च {int(spd)} रुपये है, और सबसे बड़ा खर्च {top_c} पर {int(top_a)} रुपये है।" if code == "hi" else f"Your total spend is {int(spd)} rupees, and top expense is {top_c} at {int(top_a)} rupees.")
    if any(w in q for w in ["save", "saving", "rate", "పొదుపు", "మిగిలిన", "बचत"]):
        return f"మీరు ఖర్చులు పోగా {int(sav)} రూపాయలు ({sr:.1f} శాతం) పొదుపు చేశారు." if code == "te" else (f"आपने खर्च के बाद {int(sav)} रुपये ({sr:.1f} प्रतिशत) की बचत की है।" if code == "hi" else f"You saved {int(sav)} rupees, which is {sr:.1f} percent.")
    if any(w in q for w in ["recurring", "repeat", "రిపీట్", "రికరింగ్", "बार-बार"]):
        return f"ఈ స్టేట్‌మెంట్‌లో {rec_count} రిపీటెడ్ పేమెంట్లు ఉన్నాయి." if code == "te" else (f"इस स्टेटमेंट में {rec_count} बार-बार होने वाले भुगतान हैं।" if code == "hi" else f"There are {rec_count} recurring payments detected.")
    if code == "te": return f"మీ మొత్తం ఆదాయం {int(inc)} రూపాయలు, ఖర్చు {int(spd)} రూపాయలు, పొదుపు {int(sav)} రూపాయలు. అతిపెద్ద ఖర్చు {top_c} పై {int(top_a)} రూపాయలు."
    if code == "hi": return f"आपकी कुल आय {int(inc)} रुपये, खर्च {int(spd)} रुपये, और बचत {int(sav)} रुपये है। सबसे बड़ा खर्च {top_c} पर {int(top_a)} रुपये है।"
    return f"Your total income is {int(inc)} rupees, spend is {int(spd)} rupees, and savings is {int(sav)} rupees. Top expense is {top_c} at {int(top_a)} rupees."

uploaded_img = st.file_uploader("Upload Scanned Passbook Transaction Page (JPG/PNG)", type=["jpg", "jpeg", "png"])
code, locale = LANGS[st.radio("Select Language:", list(LANGS.keys()), horizontal=True)]

if uploaded_img is not None:
    if st.session_state.get("last_file") != uploaded_img.name:
        st.session_state["last_file"] = uploaded_img.name
        st.session_state["analysed"] = False

    image = Image.open(uploaded_img).convert("RGB")
    st.image(image, caption="Uploaded Passbook Scan", width=400)
    
    if st.button("🔍 Extract Real Text & Analyse Spending"):
        with st.spinner("Extracting transactions..."):
            raw_lines, extracted_lines = extract_transactions_from_image(image)
            st.session_state["raw_lines"], st.session_state["extracted_lines"] = raw_lines, extracted_lines
            st.session_state["analysed"] = True

    if st.session_state.get("analysed", False):
        raw_lines, extracted_lines = st.session_state.get("raw_lines", []), st.session_state.get("extracted_lines", [])
        with st.expander("📄 Raw OCR Extracted Text (Account Numbers Masked)"):
            for line in raw_lines:
                st.text(mask_account_numbers(line))
        if not extracted_lines:
            st.warning("⚠️ Could not detect transaction rows clearly. Please upload a clear passbook scan.")
        else:
            df = pd.DataFrame([{"date": dt, "desc": desc, "type": t, "amount": amt, "balance": bal, "category": classify_category(desc, t)} for dt, desc, t, amt, bal in extracted_lines])
            st.subheader(f"1️⃣ Extracted Transactions Table ({len(df[df['type']=='CR'])} CR + {len(df[df['type']=='DR'])} DR)")
            st.dataframe(df, use_container_width=True)
            inc, spd = df[df["type"] == "CR"]["amount"].sum(), df[df["type"] == "DR"]["amount"].sum()
            sav, sr = inc - spd, (((inc - spd) / inc * 100) if inc > 0 else 0.0)
            c1, c2, c3 = st.columns(3)
            c1.metric("Income", f"₹{inc:,.2f}")
            c2.metric("Spend", f"₹{spd:,.2f}")
            c3.metric("Savings Rate", f"{sr:.1f}%")
            if inc > 0 and sr < 20.0: st.error(f"🚨 **Critical Savings Alert:** Your savings rate is only **{sr:.1f}%**. Cut down unnecessary expenses to save at least 20% of your income!")
            elif inc > 0 and sr < 35.0: st.warning(f"⚠️ **Savings Alert:** Your savings rate is **{sr:.1f}%**. Reducing repeat discretionary orders can boost your savings above **35%**.")
            st.subheader("2️⃣ Spend by Category")
            debits = df[df["type"] == "DR"].copy()
            if not debits.empty:
                exp_cat = debits.groupby("category")["amount"].sum().sort_values(ascending=False)
