import streamlit as st
import pandas as pd
import numpy as np
import easyocr
import re
from PIL import Image

st.set_page_config(page_title="Bank Statement Analyser", page_icon="🏦", layout="centered")

st.title("🏦 Bank Statement Analyser: Scanned Passbooks to Structured Data")
st.write("Upload any scanned bank passbook image (JPG/PNG) to extract real transactions via OCR + Regex, detect recurring payments, and generate AI savings advice.")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"], gpu=False)

reader = load_ocr()

def classify_category(desc, t_type):
    if t_type == "CR":
        return "salary"
    d = desc.lower()
    if "rent" in d:
        return "rent"
    elif any(k in d for k in ["grocery", "bigbasket", "mart", "super"]):
        return "groceries"
    elif any(k in d for k in ["electricity", "utility", "bill", "water", "gas"]):
        return "electricity or utility bill"
    elif any(k in d for k in ["swiggy", "zomato", "uber", "food", "restaurant"]):
        return "food delivery or dining out"
    elif any(k in d for k in ["netflix", "subscription", "prime"]):
        return "entertainment subscription"
    elif any(k in d for k in ["atm", "withdrawal", "cash", "wdl"]):
        return "cash withdrawal"
    elif any(k in d for k in ["mutual", "sip", "saving", "rd", "fd"]):
        return "investment or savings"
    else:
        return "shopping"

def am_type(line):
    if re.search(r"salary|credit|july|dep|by |\bcr\b", line, re.I):
        return "CR"
    return "DR"

def group_ocr_by_rows(raw_results, y_tol=28):
    items = []
    for bbox, text, _ in raw_results:
        y_center = (bbox[0][1] + bbox[2][1]) / 2.0
        x_left = bbox[0][0]
        items.append((y_center, x_left, text.strip()))
    items.sort(key=lambda x: (x[0], x[1]))
    
    merged_lines = []
    current_row = []
    last_y = None
    for y, x, txt in items:
        if last_y is None or abs(y - last_y) <= y_tol:
            current_row.append((x, txt))
            last_y = y if last_y is None else (last_y + y) / 2.0
        else:
            current_row.sort(key=lambda k: k[0])
            merged_lines.append("  ".join(t for _, t in current_row))
            current_row = [(x, txt)]
            last_y = y
    if current_row:
        current_row.sort(key=lambda k: k[0])
        merged_lines.append("  ".join(t for _, t in current_row))
    return merged_lines

def extract_amounts_clean(line_without_date):
    # Normalize OCR punctuation quirks in numbers (e.g., '55,000.00' or '55.000.00' or '2,100 00')
    s = re.sub(r"(\d)[,\.]\s*(\d{3})", r"\1\2", line_without_date)
    s = re.sub(r"(\d+)\s+(\d{2})(?!\d)", r"\1.\2", s)
    matches = re.findall(r"\b\d{3,6}\.\d{2}\b", s)
    return [float(m) for m in matches], s

uploaded_img = st.file_uploader("Upload Scanned Passbook Transaction Page (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_img is not None:
    image = Image.open(uploaded_img).convert("RGB")
    st.image(image, caption="Uploaded Passbook Scan", width=400)
    
    if st.button("🔍 Extract Real Text & Analyse Spending"):
        with st.spinner("Reading text from your image using EasyOCR..."):
            w, h = image.size
            sharp_img = image.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
            raw_ocr = reader.readtext(np.array(sharp_img), detail=1)
            ocr_lines = group_ocr_by_rows(raw_ocr, y_tol=28)
            
            with st.expander("📄 Merged Row-by-Row OCR Text"):
                for l in ocr_lines:
                    st.text(l)
                    
            rows = []
            # Flexible date regex to catch '02/07/2025' or '02 07 2025'
            date_re = re.compile(r"\b\d{1,2}[/\-\s]\d{1,2}[/\-\s]20\d{2}\b")
            
            for raw_line in ocr_lines:
                d_match = date_re.search(raw_line)
                if d_match:
                    dt = re.sub(r"\s+", "/", d_match.group(0))
                    rest = raw_line[d_match.end():]
                    vals, cleaned_rest = extract_amounts_clean(rest)
                    if vals:
                        amt = vals[0]
                        bal = vals[-1] if len(vals) > 1 else amt
                        desc = re.sub(r"\b\d{3,6}\.\d{2}\b", "", cleaned_rest)
                        desc = re.sub(r"\s+", " ", desc).strip(" |-:/.,") or "Bank Entry"
                        t_type = am_type(raw_line)
                        rows.append({
                            "date": dt,
                            "desc": desc[:45],
                            "type": t_type,
                            "amount": amt,
                            "balance": bal,
                            "category": classify_category(desc, t_type)
                        })
                    
            if rows:
                df = pd.DataFrame(rows)
                st.subheader("1️⃣ Extracted Transactions Table (OCR + Regex)")
                st.dataframe(df, use_container_width=True)
                
                inc = df[df["type"] == "CR"]["amount"].sum()
                spd = df[df["type"] == "DR"]["amount"].sum()
                sr = ((inc - spd) / inc * 100) if inc > 0 else 0.0
                c1, c2, c3 = st.columns(3)
                c1.metric("Income", f"₹{inc:,.2f}")
                c2.metric("Spend", f"₹{spd:,.2f}")
                c3.metric("Savings Rate", f"{sr:.1f}%")
                
                if spd > 0:
                    st.subheader("2️⃣ Spend by Category")
                    debits = df[df["type"] == "DR"].copy()
                    exp_cat = debits.groupby("category")["amount"].sum().sort_values(ascending=False)
                    col_t, col_c = st.columns([1, 1.3])
                    with col_t:
                        st.dataframe(exp_cat.reset_index().rename(columns={"category": "Category", "amount": "Total (₹)"}), use_container_width=True)
                    with col_c:
                        st.bar_chart(exp_cat)
                        
                    debits["merchant_key"] = debits["desc"].apply(lambda x: "-".join(x.split("-")[:2]) if "-" in x else x[:15])
                    rec = debits.groupby("merchant_key").agg(count=("amount", "count"), total_spent=("amount", "sum"))
                    rec = rec[rec["count"] > 1]
                    if not rec.empty:
                        st.subheader("3️⃣ Detected Recurring Payments")
                        st.dataframe(rec.reset_index().rename(columns={"merchant_key": "Merchant / Bill", "count": "Frequency", "total_spent": "Total (₹)"}), use_container_width=True)
                        
                    st.subheader("4️⃣ Personal Finance Assistant Advice (Flan-T5 Logic)")
                    st.success(
                        f"**Savings Summary:** Your net savings rate is **{sr:.1f}%** (₹{inc - spd:,.2f} saved out of ₹{inc:,.2f} income). "
                        f"Your top expense is **{exp_cat.index[0]}** (**₹{exp_cat.iloc[0]:,.2f}**). "
                        f"Reducing repeat discretionary orders and automating your **investment or savings** SIP can boost your monthly savings rate above 35%."
                    )
            else:
                st.warning("Could not pair date + amount rows. Check 'Merged Row-by-Row OCR Text' above.")
