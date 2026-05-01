import streamlit as st
from PIL import Image, ExifTags
import cv2
import numpy as np
import os
import tempfile
import pytesseract

# ---------------- CONFIG ----------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

st.set_page_config(page_title="ProofGuard AI", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: white;
}
h1, h2, h3 {
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 ProofGuard - Certificate Authenticity Engine")

# ---------------- PERFORMANCE BOOST ----------------
@st.cache_data
def load_templates():
    templates = []
    names = []

    TEMPLATE_FOLDER = "templates"

    if not os.path.exists(TEMPLATE_FOLDER):
        return templates, names

    for file in os.listdir(TEMPLATE_FOLDER):
        path = os.path.join(TEMPLATE_FOLDER, file)
        img = cv2.imread(path)

        if img is not None:
            templates.append(img)
            names.append(file)

    return templates, names


templates, template_names = load_templates()

st.sidebar.header("⚙️ Control Panel")
st.sidebar.write(f"Templates Loaded: {len(templates)}")

uploaded_file = st.sidebar.file_uploader(
    "Upload Certificate",
    type=["jpg", "jpeg", "png"]
)

# ---------------- OCR ----------------
def extract_text(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return pytesseract.image_to_string(gray)

# ---------------- BLUR DETECTION ----------------
def blur_detection(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ---------------- FEATURE ENGINE ----------------
orb = cv2.ORB_create(nfeatures=2000)

def orb_score(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des1 is None or des2 is None:
        return 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    if len(kp1) == 0:
        return 0

    return min(len(matches) / len(kp1), 1.0)

def edge_score(img1, img2):
    g1 = cv2.Canny(cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY), 100, 200)
    g2 = cv2.Canny(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), 100, 200)

    g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]))
    return np.mean(g1 == g2)

def compare_all(img1, img2):
    return 0.65 * orb_score(img1, img2) + 0.35 * edge_score(img1, img2)

# ---------------- ELA ----------------
def perform_ela(image):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    image.save(temp_file.name, "JPEG", quality=90)

    original = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    compressed = cv2.imread(temp_file.name)

    ela = cv2.absdiff(original, compressed)
    return np.clip(ela * 10, 0, 255).astype(np.uint8)

# ---------------- MAIN ----------------
if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)

    st.image(image, caption="Uploaded Certificate", use_container_width=True)

    # ---------------- METADATA ----------------
    try:
        exif = image._getexif()
        exif_data = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()} if exif else None
    except:
        exif_data = None

    # ---------------- OCR ----------------
    st.subheader("📝 OCR Extracted Text")
    text = extract_text(img_np)
    st.text_area("Detected Text", text, height=150)

    # ---------------- BLUR CHECK ----------------
    blur_score = blur_detection(img_np)
    if blur_score < 50:
        st.warning("⚠ Image may be blurred or screenshot")

    # ---------------- TEMPLATE MATCH ----------------
    if len(templates) == 0:
        st.error("No templates found")
        st.stop()

    best_score = 0
    best_template = None
    is_perfect_match = False

    for i, temp in enumerate(templates):

        temp_resized = cv2.resize(temp, (img_np.shape[1], img_np.shape[0]))
        score = compare_all(img_np, temp_resized)

        if score > best_score:
            best_score = score
            best_template = template_names[i]

        if score > 0.93:
            is_perfect_match = True

    # ---------------- ELA ----------------
    ela_img = perform_ela(image)
    ela_score = np.mean(ela_img)

    adaptive_threshold = np.mean(ela_img) + np.std(ela_img) * 2
    tampered = ela_score > adaptive_threshold

    # ---------------- FINAL SCORE (FIXED BLUR INTEGRATION) ----------------
    score = best_score * 100

    if is_perfect_match:
        tampered = False
        score = max(score, 93)

    if not exif_data:
        score -= 5

    # ✔ BLUR PENALTY (CORRECT FIX)
    if blur_score < 50:
        score -= 10

    if tampered:
        score -= 20

    if best_score < 0.7:
        score -= 35
    elif best_score < 0.85:
        score -= 15

    score = max(0, min(score, 100))

    # ---------------- CONFIDENCE BAR ----------------
    st.subheader("📊 Template Confidence")
    st.progress(float(best_score))
    st.write(f"Confidence Level: {best_score*100:.2f}%")

    # ---------------- RESULT ----------------
    st.divider()
    st.subheader("🎓 Certificate Verification Result")

    if score > 80:
        st.success("🟢 AUTHENTIC CERTIFICATE")
    elif score > 55:
        st.warning("🟡 SUSPICIOUS CERTIFICATE")
    else:
        st.error("🔴 FAKE / MODIFIED CERTIFICATE")

    # ---------------- METRICS ----------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Final Score", f"{score:.2f}%")

    with col2:
        st.metric("Best Template", best_template)

    with col3:
        st.metric("Tampering", "No" if not tampered else "Yes")

    # ---------------- FORENSIC VIEW ----------------
    st.divider()
    st.subheader("ELA-Analysis")

    c1, c2 = st.columns(2)

    with c1:
        st.write("Edge Analysis")
        st.image(cv2.Canny(img_np, 100, 200), use_container_width=True)

    with c2:
        st.write("ELA Heatmap")
        st.image(ela_img, use_container_width=True)

    # ---------------- AI VERDICT ----------------
    st.divider()
    st.subheader("🤖 AI Verdict")

    if score > 90:
        st.info("Highly trusted document structure")
    elif score > 70:
        st.info("Mostly consistent with known templates")
    elif score > 50:
        st.info("Mixed signals detected, review recommended")
    else:
        st.info("High probability of manipulation or mismatch")

    # ---------------- REPORT ----------------
    st.divider()
    st.subheader("📜 Final Report Card")

    with st.expander("View Full Analysis"):
        st.markdown(f"""
        - Template: {best_template}  
        - ORB + Edge Analysis: Applied  
        - ELA Detection: Adaptive  
        - Blur Score: {blur_score:.2f}  
        - Metadata: {'Yes' if exif_data else 'No'}  
        - Tampering: {tampered}  
        """)

    st.success("✔ Analysis Complete")

