 app.py

from flask import Flask, request, jsonify
import cv2
import pytesseract
import numpy as np
from PIL import Image, ExifTags
import os

# 🔥 Tesseract path (IMPORTANT)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- OCR ----------------
def extract_text(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return ""

    text = pytesseract.image_to_string(img, config="--psm 6")
    return text


# ---------------- RULE CHECK ----------------
def check_rules(text):
    issues = []

    if not text:
        issues.append("No text extracted")
        return issues

    if "2027" in text or "2030" in text:
        issues.append("Future date detected")

    if "certificate" not in text.lower():
        issues.append("Missing keyword 'certificate'")

    if len(text.strip()) < 50:
        issues.append("Too little content")

    return issues


# ---------------- TEMPLATE MATCH ----------------
def template_match(input_path, template_path="template.jpg"):
    img = cv2.imread(input_path, 0)
    template = cv2.imread(template_path, 0)

    if img is None or template is None:
        return 1.0

    template = cv2.resize(template, (img.shape[1], img.shape[0]))

    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


# ---------------- EDGE DETECTION ----------------
def detect_edges(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)

    return np.mean(edges)


# ---------------- METADATA CHECK ----------------
def metadata_check(image_path):
    issues = []

    try:
        image = Image.open(image_path)
        exif = image._getexif()

        if exif:
            for tag, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag, tag)
                if "Software" in str(tag_name):
                    issues.append("Edited using software metadata found")
        else:
            issues.append("No EXIF metadata found")

    except:
        issues.append("Metadata not readable")

    return issues


# ---------------- FINAL DECISION ----------------
def final_decision(rule_issues, template_score, edge_score, metadata_issues):
    score = 0
    reasons = []

    if rule_issues:
        score += 25
        reasons.extend(rule_issues)

    if template_score < 0.5:
        score += 30
        reasons.append("Template mismatch detected")

    if edge_score > 20:
        score += 20
        reasons.append("Edge inconsistency detected")

    if metadata_issues:
        score += 15
        reasons.extend(metadata_issues)

    if score > 60:
        status = "❌ Likely Fake"
    elif score > 30:
        status = "⚠️ Suspicious"
    else:
        status = "✅ Authentic"

    return status, score, reasons


# ---------------- API ----------------
@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # OCR
    text = extract_text(filepath)

    # Analysis
    rule_issues = check_rules(text)
    template_score = template_match(filepath)
    edge_score = detect_edges(filepath)
    metadata_issues = metadata_check(filepath)

    status, score, reasons = final_decision(
        rule_issues, template_score, edge_score, metadata_issues
    )

    return jsonify({
        "status": status,
        "confidence_score": score,
        "extracted_text": text,
        "issues": reasons
    })


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)


