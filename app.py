"""
MalariaAI Clinical Detection System v5.0 — Flask Edition
Features: CNN Detection, Grad-CAM, AI Clinical Advisor, Patient History, WHO Protocols
"""

import os, io, base64, csv, tempfile, traceback, json
from datetime import datetime, date
from flask import Flask, render_template, request, jsonify, redirect, url_for
import numpy as np
from PIL import Image
from predict import predict_image

# ── TF / Grad-CAM ──
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model, Model
    _model = load_model("malaria_cnn.h5")
    MODEL_LOADED = True
    print("[OK] malaria_cnn.h5 loaded.")
except Exception as e:
    print(f"[WARN] Model: {e}")
    _model = None
    MODEL_LOADED = False

# ── Anthropic for AI Advisor ──
try:
    import anthropic
    _anthropic = anthropic.Anthropic()
    ANTHROPIC_OK = True
    print("[OK] Anthropic client ready.")
except Exception as e:
    print(f"[WARN] Anthropic: {e}  →  pip install anthropic")
    _anthropic = None
    ANTHROPIC_OK = False

app = Flask(__name__)
app.secret_key = "malariaai_v5_secret"

CSV_PATH = "patient_records.csv"
IMG_SIZE  = 64
CSV_COLS  = [
    "Timestamp","Patient Name","Patient ID","Age","Gender",
    "Diagnosis","Severity","Confidence (%)","Parasitized (%)","Uninfected (%)",
    "Risk Score","Doctor Notes","Recommendation","AI Prescription"
]

# ────────────────────────────────────────────
# CLINICAL DATA
# ────────────────────────────────────────────
WHO_PROTOCOL = {
    "HIGH": [
        ("Immediate IV Artesunate",   "First-line WHO treatment for severe malaria. 2.4 mg/kg IV at 0, 12, 24 hrs then daily."),
        ("Blood Glucose Monitoring",  "Check every 4 hours. Hypoglycaemia is common in severe malaria."),
        ("Renal & Hepatic Function",  "Monitor urine output, creatinine, bilirubin. Watch for acute kidney injury."),
        ("Neurological Assessment",   "Check for cerebral malaria: seizures, altered consciousness, GCS score."),
        ("ICU Admission",             "Admit to ICU or high-dependency unit. Initiate supportive care protocol."),
        ("Follow-up Smear at 72 hrs", "Repeat thick blood smear to assess parasite clearance rate."),
    ],
    "MEDIUM": [
        ("Oral Artemether-Lumefantrine","6-dose regimen over 3 days. Weight-based dosing per WHO guidelines."),
        ("Antipyretics",               "Paracetamol for fever management. Avoid aspirin in children."),
        ("Hydration",                  "Ensure adequate oral fluid intake. IV fluids if vomiting persists."),
        ("CBC & Liver Function Test",  "Baseline haematology to assess anaemia and organ involvement."),
        ("Follow-up Smear at 48 hrs",  "Confirm treatment response with repeat peripheral smear."),
    ],
    "CLEAR": [
        ("No Antimalarial Required",   "Current smear shows no evidence of Plasmodium infection."),
        ("Symptomatic Treatment",      "Treat presenting symptoms (fever, myalgia) with supportive care."),
        ("Repeat Smear if Symptomatic","If fever persists beyond 48 hrs, repeat thick and thin blood smear."),
        ("Differential Workup",        "Consider other causes: dengue, typhoid, viral fever, bacteraemia."),
    ],
    "LOW RISK": [
        ("Watchful Waiting",      "Borderline confidence score. Clinical correlation strongly advised."),
        ("Repeat Test in 24 hrs", "Perform repeat smear with fresh sample, preferably during febrile episode."),
        ("Rapid Diagnostic Test", "Cross-check with malaria RDT for antigen confirmation."),
        ("Empirical Treatment",   "Based on clinical picture, physician may consider empirical therapy."),
    ],
}

DIFF_DX = {
    "Malaria Detected": [
        ("Babesiosis","#e74c3c","Intraerythrocytic parasite, similar ring forms on smear"),
        ("Dengue Fever","#e67e22","Thrombocytopenia, no parasites on smear"),
        ("Typhoid Fever","#f39c12","Widal test positive, rose spots, relative bradycardia"),
        ("Leptospirosis","#e74c3c","Jaundice, renal failure, exposure history"),
        ("Viral Haemorrhagic","#c0392b","Haemorrhagic signs, no smear parasites"),
        ("Septicaemia","#d35400","Blood cultures positive, no malarial parasites"),
    ],
    "No Malaria Detected": [
        ("Dengue","#e67e22","Platelet drop, positive NS1 antigen, serology"),
        ("Viral Fever","#2980b9","Influenza/arbovirus, self-limiting, supportive care"),
        ("Typhoid","#f39c12","Salmonella typhi, culture/Widal confirmation"),
        ("UTI/Bacteraemia","#8e44ad","Urine culture, blood culture if systemic signs"),
        ("Anaemia","#1abc9c","Iron studies, B12/folate, haematology consult"),
        ("Drug Fever","#e74c3c","Review current medications, drug timeline correlation"),
    ],
}

REFER_LOGIC = {
    "HIGH":     ("ADMIT TO HOSPITAL",       "refer-admit","🚨","Immediate hospital admission required. Initiate IV artesunate. Alert ICU. Do NOT discharge."),
    "MEDIUM":   ("OBSERVATION & TREATMENT", "refer-obs",  "⚠️","Admit for 24-hour observation. Start oral ACT. Reassess at 6 and 24 hours."),
    "CLEAR":    ("DISCHARGE WITH ADVICE",   "refer-dc",   "✅","Safe to discharge. Provide fever management advice. Return if fever persists beyond 48 hrs."),
    "LOW RISK": ("OBSERVATION RECOMMENDED", "refer-obs",  "🔍","Borderline result. Recommend 12-hour observation. Repeat smear before discharge."),
}

RISK_FACTORS = [
    ("recent_travel",    "Recent travel to malaria-endemic region"),
    ("fever_3days",      "Fever > 3 consecutive days"),
    ("rigors",           "Chills or rigors"),
    ("night_sweats",     "Night sweats"),
    ("headache",         "Severe headache"),
    ("nausea_vomit",     "Nausea / vomiting"),
    ("splenomegaly",     "Splenomegaly / LUQ tenderness"),
    ("prior_malaria",    "Prior history of malaria"),
    ("no_prophylaxis",   "No malaria prophylaxis during travel"),
    ("mosquito_exposure","High mosquito exposure"),
]

RISK_WEIGHTS = {
    "recent_travel":3,"fever_3days":2,"rigors":2,"night_sweats":1,
    "headache":1,"nausea_vomit":1,"splenomegaly":2,"prior_malaria":1,
    "no_prophylaxis":2,"mosquito_exposure":1,
}

# ────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────

def get_severity(diagnosis, confidence, risk_score=0):
    if diagnosis == "Malaria Detected":
        return ("HIGH","sev-high") if (confidence>=0.85 or risk_score>=8) else ("MEDIUM","sev-medium")
    else:
        return ("CLEAR","sev-clear") if (confidence>=0.85 and risk_score<6) else ("LOW RISK","sev-medium")

def compute_risk(flags):
    return sum(RISK_WEIGHTS.get(k,1) for k in flags)

def load_records():
    if not os.path.exists(CSV_PATH): return []
    try:
        with open(CSV_PATH, newline='', encoding='utf-8') as f:
            return list(reversed(list(csv.DictReader(f))))
    except: return []

def save_record(row):
    exists = os.path.exists(CSV_PATH)
    with open(CSV_PATH,'a',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        if not exists: w.writeheader()
        w.writerow(row)

def get_stats():
    recs  = load_records()
    total = len(recs)
    pos   = sum(1 for r in recs if r.get("Diagnosis")=="Malaria Detected")
    today_s = date.today().strftime("%Y-%m-%d")
    today = sum(1 for r in recs if r.get("Timestamp","").startswith(today_s))
    return {"total":total,"positive":pos,"det_rate":f"{pos/total*100:.0f}%" if total else "N/A","today":today}

def arr_to_b64(arr):
    if arr is None: return None
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def generate_gradcam(img_path, mdl):
    if mdl is None: return None, None
    try:
        last_conv = next((l.name for l in reversed(mdl.layers) if 'conv' in l.name.lower()),None)
        if not last_conv: return None, None
        gm = Model(inputs=mdl.inputs, outputs=[mdl.get_layer(last_conv).output, mdl.output])
        pil = Image.open(img_path).convert("RGB").resize((IMG_SIZE,IMG_SIZE))
        orig = np.array(pil)
        inp  = np.reshape(orig.astype("float32")/255.0,(1,IMG_SIZE,IMG_SIZE,3))
        with tf.GradientTape() as tape:
            co, preds = gm(inp); loss = preds[:,0]
        grads  = tape.gradient(loss,co)
        pooled = tf.reduce_mean(grads,axis=(0,1,2))
        hm     = tf.squeeze(co[0] @ pooled[...,tf.newaxis]).numpy()
        hm     = np.maximum(hm,0)/(np.max(hm)+1e-8)
        hm_up  = np.array(Image.fromarray((hm*255).astype(np.uint8)).resize((IMG_SIZE,IMG_SIZE),Image.LANCZOS))
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        hm_c   = (plt.get_cmap('jet')(hm_up/255.0)[:,:,:3]*255).astype(np.uint8)
        overlay= (orig*0.5+hm_c*0.5).astype(np.uint8)
        plt.close('all')
        return orig, overlay
    except Exception as e:
        print(f"[WARN] Grad-CAM: {e}"); return None,None

def build_ai_prompt(patient_name, age, gender, diagnosis, confidence, severity,
                     risk_score, risk_flags, p_prob, u_prob, doctor_notes):
    flags_str = ", ".join(risk_flags) if risk_flags else "none reported"
    return f"""You are a senior clinical physician and malaria specialist. A patient has been assessed using an AI-powered CNN blood smear analysis system. Provide a comprehensive, structured clinical prescription and management plan.

PATIENT DETAILS:
- Name: {patient_name}
- Age: {age} years | Gender: {gender}
- Diagnosis: {diagnosis}
- Model Confidence: {confidence*100:.1f}%
- Severity: {severity}
- Parasitized Probability: {p_prob*100:.1f}%
- Uninfected Probability: {u_prob*100:.1f}%
- Clinical Risk Score: {risk_score}/16
- Active Risk Factors: {flags_str}
- Physician Notes: {doctor_notes or 'None'}

Provide a detailed clinical response in this EXACT JSON format (no markdown, pure JSON):
{{
  "summary": "2-3 sentence clinical summary of the case",
  "immediate_actions": ["action1", "action2", "action3"],
  "medications": [
    {{
      "name": "Drug name",
      "dose": "Exact dose",
      "route": "Oral/IV/IM",
      "frequency": "Frequency",
      "duration": "Duration",
      "notes": "Important clinical notes"
    }}
  ],
  "investigations": ["test1", "test2"],
  "monitoring": ["parameter1", "parameter2"],
  "patient_education": ["point1", "point2"],
  "follow_up": "Follow-up instruction",
  "warning_signs": ["sign1", "sign2"],
  "prognosis": "Brief prognosis statement",
  "confidence_note": "Clinical note about AI confidence level"
}}"""

def get_ai_prescription(patient_name, age, gender, diagnosis, confidence, severity,
                          risk_score, risk_flags, p_prob, u_prob, doctor_notes):
    if not ANTHROPIC_OK:
        return build_fallback_prescription(diagnosis, severity, age)
    try:
        prompt = build_ai_prompt(patient_name, age, gender, diagnosis, confidence,
                                  severity, risk_score, risk_flags, p_prob, u_prob, doctor_notes)
        msg = _anthropic.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{"role":"user","content":prompt}]
        )
        raw = msg.content[0].text.strip()
        # Strip any markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"): raw = raw[4:]
        return json.loads(raw.strip())
    except Exception as e:
        print(f"[WARN] AI prescription failed: {e}")
        return build_fallback_prescription(diagnosis, severity, age)

def build_fallback_prescription(diagnosis, severity, age):
    """Fallback when Anthropic API unavailable."""
    age_int = int(age) if str(age).isdigit() else 25
    if diagnosis == "Malaria Detected":
        if severity == "HIGH":
            meds = [{"name":"Artesunate","dose":"2.4 mg/kg","route":"IV","frequency":"At 0, 12, 24h then daily","duration":"Until oral tolerated","notes":"First-line WHO severe malaria treatment"},
                    {"name":"Doxycycline","dose":"100 mg","route":"Oral","frequency":"Twice daily","duration":"7 days (after IV artesunate)","notes":"Complete the course once oral medications tolerated"}]
        else:
            meds = [{"name":"Artemether-Lumefantrine (Coartem)","dose":"4 tablets (80/480mg)" if age_int>14 else "2 tablets","route":"Oral","frequency":"Twice daily","duration":"3 days (6 doses)","notes":"Take with food or milk for better absorption"},
                    {"name":"Paracetamol","dose":"500-1000 mg","route":"Oral","frequency":"Every 6 hours as needed","duration":"As required","notes":"For fever and pain relief. Max 4g/day"}]
    else:
        meds = [{"name":"Paracetamol","dose":"500-1000 mg","route":"Oral","frequency":"Every 6 hours as needed","duration":"3-5 days","notes":"Symptomatic relief for fever"},
                {"name":"ORS (Oral Rehydration Salts)","dose":"200-400 ml","route":"Oral","frequency":"After each loose stool","duration":"Until symptoms resolve","notes":"Maintain hydration"}]
    return {
        "summary": f"Patient presents with {'confirmed malaria infection' if 'Detected' in diagnosis else 'no evidence of malaria on current smear'}. Severity classified as {severity} based on model confidence and clinical risk factors.",
        "immediate_actions": ["Ensure IV access if HIGH severity","Check vital signs","Obtain baseline bloods (FBC, LFT, RFT, blood glucose)"] if severity=="HIGH" else ["Check vital signs","Ensure oral hydration","Baseline FBC if febrile"],
        "medications": meds,
        "investigations": ["Full Blood Count","Liver Function Tests","Renal Function Tests","Blood glucose","Thick & thin blood smear (confirm)"],
        "monitoring": ["Temperature every 4 hours","Urine output","Blood glucose (severe cases)","Parasite clearance at 48h"],
        "patient_education": ["Complete the full course of medication","Return immediately if symptoms worsen","Use insecticide-treated bed nets","Avoid self-medication"],
        "follow_up": "Review in 48 hours with repeat blood smear to confirm parasite clearance.",
        "warning_signs": ["High fever > 39.5°C","Altered consciousness or confusion","Unable to take oral medications","Signs of respiratory distress"],
        "prognosis": f"{'With prompt treatment, prognosis is good. Monitor closely for complications.' if 'Detected' in diagnosis else 'Good. No malaria detected. Investigate alternative causes if symptoms persist.'}",
        "confidence_note": f"AI model confidence {' is high — diagnosis reliable' if 'Detected' in diagnosis else ' — clinical correlation recommended for borderline cases'}."
    }

# ────────────────────────────────────────────
# ROUTES
# ────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html", stats=get_stats())

@app.route("/detect")
def detect():
    return render_template("detect.html",
        risk_factors=RISK_FACTORS, who_protocols=WHO_PROTOCOL,
        diff_dx=DIFF_DX, records=load_records())

@app.route("/history")
def history():
    records = load_records()
    stats   = get_stats()
    # Analytics
    pos  = [r for r in records if r.get("Diagnosis")=="Malaria Detected"]
    neg  = [r for r in records if r.get("Diagnosis")!="Malaria Detected"]
    sevs = {}
    for r in records:
        s = r.get("Severity","—")
        sevs[s] = sevs.get(s,0)+1
    return render_template("history.html",
        records=records, stats=stats, pos_count=len(pos),
        neg_count=len(neg), severity_counts=sevs)

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        patient_name = request.form.get("patient_name","").strip()
        patient_age  = request.form.get("patient_age","0")
        patient_id   = request.form.get("patient_id","").strip()
        gender       = request.form.get("gender","Male")
        doctor_notes = request.form.get("doctor_notes","").strip()
        risk_flags   = request.form.getlist("risk_flags")

        if not patient_name:
            return jsonify({"error":"Patient name is required."})

        img = request.files.get("image")
        if not img or not img.filename:
            return jsonify({"error":"Please upload a blood smear image."})

        ext = os.path.splitext(img.filename)[1] or ".png"
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=ext)
        try:
            with os.fdopen(tmp_fd,'wb') as f: img.save(f)
            diagnosis, confidence, p_prob, u_prob = predict_image(tmp_path)
            risk_score = compute_risk(risk_flags)
            severity, sev_cls = get_severity(diagnosis, confidence, risk_score)
            risk_level = "HIGH" if risk_score>=8 else ("MEDIUM" if risk_score>=4 else "LOW")
            refer_title, refer_cls, refer_icon, refer_body = REFER_LOGIC[severity]
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            orig_arr, gcam_arr = generate_gradcam(tmp_path, _model)
            orig_b64 = arr_to_b64(orig_arr)
            gcam_b64 = arr_to_b64(gcam_arr)
        finally:
            try: os.unlink(tmp_path)
            except: pass

        # AI prescription
        ai_rx = get_ai_prescription(
            patient_name, patient_age, gender, diagnosis, confidence,
            severity, risk_score, risk_flags, p_prob, u_prob, doctor_notes
        )

        result = dict(
            diagnosis=diagnosis, confidence=confidence, p_prob=p_prob, u_prob=u_prob,
            severity=severity, sev_cls=sev_cls, diagnosed="Detected" in diagnosis,
            risk_score=risk_score, risk_level=risk_level,
            refer_title=refer_title, refer_cls=refer_cls,
            refer_icon=refer_icon, refer_body=refer_body,
            orig_b64=orig_b64, gcam_b64=gcam_b64, now=now,
            patient_name=patient_name, patient_id=patient_id,
            patient_age=patient_age, gender=gender,
            doctor_notes=doctor_notes, ai_rx=ai_rx,
        )
        html = render_template("_result.html",
            result=result, who_protocols=WHO_PROTOCOL, diff_dx=DIFF_DX)
        return jsonify({"html":html, "severity":severity, "diagnosis":diagnosis})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error":f"Analysis failed: {str(e)}"})


@app.route("/save_record", methods=["POST"])
def save_record_route():
    try:
        ai_rx_raw = request.form.get("ai_prescription","")
        row = {
            "Timestamp":       request.form.get("timestamp",""),
            "Patient Name":    request.form.get("patient_name",""),
            "Patient ID":      request.form.get("patient_id","N/A") or "N/A",
            "Age":             request.form.get("age",""),
            "Gender":          request.form.get("gender",""),
            "Diagnosis":       request.form.get("diagnosis",""),
            "Severity":        request.form.get("severity",""),
            "Confidence (%)":  round(float(request.form.get("confidence",0))*100,2),
            "Parasitized (%)": round(float(request.form.get("p_prob",0))*100,2),
            "Uninfected (%)":  round(float(request.form.get("u_prob",0))*100,2),
            "Risk Score":      request.form.get("risk_score","0"),
            "Doctor Notes":    request.form.get("doctor_notes",""),
            "Recommendation":  request.form.get("recommendation",""),
            "AI Prescription": ai_rx_raw[:500] if ai_rx_raw else "",
        }
        save_record(row)
        return jsonify({"success":True})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success":False,"error":str(e)})


@app.route("/delete_record", methods=["POST"])
def delete_record():
    try:
        ts = request.form.get("timestamp","")
        pid = request.form.get("patient_id","")
        if not os.path.exists(CSV_PATH):
            return jsonify({"success":False,"error":"No records file"})
        with open(CSV_PATH,newline='',encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        rows = [r for r in rows if not (r.get("Timestamp")==ts and r.get("Patient ID")==pid)]
        with open(CSV_PATH,'w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f,fieldnames=CSV_COLS); w.writeheader(); w.writerows(rows)
        return jsonify({"success":True})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success":False,"error":str(e)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)


@app.route("/export_csv")
def export_csv():
    from flask import Response
    if not os.path.exists(CSV_PATH):
        return "No records found", 404
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        data = f.read()
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=malaria_records_{date.today()}.csv"}
    )