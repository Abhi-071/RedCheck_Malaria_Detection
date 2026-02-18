# 🔬 MalariaAI — Clinical Detection System

pip install flask
pip install tensorflow

An AI-powered malaria detection web application that analyses blood smear images using a trained Convolutional Neural Network (CNN), generates Grad-CAM visual explanations, delivers WHO treatment protocols, and maintains a complete patient records system.

---

## 📸 Features

- **CNN-Based Detection** — Classifies blood smear images as *Malaria Detected* or *No Malaria Detected* with probability scores
- **Grad-CAM Visualisation** — Highlights the regions of the smear image that drove the model's prediction
- **Severity Scoring** — Classifies outcomes as `HIGH`, `MEDIUM`, `CLEAR`, or `LOW RISK` based on model confidence and clinical risk factors
- **Clinical Risk Assessment** — Weighted scoring across 10 clinical risk factors (travel history, fever duration, splenomegaly, etc.)
- **WHO Treatment Protocols** — Per-severity treatment steps following WHO malaria guidelines
- **Differential Diagnosis** — Lists clinically relevant alternative diagnoses for each outcome
- **AI Clinical Advisor** — Optional Anthropic-powered AI prescription and clinical summary
- **Patient History** — Searchable, filterable timeline of all past diagnoses with per-severity analytics and case distribution charts

---

## 🗂️ Project Structure

```
malaria-ai/
│
├── app.py                  # Flask application — routes, clinical logic, Grad-CAM
├── predict.py              # Model inference — loads CNN, returns diagnosis & probabilities
├── malaria_cnn.h5          # Trained Keras CNN model (not included — see below)
├── patient_records.csv     # Auto-generated patient history file
│
├── templates/
│   ├── home.html           # Landing page with live statistics
│   ├── detect.html         # Main analysis interface
│   ├── _result.html        # Partial — rendered result card (HTMX/fetch)
│  
│   └── features.html       # Feature overview page
│
└── static/
    └── style.css           # Global stylesheet
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/malaria-ai.git
cd malaria-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install flask tensorflow pillow numpy anthropic
```

### 4. Add your trained model

Place your trained Keras model file in the project root:

```
malaria_cnn.h5
```

The model should accept `(1, 64, 64, 3)` float32 inputs normalised to `[0, 1]` and output a two-class softmax: `[parasitized_prob, uninfected_prob]`.

> **Don't have a model?** The [NIH Cell Image Library Malaria Dataset](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-databank.html) is a standard public dataset for training.


## 🚀 Running the App

```bash
python app.py
```

The app will start. Open your browser and navigate to:

```
http://localhost:5000
```

---

## 🧭 Usage

1. **Home** (`/`) — View overall detection statistics at a glance
2. **Detect** (`/detect`) — Upload a blood smear image, fill in patient details, select clinical risk factors, and run analysis
3. **Results** — View diagnosis, confidence scores, Grad-CAM map, severity, WHO protocol steps, differential diagnoses, and referral recommendation


---

## 🔌 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Home page |
| `GET` | `/detect` | Detection interface |
| `POST` | `/analyze` | Run inference on uploaded image; returns rendered HTML partial |

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| Input size | 64 × 64 × 3 (RGB) |
| Output | 2-class softmax `[parasitized, uninfected]` |
| Format | Keras `.h5` |
| Normalisation | Divide by 255.0 |

---

## ⚠️ Clinical Disclaimer

This tool is intended as a **decision support aid only**. It is not a substitute for professional medical diagnosis. All results must be interpreted by a qualified clinician in conjunction with clinical findings, patient history, and laboratory confirmation. Do not make treatment decisions based solely on AI output.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
