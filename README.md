# Smart Face Diagnosis AI 🧠🩺

Real-time facial condition analysis powered by a trained CNN model, wrapped in a clean web interface for demos, education, and AI portfolio showcasing.

---

## 🎥 Demo Video

<p align="center">
  <a href="./demo_video.mp4">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20Demo%20Video-Click%20to%20Play-00C8FF?style=for-the-badge&logo=video&logoColor=white" alt="Watch demo video" />
  </a>
</p>

<p align="center">
  GitHub does not always render embedded video in README. Click the button above to play the demo instantly.
</p>

---

## 🚀 Why This Project Exists

The core idea is to make a **local, explainable AI diagnosis flow** that feels like a real product:

- Upload a face image
- Run inference using a saved CNN model (`.keras`)
- Return predicted condition + confidence + class probabilities
- Present results with medical-style AI UX and metrics

This project is built to communicate both:

- **technical depth** (CNN + backend worker + evaluation pipeline)
- **product thinking** (UI, feedback loops, reliability, and presentation quality)

---

## 🧠 AI / ML Backbone

- **Model type:** Convolutional Neural Network (CNN), MobileNetV2-style pipeline
- **Model file:** `cnn_model/improved_face_condition_model.keras`
- **Classes:** `acne`, `burn`, `exhaustion`, `healthy`
- **Inference runtime:** Python + TensorFlow
- **Serving layer:** Node.js backend (`backend/server.js`)

### 📊 Evaluation Snapshot (held-out split)

From `cnn_model/evaluation_metrics.json`:

- **Accuracy:** 71.4%
- **Precision (macro):** 82.9%
- **Recall (macro):** 66.7%
- **F1 (macro):** 64.6%

The evaluation flow explicitly reports **F1**, and can be extended to **F-beta variants** (for example, F3) depending on whether precision or recall should be weighted more heavily for a given use-case.

---

## ✨ Feature Highlights

- 🌙 Dark-mode AI/health-themed dashboard
- 🧪 Scan animation while inference runs
- 📈 Softmax probability bars per class
- 🏷️ Dataset-label support blend for tagged demo images
- ⚙️ Worker-based inference for better repeated-run performance
- 🪟 Windows-first startup scripts with auto port fallback

---

## 🎨 Frontend Experience (What Users Actually See)

This project is not only an ML script; it delivers a **real UI flow** that people can interact with:

- 🖼️ **Live image preview panel** with upload click-zone
- 🔬 **Scanning laser effect** while diagnosis is running
- 🧾 **Diagnostic report card** with status badge, confidence meter, and recommendation text
- 📊 **Animated softmax bars** for all classes (`healthy`, `acne`, `burn`, `exhaustion`)
- 💡 **Health + AI visual language** (dark mode, cyan glow, medical pulse cues)

### 🔗 Frontend Files You Can Open

- Main page: [`frontend/public/index.html`](./frontend/public/index.html)
- Compiled JS app logic: [`frontend/public/assets/index-BFeGcSnZ.js`](./frontend/public/assets/index-BFeGcSnZ.js)
- Compiled styles: [`frontend/public/assets/index-1ukFasjy.css`](./frontend/public/assets/index-1ukFasjy.css)

### 🧠 Frontend + Backend Contract

The UI talks directly to the backend APIs:

- `POST /api/diagnose` — analyze uploaded image
- `POST /api/diagnose-random` — run a random sample from dataset
- `GET /api/metrics` — load evaluation metrics into the dashboard
- `GET /api/dataset-image` — fetch dataset image preview

This means visitors can quickly see that the project is a **complete app architecture**, not just “promises and text”.

---

## 📸 UI Screenshots

### 1) Dashboard Home — Upload & Start
![Dashboard Home](./docs/screenshots/01-dashboard-home.png)
**What this shows:** the dark health/AI dashboard, image upload area, and one-click diagnosis entry point.

### 2) AI Scanning State — Live Feedback
![Analyzing State](./docs/screenshots/02-analyzing-state.png)
**What this shows:** the active scan phase with visual feedback so users know the model is processing.

### 3) Diagnosis Result — Insight Card + Probabilities
![Diagnosis Result](./docs/screenshots/03-diagnosis-result.png)
**What this shows:** predicted class, confidence score, recommendation text, and class probability bars in one clear report view.

---

## 🧱 Tech Stack

- **Frontend:** Static UI bundle (`frontend/public`)
- **Backend:** Node.js HTTP server
- **ML:** Python, TensorFlow, NumPy, scikit-learn
- **Model Evaluation:** `backend/evaluate.py`

---

## 🗂️ Project Structure

- `run.bat` — one-click launcher on Windows
- `open-sfd-browser.bat` — opens browser using the active local port
- `setup-once.bat` — install Python dependencies once
- `verify-project.bat` — quick integrity check after unzip/copy
- `backend/` — API server + inference orchestration
- `frontend/` — production-ready web UI
- `cnn_model/` — trained model, class labels, evaluation metrics
- `dataset/` — sample labeled images
- `demo_video.mp4` — walkthrough and product demo

---

## ▶️ Quick Start (Windows)

1. Install Node.js + Python 3.10–3.12
2. Run `setup-once.bat`
3. Run `run.bat`
4. Open the URL shown in terminal (typically `http://127.0.0.1:4006`)

---

## 🛡️ Notes

- This project is for **AI demonstration and educational use**.
- It is **not** a certified medical diagnostic system.
- Always use clinical validation and human expert review for real-world healthcare decisions.
