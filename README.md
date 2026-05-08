# AI CAD Validation System

An AI-powered CAD validation platform built using FreeCAD, Machine Learning, LLMs, and Automation to detect weak or risky geometries in real time.

---

# 🚀 Features

- Real-time CAD validation inside FreeCAD
- AI Validate button integration
- Risk score generation
- PASS / REVIEW / FAIL classification
- Geometry anomaly detection using Isolation Forest
- LLM-based engineering explanation
- n8n automation workflow
- Groq / OpenRouter LLM support
- Explainable AI suggestions
- Real-time UI feedback

---

# 🧠 Problem Statement

Traditional CAD systems only verify mathematical topology and do not evaluate real-world structural weaknesses.

Example:
- A very thin and tall rod may pass CAD validation mathematically
- But it can fail physically during manufacturing or 3D printing

This project bridges the gap between:
- mathematical validation
- engineering reasoning
- AI-based explainability

---

# 🏗️ System Architecture

```text
FreeCAD
   ↓
Feature Extraction
   ↓
FastAPI Backend
   ↓
Isolation Forest (ML)
   ↓
LLM Reasoning Engine
   ↓
Result Generation
   ↓
FreeCAD UI Output
```

---

# 🔍 Solution Approaches

## 1. FreeCAD + ML + LLM Integration

### Workflow
- User selects geometry in FreeCAD
- AI Validate button extracts geometry features
- Isolation Forest detects anomalies
- LLM explains detected problems
- Output displayed inside FreeCAD

### Features Extracted
- Volume
- Surface Area
- Bounding Box
- Aspect Ratios
- Face Count
- Edge Count
- Vertex Count

---

## 2. n8n + LLM Automation

### Workflow
- Geometry metadata sent via webhook
- n8n orchestrates workflow
- Groq / LLaMA model analyzes geometry
- AI generates issue explanation and fixes
- Result returned automatically

---

# 🧠 AI Models Used

## Isolation Forest
Used for:
- anomaly detection
- unusual geometry identification
- unsupervised learning

## LLM (Groq / OpenRouter)
Used for:
- engineering reasoning
- issue explanation
- suggested fixes
- human-readable output

---

# ⚡ Validation Categories

| Status | Meaning |
|---|---|
| PASS | Safe geometry |
| REVIEW | Moderate risk |
| FAIL | High-risk geometry |

---

# 🧪 Example Test Cases

## Test Case A – Thin Slender Rod
- FreeCAD: mathematically valid
- ML: anomaly detected
- LLM: explains structural weakness

## Test Case B – Open Shell Geometry
- Missing face detected
- Invalid topology identified
- Validation failed

---

# 💻 Technologies Used

- FreeCAD
- Python
- FastAPI
- Scikit-learn
- Isolation Forest
- OpenRouter API
- Groq API
- n8n
- Docker
- VS Code

---

# 📦 Installation

## Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-cad-validation.git
```

---

## Create Virtual Environment

```bash
python -m venv .venv
```

---

## Activate Environment

### Windows

```bash
.venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create `.env` file:

```env
OPENROUTER_API_KEY=your_api_key
OPENROUTER_MODEL=deepseek/deepseek-chat-v3-0324:free
OPENROUTER_SITE_URL=http://127.0.0.1:8000
OPENROUTER_APP_NAME=AI CAD Validation System
```

---

# ▶️ Run Backend

```bash
uvicorn backend.main:app --reload
```

---

# 📊 Key Innovations

- Hybrid AI architecture (ML + LLM)
- Real-time CAD validation
- Explainable AI for geometry analysis
- Automation support with n8n
- Lightweight and cost-efficient deployment
- Predictive CAD validation approach

---

# 📈 Future Scope

- Local LLM integration (Ollama / LM Studio)
- Auto-fixing geometry using AI
- Integration with SolidWorks / Fusion 360
- Advanced stress & thermal validation
- Cloud + Enterprise deployment

---

# 💰 Estimated MVP Cost

| Component | Cost |
|---|---|
| API & Infrastructure | $50 |
| n8n Hosting | $0 |
| Hardware | $0 |
| Software Assets | $200 |
| Marketing | $250 |

### Total Estimated Cost:
# 💵 $500–700

---

# 📜 License

This project is for educational and research purposes.

---

# 👨‍💻 Author

Shivam Rajput  
AI-Powered CAD Validation System Project
