# 🧠 AI-Powered Skill Assessment & Learning Plan Agent

A conversational AI agent that takes a Job Description and candidate Resume,
assesses real proficiency on each required skill, identifies gaps, and generates
a personalised learning plan with curated resources and time estimates.

## 🚀 Live Demo
[Click here to open the app](YOUR_STREAMLIT_URL_HERE)

## 📹 Demo Video
[Watch the demo](https://drive.google.com/file/d/1Lpn8Sxlng7-GF57EX9TcLD0lExjutld8/view?usp=sharing)

## ✨ Features
- 📄 PDF Resume Upload or paste text
- 🔍 AI-powered skill extraction from JD + Resume
- 🤖 Conversational skill assessment (3 questions per skill)
- 📊 Adaptive questioning (harder/easier based on score)
- 🕸️ Radar chart visualisation of skill scores
- 🔴 Gap analysis — Missing / Weak / Moderate / Strong
- 🏆 Hiring recommendation (Strong Hire / Hire / Maybe / No Hire)
- 📚 Personalised learning plan with curated resources
- ⏱️ Time-boxed interview (120s per question)
- 📥 Export report as PDF
- 💾 Save session as JSON
- 👤 Candidate + Recruiter mode toggle

## 🛠️ Tech Stack
- **Frontend/UI**: Streamlit
- **LLM**: LLaMA 3.3 70B via Groq API
- **PDF Parsing**: pdfplumber
- **Visualisation**: Matplotlib (radar chart)
- **PDF Export**: ReportLab
- **Skill Matching**: Fuzzy matching (difflib)

## ⚙️ Local Setup

### 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ai-skill-assessment.git
cd ai-skill-assessment

### 2. Install dependencies
pip install -r requirements.txt

### 3. Add your API key
Create a .env file
GROQ_API_KEY=your_api_key_here
Get a free key at: https://console.groq.com/keys

### 4. Run the app
streamlit run app.py

Open http://localhost:8501 in your browser.

## 🏗️ Architecture
![Architecture Diagram](architecture.png)

## 🧠 Scoring & Logic

### Skill Extraction
- LLaMA 3.3 70B extracts technical skills from JD and Resume as structured lists
- Fuzzy matching (difflib SequenceMatcher, threshold 0.72) handles variations
  like "React.js" vs "ReactJS"

### Interview Flow
- 3 questions per matched skill: Easy → Medium → Hard
- Adaptive logic:
  - Score ≥ 7 → harder next question
  - Score 4–6 → advance normally
  - Score < 4 → repeat same level

### Scoring
- Each answer scored 0–10 by LLM with structured feedback
- Gap thresholds: 0–3 Weak | 4–7 Moderate | 8–10 Strong

### Hiring Recommendation
- LLM analyses all skill scores + missing skills
- Returns: Strong Hire / Hire / Maybe / No Hire with confidence % and reasoning

## 📂 Sample Inputs & Outputs
See the `sample_input/` and `sample_output/` folders.

## 👤 Author
Chillarige Sai Dedeepya
GitHub: saidedeepya78