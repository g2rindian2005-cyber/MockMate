# MockMate — Interview from Your Resume

## 🚀 Live Demo

**Try it live: https://mock-mate-three-alpha.vercel.app**

Upload your original resume PDF and give a real AI voice interview with
Priya — questions only from your resume, rubric scoring, correct-answer
feedback, hiring recommendation and a 30-day learning roadmap.

Upload your resume, and Priya (the AI interviewer) asks you questions from
your own resume, listens to your answers, and gives feedback and a report card.

**Current stage: Phase 3 — Real AI Interview.**
Phase 2 (real resume parsing) + Phase 3 (AI interview with voice, feedback,
follow-up questions, report card, saved to SQLite).

Created by Gokul Rathod.

## How to run on Windows (simple steps)

1. Install Python from https://www.python.org/downloads/
   - IMPORTANT: during install, tick **"Add Python to PATH"**.
2. Unzip this folder anywhere, for example `Desktop\mockmate`.
3. Double-click **`run_mockmate.bat`**.
   - First time: it creates a virtual environment and installs packages.
     This takes 1-2 minutes. Please wait.
4. Your browser opens automatically at **http://127.0.0.1:8000**
5. Drag your resume PDF onto the page. See your extracted profile.
6. Choose role, level, language, questions and Voice/Text mode.
   Click **Start Interview**. Priya will speak the question; answer by
   speaking (allow microphone permission) or typing.
7. After every answer you get a score, feedback and a model answer.
   At the end you get a full report card.
8. To stop: press **Ctrl+C** in the black window, or close it.

## Real AI vs Demo brain (important)

- **Without an API key**, the interview runs on the built-in **demo brain**
  (rule-based questions from your resume + keyword scoring). The page shows
  a yellow badge: "Demo brain — add a Gemini API key in .env for real AI".
  Everything works, but questions/feedback are template-based.
- **With a free Gemini API key**, Priya uses real AI: questions, follow-ups,
  feedback and model answers are generated from your resume and your answers.
  The badge turns green: "Real AI connected".

### Get your FREE Gemini API key (2 minutes)

1. Open **https://aistudio.google.com** and sign in with your Google account.
2. Click **"Get API key"** then **"Create API key"**.
3. Copy the key.
4. In the `mockmate` folder, copy **`.env.example`**, rename the copy to
   **`.env`**, open it in Notepad, and paste your key:
   `GEMINI_API_KEY=paste_your_key_here`
5. Save, close MockMate (Ctrl+C), and run `run_mockmate.bat` again.
   The badge should now say "Real AI connected".

**Safety rules:** Never share your API key with anyone. Never paste it in
chat. Never upload `.env` to GitHub (`.gitignore` already blocks it).


## Deploy free on Vercel (no card needed)

MockMate is ready for Vercel's free Hobby plan. No credit card is asked.

1. Open **https://vercel.com** and click **Sign Up** / **Log In**.
   Choose **Continue with GitHub** and allow access.
2. Click **Add New...** -> **Project**.
3. Find the **MockMate** repository and click **Import**.
   - Framework Preset: **Other** (Vercel reads `vercel.json` automatically).
   - Root Directory: leave it as `./` (do not change).
4. Before deploying, open **Environment Variables** and add:
   - Name: `GEMINI_API_KEY`
   - Value: your Gemini API key (same key as in your local `.env`).
   - This step is optional — without a key the site runs on the demo brain.
     You can also add it later in **Settings -> Environment Variables**,
     then redeploy.
5. Click **Deploy**. Wait 1-2 minutes.
6. Vercel gives you a live link like `https://mockmate-xxxx.vercel.app`.
   Open it, upload your resume, and start the interview.

Notes about the free Vercel deploy:

- The interview session travels with your browser (stateless), so it works
  on serverless hosting. Do not refresh the page in the middle of an
  interview, or you will have to start again.
- Interview history is **not saved permanently** on Vercel (the database
  file there is temporary). On your own computer, history is saved in
  `mockmate.db` as before.
- Every push to the GitHub `main` branch redeploys the site automatically.
- Never put your API key in code or GitHub — only in Vercel Environment
  Variables (online) or your local `.env` file.

## How to run manually (CMD / PowerShell)

```bat
cd mockmate
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000 in your browser.

## Project structure

```
mockmate/
  run_mockmate.bat      Double-click to run on Windows
  vercel.json           Free Vercel deploy config
  api/index.py          Vercel serverless entry point
  requirements.txt      Python packages
  .env.example          Copy to .env and add your Gemini key (optional)
  backend/
    main.py             FastAPI app (API + serves the frontend)
    parser.py           Resume parsing (sections, skills, regex)
    interview.py        Priya: Gemini AI + demo brain + SQLite saving
  frontend/
    index.html          Upload + profile + interview room + report card
  mockmate.db           Created automatically; finished interviews saved here
```

## API

- `GET  /api/health` — server check.
- `GET  /api/ai/status` — is real AI configured? (never shows the key)
- `POST /api/resume/parse` — upload PDF (form field `file`) -> profile JSON.
- `POST /api/interview/start` — {profile, role, level, language,
  question_count} -> session + greeting + first question.
- `POST /api/interview/answer` — {session_id, state, answer} -> feedback +
  updated state + next/follow-up question, or closing. The frontend holds
  the session state and sends it back each time (stateless, Vercel-safe).
- `POST /api/interview/report` — {session_id, state} -> report card JSON.
  (`GET /api/interview/report/{session_id}` still works for local runs.)
