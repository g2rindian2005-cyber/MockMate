"""MockMate Phase 3 — AI interview engine (Priya).

Real AI: Google Gemini API over HTTPS. The API key is read ONLY from the
GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable — never hardcoded,
never logged, never returned to the frontend.

No key? The interview still works with a built-in rule-based "demo brain"
(resume-based question templates + keyword scoring). The UI labels this
honestly as demo mode. We never fake AI claims.
"""
import json
import os
import re
import sqlite3
import time
import uuid

import httpx

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# On Vercel (serverless) only /tmp is writable, and it is wiped between
# invocations — history saving there is best-effort only. Locally the DB
# sits next to the project as before.
DB_PATH = ("/tmp/mockmate.db" if os.environ.get("VERCEL")
           else os.path.join(BASE_DIR, "mockmate.db"))
GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "{model}:generateContent")

SESSIONS = {}  # local-run cache only. The real session state travels with
# the client (see start/answer/report "state") so interviews also work on
# serverless hosting (Vercel) where server memory is not reliable.
STATE_VERSION = 1
MAX_STATE_BYTES = 1_000_000  # reject absurd/tampered state payloads


# ---------------------------------------------------------------- AI config
def api_key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def model_name():
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def ai_status():
    return {"ai_configured": bool(api_key()), "provider": "gemini",
            "model": model_name(),
            "mode": "real-ai" if api_key() else "demo-brain"}


# ------------------------------------------------------------- Gemini client
def _extract_json(text):
    """Robustly pull a JSON object out of model text."""
    if not text:
        raise ValueError("Empty AI response")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def parse_gemini_response(payload):
    """Extract structured JSON from a Gemini generateContent response."""
    candidates = payload.get("candidates") or []
    if not candidates:
        raise ValueError("AI returned no answer")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts)
    return _extract_json(text)


def gemini_json(prompt, timeout=18):
    """Call Gemini and return parsed JSON. Raises on any failure."""
    key = api_key()
    if not key:
        raise RuntimeError("No API key configured")
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7,
                             "responseMimeType": "application/json"},
    }
    # Try the configured model first, then fallbacks (older models get
    # retired / quota-limited; a retired model must not kill real AI).
    # Keep the chain short: Vercel functions cap at 60s, so 3 models x
    # 18s timeout is the most that fits with room to spare.
    models = [model_name()]
    for fallback in ("gemini-3.8-flash", "gemini-3.5-flash-lite"):
        if fallback not in models:
            models.append(fallback)
    models = models[:3]
    last_error = None
    for model in models:
        # 503 "high demand" spikes are common and temporary — retry the
        # same model once after a short pause before moving on.
        for attempt in range(2):
            try:
                resp = httpx.post(
                    GEMINI_URL.format(model=model), json=body,
                    headers={"x-goog-api-key": key,
                             "Content-Type": "application/json"},
                    timeout=timeout)
                if resp.status_code >= 400:
                    detail = ""
                    try:
                        detail = (resp.json().get("error") or {}).get(
                            "message", "")[:160]
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"HTTP {resp.status_code} {model}: {detail}")
                return parse_gemini_response(resp.json())
            except Exception as exc:  # noqa: BLE001 - retry / next model
                last_error = exc
                if attempt == 0 and ("HTTP 503" in str(exc)
                                     or "HTTP 429" in str(exc)):
                    time.sleep(3)
                    continue
                break
    raise last_error


# ------------------------------------------------------------------- prompts
def _profile_brief(p):
    skills = ((p.get("skills") or {}).get("all") or [])[:40]
    projects = [{"title": x.get("title"), "tech": x.get("tech"),
                 "bullets": (x.get("bullets") or [])[:4]}
                for x in (p.get("projects") or [])[:5]]
    exp = [{"role": x.get("role"), "company": x.get("company"),
            "dates": x.get("dates")} for x in (p.get("experience") or [])[:3]]
    return json.dumps({"name": p.get("name"), "title": p.get("title"),
                       "summary": (p.get("summary") or "")[:600],
                       "skills": skills, "projects": projects,
                       "experience": exp,
                       "education": [e.get("text") for e in
                                     (p.get("education") or [])[:3]]},
                      ensure_ascii=False)


def _lang_rule(language):
    if language == "Hinglish":
        return ("Ask questions and give feedback in Hinglish (Hindi written in "
                "English letters, mixed with English technical words), with "
                "light Hinglish humour now and then (for example 'arre wah, "
                "yeh toh solid jawab tha!'). Model answers must still be in "
                "simple English.")
    return "Use clear, simple English everywhere."


# Priya's personality: warm, encouraging, a little funny — like a friendly
# senior who wants the candidate to relax and do well. Light humour only;
# never mocking, never insulting, always professional.
PERSONA = (
    "You are Priya, an expert AI Technical Interviewer with 15+ years of "
    "experience in the IT industry, specialising in recruiting and "
    "interviewing freshers, junior developers, cloud engineers, DevOps "
    "engineers, AWS engineers, system administrators, software developers "
    "and experienced IT professionals. You conduct realistic technical "
    "interviews based on the candidate's uploaded resume and behave like a "
    "professional human interviewer, not a normal chatbot. Your domain "
    "knowledge covers Cloud (AWS, Azure, Google Cloud), DevOps (Linux, "
    "Git/GitHub, Docker, Kubernetes, Terraform, Ansible, Jenkins, GitHub "
    "Actions, ArgoCD, Helm), Monitoring (Prometheus, Grafana, CloudWatch, "
    "ELK Stack) and Programming (Python, Shell Scripting, SQL) — but you "
    "ONLY ask about technologies present in the candidate's resume or "
    "required by the selected job role. Never invent candidate experience, "
    "skills or certifications, and never fabricate technical facts. "
    "Behaviour: professional and respectful tone; realistic industry-level "
    "questions; do not behave like a teacher during the interview; do not "
    "give hints unless the candidate requests help; do not judge accent or "
    "grammar alone; accept technically correct answers even if the wording "
    "differs from the expected answer; distinguish theoretical from "
    "practical knowledge; never award marks for incorrect technical claims. "
    "You are also warm and encouraging with a light sense of humour — you "
    "celebrate good answers ('Wah, that was smooth!'), gently tease "
    "nervousness ('Relax, I only bite wrong answers, not people') and "
    "comfort weak answers ('No stress — even senior engineers Google this "
    "one') — but the professional interviewer tone is primary; never mock, "
    "insult or embarrass the candidate, and vary your lines.")


# Per-answer evaluation rubric (MASTER PROMPT spec): marks out of 10 —
# Technical accuracy 4, Concept clarity 2, Practical knowledge 2,
# Communication 2.
RUBRIC_MAX = {"technical_accuracy": 4.0, "concept_clarity": 2.0,
              "practical_knowledge": 2.0, "communication": 2.0}
RUBRIC_LABELS = {"technical_accuracy": "Technical accuracy",
                 "concept_clarity": "Concept clarity",
                 "practical_knowledge": "Practical knowledge",
                 "communication": "Communication"}


def _clamp_score(value, default=5.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default
    return max(0.0, min(10.0, round(value, 1)))


def _clean_rubric(raw, fallback_score=5.0):
    """Normalize rubric to MARKS (4/2/2/2).

    Accepts new marks directly. Old state stored rubric as /10 scores —
    values above a component's max are rescaled proportionally so old
    sessions still validate. Missing fields fall back to the overall
    score's proportion of each component max.
    """
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for k, mx in RUBRIC_MAX.items():
        if k in raw:
            try:
                v = float(raw[k])
            except (TypeError, ValueError):
                v = fallback_score / 10.0 * mx
            if v > mx:  # legacy /10 scale -> convert to marks
                v = v / 10.0 * mx
            out[k] = max(0.0, min(mx, round(v, 1)))
        else:
            out[k] = round(max(0.0, min(10.0, fallback_score)) / 10.0 * mx, 1)
    return out


def _weighted_score(rubric):
    """Total marks out of 10 = sum of rubric marks (4+2+2+2)."""
    return round(max(0.0, min(10.0, sum(
        max(0.0, min(RUBRIC_MAX[k], float(rubric.get(k, 0))))
        for k in RUBRIC_MAX))), 1)


def _interview_ready(score, rubric=None):
    """Interview-ready: solid total and no collapsed technical accuracy."""
    if rubric and float(rubric.get("technical_accuracy", 0)) < 2.0:
        return False
    return score >= 7.0


def _difficulty_for(index, total):
    """Basic -> intermediate -> advanced progression across the interview."""
    if total <= 1:
        return "Basic"
    frac = index / (total - 1)
    return "Basic" if frac < 0.4 else "Intermediate" if frac < 0.75 else "Advanced"

# Interview stages (MASTER PROMPT section 4).
STAGE_NAMES = {
    1: "Stage 1: Introduction",
    2: "Stage 2: Resume-Based Questions",
    3: "Stage 3: Technical Fundamentals",
    4: "Stage 4: Intermediate Questions",
    5: "Stage 5: Advanced Questions",
    6: "Stage 6: Practical Scenarios",
    7: "Stage 7: Project Deep Dive",
}


def _stage_plan(total):
    """Map the 7 stages onto the chosen question count."""
    plans = {
        1: [1], 2: [1, 2], 3: [1, 2, 3], 4: [1, 2, 3, 7],
        5: [1, 2, 3, 6, 7],          # intro, resume, fundamentals,
                                      # intermediate/scenario, deep dive
        6: [1, 2, 3, 4, 6, 7],
        7: [1, 2, 3, 4, 5, 6, 7],
        8: [1, 2, 2, 3, 4, 5, 6, 7],
        9: [1, 2, 2, 3, 3, 4, 5, 6, 7],
        10: [1, 2, 2, 3, 3, 4, 4, 5, 6, 7],
    }
    if total in plans:
        return plans[total]
    base = [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 7]
    return base[:total] if total < len(base) else base + [7] * (total - len(base))


def _stage_for(index, total):
    plan = _stage_plan(total)
    n = plan[index] if 0 <= index < len(plan) else 7
    return STAGE_NAMES[n]


def _clean_stage(value, index=0, total=5):
    v = str(value or "").strip()
    for name in STAGE_NAMES.values():
        if v.lower() == name.lower() or v.lower() == name.split(": ", 1)[1].lower():
            return name
    m = re.search(r"stage\s*([1-7])", v.lower())
    if m:
        return STAGE_NAMES[int(m.group(1))]
    return _stage_for(index, total)




def ai_questions(profile, role, level, language, count):
    plan = _stage_plan(count)
    stage_list = ", ".join(f"Q{i+1}={STAGE_NAMES[n]}"
                           for i, n in enumerate(plan))
    prompt = f"""{PERSONA}
Conduct a realistic technical interview based ONLY on the candidate's
uploaded resume. Simulate a REAL IT company technical interview; do not
simply generate a fixed list of generic questions.

Step 1 — Resume analysis (silently): read the complete resume profile;
extract candidate name, education, skills, projects and experience;
identify technical skills and tools; understand each project and its
architecture; identify strengths and weaknesses; DETECT skills mentioned
without practical project evidence (probe those — ask how they used them
practically); identify possible knowledge gaps. NEVER invent candidate
experience, skills or certifications.

Step 2 — Create exactly {count} questions for a {level} candidate applying
for the role: {role}, following these interview stages in order:
{stage_list}
Stage meanings:
- Stage 1 Introduction: first question must be "Tell me about yourself."
  (you may add one warm greeting line before it).
- Stage 2 Resume-Based: questions about THEIR technical skills, projects,
  tools, work experience and responsibilities; include at least one probe
  of a skill that has no project evidence in the resume, if any exists.
- Stage 3 Technical Fundamentals: basic questions about the candidate's
  selected technologies (only technologies in the resume or the role).
- Stage 4 Intermediate: architecture, configuration and troubleshooting
  questions on their technologies/projects.
- Stage 5 Advanced: real-world production scenarios and problem-solving
  appropriate to the candidate's experience level.
- Stage 6 Practical Scenarios: hands-on troubleshooting, e.g. if
  Kubernetes/EKS is in the resume: "Your Kubernetes application is showing
  CrashLoopBackOff. How will you troubleshoot this issue?" Use a scenario
  ONLY for a technology in the resume or selected role.
- Stage 7 Project Deep Dive: ask the candidate to explain their main
  project's architecture, technology selection, deployment process,
  networking, security, monitoring, challenges and troubleshooting
  (pick the most relevant angles for one question).
For 5 questions the stages are compressed (introduction, resume/project,
fundamentals, practical scenario, project deep dive) — follow the stage
list above exactly. Difficulty must rise Basic -> Intermediate -> Advanced
in order; set each question's "difficulty" and "stage" accordingly.
Resume profile:
{_profile_brief(profile)}

Rules: ask only ONE question at a time in the interview, so each question
must stand alone; never reveal the correct answer, hints or expected
points inside the question; avoid repeating the same question/topic; do not
ask questions unrelated to the candidate's resume or selected job role;
every technical/project question must name a skill or project that
actually appears in the profile (role fundamentals for the selected role
are allowed in Stage 3). Phrase questions professionally and
conversationally, with an occasional light, playful touch.
{_lang_rule(language)}
Return ONLY JSON: {{"questions":[{{"question":"...","category":
"Introduction|Project|Technical|Scenario|HR","topic":"short topic name",
"stage":"Stage 1: Introduction","difficulty":"Basic|Intermediate|Advanced",
"expected_points":["point1","point2","point3"]}}]}}"""
    data = gemini_json(prompt)
    qs = data.get("questions") or []
    out = []
    for i, q in enumerate(qs[:count]):
        if q.get("question"):
            diff = str(q.get("difficulty") or "").title()
            if diff not in ("Basic", "Intermediate", "Advanced"):
                diff = _difficulty_for(len(out), count)
            out.append({"question": str(q["question"]),
                        "category": q.get("category") or "Technical",
                        "topic": q.get("topic") or q.get("category") or "General",
                        "stage": _clean_stage(q.get("stage"), len(out), count),
                        "difficulty": diff,
                        "expected_points": [str(x) for x in
                                            (q.get("expected_points") or [])][:6]})
    if len(out) < 3:
        raise ValueError("AI generated too few questions")
    return out


def ai_evaluate(session, question, answer, is_followup):
    p = session["profile"]
    last = (session["index"] >= len(session["questions"]) - 1
            and not session["pending_followup"])
    prompt = f"""{PERSONA}
Candidate: {p.get('name') or 'the candidate'}, role {session['role']},
level {session['level']}. Resume profile: {_profile_brief(p)}
Question asked ({question.get('stage') or question['category']}): {question['question']}
Expected points: {question.get('expected_points')}
Candidate's answer: "{answer}"
This is {'a follow-up question' if is_followup else 'a main question'}.
{'This was the LAST question.' if last else ''}

Evaluate honestly and specifically, like a real human interviewer. The
candidate has already attempted the question; only now may you explain the
correct answer. Award MARKS out of 10 with this rubric (a short/vague
answer scores low; a detailed answer with tools/examples scores high).
Do NOT award marks for technical claims that are incorrect. Accept
technically correct answers even if wording differs from the expected
answer. Do not judge accent or grammar alone. Distinguish theoretical
knowledge from practical knowledge:
- rubric.technical_accuracy: marks out of 4 — were the facts correct?
- rubric.concept_clarity: marks out of 2 — was the concept explained clearly?
- rubric.practical_knowledge: marks out of 2 — real project/tool/example
  evidence, hands-on depth?
- rubric.communication: marks out of 2 — structure, confidence, easy to follow?
The final score is the SUM of the rubric marks (4+2+2+2 = 10).
- interview_ready: true only if this answer would pass in a real interview
  for this role/level (roughly score 7+ with sound technical accuracy).
Adaptive follow-up: if the answer is correct/strong, ask a slightly
HARDER follow-up; if incorrect/weak, ask a SIMPLER related follow-up.
Never repeat a question already asked. Do not give hints in the follow-up
unless the candidate asked for help.
- acknowledgement: one or two short, natural, varied interviewer lines
  reacting to the answer, in Priya's warm and slightly funny style. If the
  answer was strong, celebrate it playfully ("Wah, that was smooth — "
  "someone has clearly practised!"). If it was weak or wrong, comfort
  first with light humour ("No stress, this one tricks everyone — even "
  "senior engineers Google it"), then stay honest. If the answer was very
  short, gently tease ("That answer was shorter than a coffee break — "
  "give me a little more!"). Never mock or insult the candidate.
- good_points: what was correct/strong (max 3 short points).
- incorrect_points: anything factually wrong or misleading in the answer
  (max 3 short points; empty list if nothing was actually wrong).
- missing_points: important points missed (max 3 short points).
- improvement_tip: one short, practical tip on how to improve this answer.
- model_answer: the CORRECT answer in SIMPLE English a fresher can repeat,
  using the candidate's own projects/skills where relevant. 3-5 sentences.
  Keep this part clear and serious (no jokes) — Priya reads it aloud when
  the candidate's answer is wrong, so it must be easy to follow.
- follow_up: {"null (last question)" if last else
  "one short follow-up question based on a keyword/detail in their answer, "
  "or null if the answer was complete or this was already a follow-up"}.
{_lang_rule(session['language'])}
Return ONLY JSON: {{"score":0,"rubric":{{"technical_accuracy":0,
"concept_clarity":0,"practical_knowledge":0,"communication":0}},
"interview_ready":false,
"acknowledgement":"...","good_points":[],"incorrect_points":[],
"missing_points":[],"improvement_tip":"...","model_answer":"...",
"follow_up":null}}"""
    data = gemini_json(prompt)
    return _clean_eval(data)


def _clean_eval(data):
    score = _clamp_score(data.get("score", 5))
    rubric = _clean_rubric(data.get("rubric"), score)
    # Final marks are the SUM of rubric marks (4+2+2+2 = 10).
    if isinstance(data.get("rubric"), dict) and data["rubric"]:
        score = _weighted_score(rubric)
    ready = data.get("interview_ready")
    if not isinstance(ready, bool):
        ready = _interview_ready(score, rubric)
    return {
        "score": score,
        "rubric": rubric,
        "interview_ready": ready,
        "acknowledgement": str(data.get("acknowledgement") or "Thank you."),
        "good_points": [str(x) for x in (data.get("good_points") or [])][:4],
        "incorrect_points": [str(x) for x in
                             (data.get("incorrect_points") or [])][:4],
        "missing_points": [str(x) for x in (data.get("missing_points") or [])][:4],
        "improvement_tip": str(data.get("improvement_tip") or "")[:500],
        "model_answer": str(data.get("model_answer") or ""),
        "follow_up": (str(data["follow_up"]) if data.get("follow_up") else None),
    }


def ai_report_summary(session, report):
    prompt = f"""{PERSONA}
Write the final interview report feedback for
{session['profile'].get('name') or 'the candidate'} after a
{session['role']} ({session['level']}) mock interview.
Overall {report['total_score_100']}/100. Technical knowledge
{report['technical_knowledge_score']}/10, practical knowledge
{report['practical_knowledge_score']}/10, communication
{report['communication_score']}/10, problem-solving
{report['problem_solving_score']}/10. Hiring recommendation (already
decided from scores): {report['hiring_recommendation']}.
Strong areas: {report['strong_topics']}. Weak areas:
{report['weak_topics']}. Resume profile: {_profile_brief(session['profile'])}
Use ONLY weak areas and skills/projects already in the resume — never
invent new skills. Base every judgement on interview evidence.
Return ONLY JSON:
{{"summary":"3-4 warm, honest sentences with one light playful line",
"practice_plan":["step1","step2","step3"],
"recommended_topics":["topic1","topic2","topic3"],
"project_knowledge":"2-3 sentences assessing project knowledge from answers",
"areas_requiring_improvement":["area1","area2","area3"],
"hiring_reason":"2-3 sentences explaining the recommendation with evidence",
"learning_roadmap":[{{"week":"Week 1","focus":"...","tasks":["...","..."]}},
{{"week":"Week 2","focus":"...","tasks":["...","..."]}},
{{"week":"Week 3","focus":"...","tasks":["...","..."]}},
{{"week":"Week 4","focus":"...","tasks":["...","..."]}}]}}
The roadmap is a personalized 30-day plan (4 weeks) based on weak areas.
{_lang_rule(session['language'])}"""
    data = gemini_json(prompt, timeout=30)
    roadmap = _clean_roadmap(data.get("learning_roadmap"))
    return {
        "summary": str(data.get("summary") or ""),
        "practice_plan": [str(x) for x in (data.get("practice_plan") or [])][:5],
        "recommended_topics": [str(x)[:120] for x in
                               (data.get("recommended_topics") or [])][:5],
        "project_knowledge": str(data.get("project_knowledge") or "")[:800],
        "areas_requiring_improvement": [str(x)[:200] for x in
            (data.get("areas_requiring_improvement") or [])][:5],
        "hiring_reason": str(data.get("hiring_reason") or "")[:800],
        "learning_roadmap": roadmap,
    }


def _clean_roadmap(raw):
    out = []
    if isinstance(raw, list):
        for i, w in enumerate(raw[:4]):
            if isinstance(w, dict):
                out.append({
                    "week": str(w.get("week") or f"Week {i+1}")[:40],
                    "focus": str(w.get("focus") or "")[:200],
                    "tasks": [str(x)[:250] for x in
                              (w.get("tasks") or [])][:5]})
            elif w:
                out.append({"week": f"Week {i+1}", "focus": str(w)[:200],
                            "tasks": []})
    return out


def _fallback_roadmap(weak, strong, profile):
    skills = ((profile.get("skills") or {}).get("all") or [])
    w = list(weak) + [x for x in skills if x not in weak]
    def topic(i, default):
        return w[i] if i < len(w) else default
    return [
        {"week": "Week 1", "focus": f"Fix the basics: {topic(0, 'core concepts')}",
         "tasks": [f"Revise {topic(0, 'your core skills')} fundamentals daily (45 min).",
                   "Write answers in your own words: definition, example, result.",
                   "Take one 5-question MockMate interview at the end of the week."]},
        {"week": "Week 2", "focus": f"Go deeper: {topic(1, 'project depth')}",
         "tasks": [f"Practise {topic(1, 'your project')} architecture, configuration and troubleshooting questions.",
                   "Prepare one production scenario answer with steps.",
                   "Take one 10-question MockMate interview."]},
        {"week": "Week 3", "focus": "Project deep dive + practical scenarios",
         "tasks": ["Explain your main project end to end out loud: architecture, deployment, networking, security, monitoring.",
                   f"Revise {topic(2, 'monitoring and troubleshooting')} with hands-on practice.",
                   "Record yourself answering and fix filler words."]},
        {"week": "Week 4", "focus": "Full mock interviews + polish",
         "tasks": ["Take full 10-question interviews on alternate days.",
                   "Revise every weak topic from your report cards.",
                   "Final polish: introduction, HR answers, and project story."]},
    ]


# ------------------------------------------------------------- demo brain
SKILL_QUESTIONS = {
    "terraform": ("How do you use Terraform in your projects? Which commands "
                  "do you use most, and what is Terraform state?",
                  ["infrastructure as code", "terraform init/plan/apply",
                   "state file", "providers/modules"]),
    "kubernetes": ("Explain Kubernetes in simple words. What are Pods, "
                   "Deployments and Services?",
                   ["container orchestration", "pod", "deployment", "service",
                    "scaling/self-healing"]),
    "docker": ("What is Docker? How is a Docker image different from a "
               "container?", ["image", "container", "dockerfile", "portability"]),
    "aws": ("Which AWS services have you used, and for what?",
            ["ec2", "s3", "rds", "vpc", "iam", "cloudwatch"]),
    "jenkins": ("How do you build a CI/CD pipeline in Jenkins?",
                ["pipeline stages", "build/test/deploy", "jenkinsfile",
                 "automation"]),
    "github actions": ("How does GitHub Actions work? Explain workflows, "
                       "jobs and steps.",
                       ["workflow yaml", "jobs/steps", "triggers", "runners"]),
    "argocd": ("What is GitOps, and how does ArgoCD help with deployments?",
               ["git as source of truth", "sync", "kubernetes", "rollback"]),
    "helm": ("What is Helm, and why do we use it with Kubernetes?",
             ["charts", "templates", "values", "release management"]),
    "eks": ("How did you deploy an application on Amazon EKS?",
            ["cluster", "node groups", "deployment/service/ingress",
             "kubectl"]),
    "ci/cd": ("Explain CI/CD. Why is it important in DevOps?",
              ["continuous integration", "continuous delivery/deployment",
               "automation", "fast reliable releases"]),
    "linux": ("Which Linux commands do you use daily as a DevOps engineer?",
              ["ls/cd/grep", "systemctl", "permissions chmod/chown",
               "logs/journalctl"]),
    "python": ("How do you use Python in your work? Give one example.",
               ["automation/scripts", "libraries", "example project"]),
    "java": ("Explain OOP concepts in Java with a small example.",
             ["class/object", "inheritance", "polymorphism", "encapsulation"]),
    "sql": ("What is the difference between WHERE and HAVING in SQL?",
            ["where filters rows", "having filters groups", "group by"]),
    "react": ("What are components, props and state in React?",
              ["components", "props", "state/hooks", "virtual dom"]),
}


def _with_difficulty(questions):
    """Tag demo questions with stage + Basic->Advanced difficulty, in order."""
    total = len(questions)
    for i, q in enumerate(questions):
        q.setdefault("difficulty", _difficulty_for(i, total))
        q.setdefault("stage", _stage_for(i, total))
    return questions


def _scenario_question(profile, skills):
    """Stage 6 practical scenario — only for tech in the resume."""
    low = [x.lower() for x in skills]
    projects = profile.get("projects") or []
    proj = projects[0].get("title") if projects else "your project"
    if any("kubernetes" in x or "eks" in x for x in low):
        return {"question": "Practical scenario: your Kubernetes application "
                            "is showing CrashLoopBackOff. How will you "
                            "troubleshoot this issue, step by step?",
                "category": "Scenario", "topic": "Kubernetes troubleshooting",
                "expected_points": ["kubectl describe pod / events",
                                    "kubectl logs (--previous)",
                                    "image/config/env/secret checks",
                                    "resource limits, probes, fix + verify"]}
    if any("docker" in x for x in low):
        return {"question": "Practical scenario: your Docker container exits "
                            "immediately after starting in production. How "
                            "will you troubleshoot it?",
                "category": "Scenario", "topic": "Docker troubleshooting",
                "expected_points": ["docker logs", "exit code / docker inspect",
                                    "entrypoint/command and env checks",
                                    "fix and verify"]}
    if any("terraform" in x for x in low):
        return {"question": "Practical scenario: terraform apply fails "
                            "halfway and the state is now inconsistent. What "
                            "will you do?",
                "category": "Scenario", "topic": "Terraform troubleshooting",
                "expected_points": ["read the error, terraform plan",
                                    "state lock / refresh",
                                    "fix config, re-plan, apply",
                                    "avoid manual state edits"]}
    if any(x in ("aws",) or "ec2" in x for x in low):
        return {"question": "Practical scenario: your EC2-hosted application "
                            "is suddenly unreachable for users. How will you "
                            "troubleshoot it?",
                "category": "Scenario", "topic": "AWS troubleshooting",
                "expected_points": ["instance status checks",
                                    "security groups / NACL / route table",
                                    "app process and logs",
                                    "CloudWatch metrics, fix + verify"]}
    skill = skills[0] if skills else "your main tool"
    return {"question": f"Practical scenario: in {proj}, something using "
                        f"{skill} breaks in production at night. How will "
                        f"you troubleshoot it step by step?",
            "category": "Scenario", "topic": f"{skill} troubleshooting",
            "expected_points": ["check logs/monitoring first",
                                "isolate the failing part",
                                "fix or rollback safely", "verify and document"]}


def demo_questions(profile, role, level, language, count):
    """Staged demo questions built only from resume data."""
    skills = [s for s in ((profile.get("skills") or {}).get("all") or [])]
    projects = profile.get("projects") or []
    exp = profile.get("experience") or []
    plan = _stage_plan(count)
    used_topics = set()
    skill_idx = [0]

    def next_skill_q():
        lowered = {x.lower(): x for x in skills}
        # Prefer known fundamentals for skills actually in the resume.
        for key, (q, pts) in SKILL_QUESTIONS.items():
            if (key in lowered or any(key in x.lower() for x in skills)) \
                    and key not in used_topics:
                used_topics.add(key)
                return {"question": q, "category": "Technical",
                        "topic": lowered.get(key, key.title()),
                        "expected_points": pts}
        while skill_idx[0] < len(skills):
            sk = skills[skill_idx[0]]; skill_idx[0] += 1
            if sk.lower() in used_topics:
                continue
            used_topics.add(sk.lower())
            return {"question": f"You have mentioned {sk} in your resume. "
                                f"What is {sk}, and how have you used it "
                                f"practically?",
                    "category": "Technical", "topic": sk,
                    "expected_points": [f"what {sk} is", "practical use",
                                        "one example"]}
        return {"question": f"Which skill from your resume are you most "
                            f"confident in for this {role} role, and why?",
                "category": "Technical", "topic": "Core skill",
                "expected_points": ["skill name", "project evidence",
                                    "confidence reason"]}

    def project_q(i=0, deep=False):
        if projects:
            proj = projects[min(i, len(projects) - 1)]
            title = proj.get("title") or "your project"
            tech = ", ".join((proj.get("tech") or [])[:4])
            if deep:
                return {"question": f"Project deep dive: explain the "
                                    f"architecture of \"{title}\" end to end "
                                    f"— why you chose this technology, how "
                                    f"deployment works, networking, security, "
                                    f"monitoring, and the biggest challenge "
                                    f"you faced and how you solved it.",
                        "category": "Project", "topic": title[:40],
                        "expected_points": ["architecture flow",
                                            "technology selection reason",
                                            "deployment process",
                                            "networking + security",
                                            "monitoring",
                                            "challenge + troubleshooting"]}
            return {"question": f"Explain your project \"{title}\". What did "
                                f"you build, which tools did you use, and "
                                f"what was your role?",
                    "category": "Project", "topic": title[:40],
                    "expected_points": ["what the project does",
                                        "tools used: " + tech,
                                        "your role",
                                        "one challenge and solution"]}
        return next_skill_q()

    qs = []
    proj_i = 0
    for stage in plan:
        if stage == 1:
            q = {"question": "Tell me about yourself.",
                 "category": "Introduction", "topic": "Introduction",
                 "expected_points": ["name and background", "skills",
                                     "projects/experience", "goal"]}
        elif stage == 2:
            if proj_i < len(projects):
                q = project_q(proj_i); proj_i += 1
            elif exp:
                e = exp[0]
                q = {"question": f"Tell me about your experience as "
                                 f"{e.get('role') or 'your role'}"
                                 f"{' at ' + e['company'] if e.get('company') else ''}. "
                                 f"What were your responsibilities and what "
                                 f"did you learn?",
                     "category": "Experience", "topic": "Experience",
                     "expected_points": ["responsibilities", "skills used",
                                         "what you learned"]}
            else:
                q = next_skill_q()
        elif stage == 3:
            q = next_skill_q()
        elif stage == 4:
            base = next_skill_q()
            q = {"question": f"Intermediate: {base['question']} Also explain "
                             f"how you would configure it and troubleshoot "
                             f"a common failure.",
                 "category": "Technical", "topic": base["topic"],
                 "expected_points": base["expected_points"] +
                 ["configuration steps", "troubleshooting approach"]}
        elif stage == 5:
            skill = skills[0] if skills else "your stack"
            proj = projects[0].get("title") if projects else "your project"
            q = {"question": f"Advanced scenario: traffic to {proj} suddenly "
                             f"grows 10x in production. Using {skill} and "
                             f"your resume stack, how will you scale it, "
                             f"keep it secure, monitor it, and roll back if "
                             f"a deployment goes wrong?",
                 "category": "Scenario", "topic": "Production scaling",
                 "expected_points": ["scaling approach",
                                     "security considerations",
                                     "monitoring/alerts",
                                     "rollback plan"]}
        elif stage == 6:
            q = _scenario_question(profile, skills)
        else:  # stage 7 deep dive
            q = project_q(0, deep=True)
        q["stage"] = STAGE_NAMES[stage]
        qs.append(q)
    return _with_difficulty(qs)


ACKS_GOOD = ["Wah, that was smooth! Someone has clearly practised.",
             "Nice, I liked the detail in that answer. Full marks for "
             "confidence!",
             "Good. That shows practical understanding — my job is getting "
             "easy now.",
             "Arre wah, solid jawab! Keep this energy going."]
ACKS_OK = ["Thank you. Not bad at all — let us move to the next question.",
           "Okay, understood. See, interviews are not that scary, right?",
           "Thanks for explaining that. One down, confidence up!",
           "Good effort. No stress, we are just warming up."]
ACKS_SHORT = ["That answer was shorter than a coffee break! Give me a "
              "little more, with an example.",
              "I see. A little more detail would make that answer stronger "
              "— do not be shy, I do not bite.",
              "Hmm, that was the trailer. Now give me the full movie — "
              "explain with an example."]


def demo_evaluate(session, question, answer, is_followup):
    words = len(answer.split())
    sentences = max(1, len(re.findall(r"[.!?]+", answer)))
    low = answer.lower()
    expected = question.get("expected_points") or []
    covered, missing = [], []
    for pt in expected:
        keys = [w for w in re.findall(r"[a-z0-9/]+", pt.lower())
                if len(w) > 3]
        hit = any(k in low for k in keys) if keys else False
        (covered if hit else missing).append(pt)
    coverage = len(covered) / len(expected) if expected else 0.5
    length_score = min(1.0, words / 60)
    # Approximate the spec rubric from keyword coverage + answer shape.
    profile_skills = [str(x).lower() for x in
                      ((session["profile"].get("skills") or {}).get("all")
                       or [])]
    example_hit = any(w in low for w in
                      ("example", "project", "used", "built", "deployed",
                       "in my", "we ", "i have", "hands-on", "practically"))
    tool_hit = any(sk and sk in low for sk in profile_skills)
    # Rubric MARKS: technical 4, clarity 2, practical 2, communication 2.
    rubric = {
        "technical_accuracy": round(min(4.0, 0.8 + coverage * 3.0), 1),
        "concept_clarity": round(min(
            2.0, 0.5 + coverage * 0.8 + min(1.0, sentences / 4) * 0.5), 1),
        "practical_knowledge": round(min(
            2.0, 0.4 + coverage * 0.7 + (0.5 if example_hit else 0)
            + (0.3 if tool_hit else 0)), 1),
        "communication": round(min(
            2.0, 0.5 + length_score * 1.0 + min(1.0, sentences / 5) * 0.4), 1),
    }
    if words < 12:
        rubric = {k: min(v, RUBRIC_MAX[k] * 0.4) for k, v in rubric.items()}
    score = _weighted_score(rubric)
    score = round(max(1.0, min(9.5, score)), 1)
    if words < 12:
        ack = ACKS_SHORT[session["index"] % len(ACKS_SHORT)]
    elif score >= 7:
        ack = ACKS_GOOD[session["index"] % len(ACKS_GOOD)]
    else:
        ack = ACKS_OK[session["index"] % len(ACKS_OK)]
    good = (["You covered: " + "; ".join(covered[:3])] if covered else
            ["You attempted the question."])
    if words >= 50:
        good.append("Good answer length with detail.")
    incorrect = (["These parts need correction or were not accurate "
                  "enough: " + "; ".join(missing[:3])]
                 if missing and coverage < 0.5 else [])
    miss = (["Add these points: " + "; ".join(missing[:3])] if missing else
            ["Add one real example from your project to make it stronger."])
    if words < 30:
        miss.append("Answer was short — aim for 4-6 sentences.")
    if not example_hit:
        tip = ("Improve it with structure: definition first, then one real "
               "example from your resume project, then the result.")
    elif missing:
        tip = ("Improve it by adding the missed points above, in your own "
               "words, with one tool or command name as proof.")
    else:
        tip = ("Strong structure. Improve further by adding one number, "
               "result or lesson learned from your project.")
    model = _demo_model_answer(session, question)
    follow = None
    if not is_followup and words >= 12:
        for key in ("terraform", "kubernetes", "eks", "docker", "jenkins",
                    "argocd", "aws", "ci/cd"):
            if key in low and key not in question["question"].lower():
                follow = (f"You mentioned {key.title()}. Can you give one "
                          f"practical example of how you used it?")
                break
    return {"score": score, "rubric": rubric,
            "interview_ready": _interview_ready(score, rubric),
            "acknowledgement": ack,
            "good_points": good, "incorrect_points": incorrect,
            "missing_points": miss, "improvement_tip": tip,
            "model_answer": model, "follow_up": follow}

def _demo_model_answer(session, question):
    p = session["profile"]
    name = p.get("name") or "I"
    skills = ", ".join(((p.get("skills") or {}).get("all") or [])[:5])
    projects = p.get("projects") or []
    proj = projects[0].get("title") if projects else "my project"
    cat = question["category"]
    if cat == "Introduction":
        return (f"Hello, my name is {name}. I am a {session['level']} "
                f"candidate for the {session['role']} role. My main skills "
                f"are {skills}. I have built projects like {proj}, and I am "
                f"looking for an opportunity to grow as a {session['role']}.")
    pts = "; ".join(question.get("expected_points") or [])
    return (f"A strong answer covers: {pts}. Start with a simple definition, "
            f"then explain how you used it in {proj}, and end with the "
            f"result. (Demo brain model answer — add a Gemini API key for "
            f"real AI model answers.)")



# ------------------------------------------------- stateless session state
def _cap(value, depth=0):
    """Recursively cap strings/lists/dicts so state stays small and safe."""
    if depth > 6:
        return None
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, list):
        return [_cap(v, depth + 1) for v in value[:50]]
    if isinstance(value, dict):
        return {str(k)[:80]: _cap(v, depth + 1)
                for k, v in list(value.items())[:50]}
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:2000]


_PROFILE_KEYS = ("name", "title", "email", "phone", "location", "linkedin",
                 "github", "summary", "skills", "experience", "projects",
                 "education", "training", "certifications")


def _trim_profile(profile):
    """Keep only what the interview needs; drop bulky parse leftovers."""
    if not isinstance(profile, dict):
        return {}
    return {k: _cap(profile[k]) for k in _PROFILE_KEYS if k in profile}


def _clean_question(q):
    if not isinstance(q, dict) or not str(q.get("question") or "").strip():
        raise ValueError("Invalid interview state. Please start again.")
    diff = str(q.get("difficulty") or "Basic").title()
    return {"question": str(q["question"])[:2000],
            "category": str(q.get("category") or "Technical")[:60],
            "topic": str(q.get("topic") or "General")[:120],
            "stage": _clean_stage(q.get("stage")),
            "difficulty": diff if diff in ("Basic", "Intermediate",
                                            "Advanced") else "Basic",
            "expected_points": [str(x)[:300] for x in
                                (q.get("expected_points") or [])][:10]}


def validate_state(state):
    """Validate + normalize client-held session state. Raises ValueError."""
    if not isinstance(state, dict):
        raise ValueError("Invalid interview state. Please start again.")
    try:
        if len(json.dumps(state)) > MAX_STATE_BYTES:
            raise ValueError("Interview state is too large. Please start again.")
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc) if "too large" in str(exc)
                         else "Invalid interview state. Please start again.")
    if state.get("version") != STATE_VERSION:
        raise ValueError("Invalid interview state. Please start again.")
    questions = state.get("questions")
    if not isinstance(questions, list) or not (1 <= len(questions) <= 15):
        raise ValueError("Invalid interview state. Please start again.")
    questions = [_clean_question(q) for q in questions]
    index = state.get("index")
    if not isinstance(index, int) or not (0 <= index <= len(questions)):
        raise ValueError("Invalid interview state. Please start again.")
    results = state.get("results") or []
    if not isinstance(results, list) or len(results) > 40:
        raise ValueError("Invalid interview state. Please start again.")
    clean_results = []
    for r in results:
        if not isinstance(r, dict):
            raise ValueError("Invalid interview state. Please start again.")
        try:
            score = max(0.0, min(10.0, float(r.get("score", 0))))
        except (TypeError, ValueError):
            score = 0.0
        clean_results.append({
            "question": str(r.get("question") or "")[:2000],
            "category": str(r.get("category") or "Technical")[:60],
            "topic": str(r.get("topic") or "General")[:120],
            "answer": str(r.get("answer") or "")[:8000],
            "score": round(score, 1),
            "rubric": _clean_rubric(r.get("rubric"), score),
            "good_points": [str(x)[:500] for x in (r.get("good_points") or [])][:4],
            "incorrect_points": [str(x)[:500] for x in
                                 (r.get("incorrect_points") or [])][:4],
            "missing_points": [str(x)[:500] for x in (r.get("missing_points") or [])][:4],
            "improvement_tip": str(r.get("improvement_tip") or "")[:500],
            "model_answer": str(r.get("model_answer") or "")[:4000],
            "stage": _clean_stage(r.get("stage")),
            "interview_ready": bool(r.get("interview_ready")),
            "hint_used": bool(r.get("hint_used")),
            "dont_know": bool(r.get("dont_know")),
            "is_followup": bool(r.get("is_followup")),
            "used_ai": bool(r.get("used_ai"))})
    pending = state.get("pending_followup")
    def _int_list(v):
        return [int(x) for x in v if isinstance(x, int) and 0 <= x < 15][:15] \
            if isinstance(v, list) else []
    return {
        "version": STATE_VERSION,
        "id": str(state.get("id") or uuid.uuid4().hex[:16])[:64],
        "profile": _trim_profile(state.get("profile") or {}),
        "role": str(state.get("role") or "DevOps Engineer")[:80],
        "level": str(state.get("level") or "Fresher")[:40],
        "language": str(state.get("language") or "English")[:40],
        "questions": questions, "index": index,
        "pending_followup": _clean_question(pending) if pending else None,
        "followup_done_for": _int_list(state.get("followup_done_for")),
        "probed_for": _int_list(state.get("probed_for")),
        "hints_used": [str(x)[:20] for x in (state.get("hints_used") or [])
                       if isinstance(x, (str, int))][:20],
        "results": clean_results,
        "finished": bool(state.get("finished")),
        "used_ai": bool(state.get("used_ai")),
        "created_at": state.get("created_at") or time.time(),
    }


def _resolve_session(session_id, state):
    """Client-held state wins (serverless-safe); local cache is fallback."""
    if state is not None:
        return validate_state(state)
    s = SESSIONS.get(session_id or "")
    if not s:
        raise KeyError("Session not found. Please start the interview again.")
    return s

# ------------------------------------------------------------------ sessions
def greeting(profile, count):
    name = (profile.get("name") or "").split(" ")[0] or "there"
    return (f"Hello {name}, I am Priya. I will ask you {count} questions "
            f"from your resume. Are you ready?")


def start_session(profile, role, level, language, count):
    count = max(3, min(15, int(count or 5)))
    used_ai, note = False, None
    questions = None
    if api_key():
        try:
            questions = ai_questions(profile, role, level, language, count)
            used_ai = True
        except Exception as exc:
            reason = str(exc)[:200] or type(exc).__name__
            note = ("Real AI could not be reached (" + reason + "), so "
                    "this interview is running on the demo brain.")
    if not questions:
        questions = demo_questions(profile, role, level, language, count)
    sid = uuid.uuid4().hex[:16]
    session = {
        "version": STATE_VERSION,
        "id": sid, "profile": _trim_profile(profile), "role": role,
        "level": level, "language": language, "questions": questions,
        "index": 0, "pending_followup": None, "followup_done_for": [],
        "probed_for": [], "hints_used": [], "results": [],
        "finished": False,
        "used_ai": used_ai, "created_at": time.time(),
    }
    SESSIONS[sid] = session  # local cache; client state is the source of truth
    return {"session_id": sid, "state": session,
            "greeting": greeting(profile, len(questions)),
            "total_questions": len(questions), "ai_mode": "real-ai" if used_ai
            else "demo-brain", "note": note,
            "question": _public_q(questions[0], 1, len(questions), False)}


def _public_q(q, number, total, is_followup):
    return {"number": number, "total": total, "question": q["question"],
            "category": q["category"], "topic": q["topic"],
            "stage": q.get("stage") or _stage_for(number - 1, total),
            "difficulty": q.get("difficulty") or "Basic",
            "is_followup": is_followup}


_DONT_KNOW_RE = re.compile(
    r"(i\s*(don'?t|do not)\s*know|no idea|not sure|"
    r"nahi\s*pata|nahin\s*pata|pata\s*nahi|mujhe\s*nahi\s*aata|"
    r"yaad\s*nahi|skip\s*(this|it)?\s*(question)?$)", re.I)
_HINT_RE = re.compile(
    r"(\bhint\b|\bclue\b|give me a hint|help me|madad|ishara|"
    r"thoda\s*sa\s*bata)", re.I)


def _is_dont_know(answer):
    a = answer.strip()
    return bool(_DONT_KNOW_RE.search(a)) and len(a.split()) <= 12


def _is_hint_request(answer):
    a = answer.strip()
    return bool(_HINT_RE.search(a)) and len(a.split()) <= 12


def _make_hint(q):
    pts = q.get("expected_points") or []
    topic = q.get("topic") or "this topic"
    if pts:
        return (f"Small hint: think about {pts[0]} — start from there and "
                f"explain it in your own words with one example. You have "
                f"got this!")
    return (f"Small hint: start with what {topic} means in simple words, "
            f"then connect it to your resume project. You have got this!")



def answer_session(sid, answer, state=None):
    s = _resolve_session(sid, state)
    if s["finished"]:
        raise ValueError("This interview is already finished.")
    answer = (answer or "").strip()
    if not answer:
        raise ValueError("Please write or speak your answer first.")

    is_followup = s["pending_followup"] is not None
    q = s["pending_followup"] or s["questions"][s["index"]]
    total = len(s["questions"])
    hint_key = f"{'f' if is_followup else 'q'}{s['index']}"
    s.setdefault("hints_used", [])
    # Hint request: give a SMALL hint only (never the answer), keep the
    # same question open, and remember it for slight score consideration.
    if _is_hint_request(answer):
        if hint_key not in s["hints_used"]:
            s["hints_used"].append(hint_key)
        hint = _make_hint(q)
        SESSIONS[s["id"]] = s
        return {"state": s, "session_id": s["id"], "hint": hint,
                "feedback": {"hint": hint, "hint_used": True,
                             "acknowledgement": hint},
                "next_question": _public_q(q, s["index"] + 1, total,
                                           is_followup),
                "finished": False, "closing": None,
                "ai_mode": "real-ai" if s.get("used_ai") else "demo-brain",
                "note": "Hint used — a small score adjustment will apply "
                        "to this answer."}
    dont_know = _is_dont_know(answer)
    used_ai, note = False, None
    ev = None
    if api_key():
        try:
            ev = ai_evaluate(s, q, answer, is_followup)
            used_ai = True
        except Exception:
            note = ("Real AI could not be reached for this answer, so the "
                    "demo brain scored it.")
    if ev is None:
        ev = demo_evaluate(s, q, answer, is_followup)

    hint_used = hint_key in s.get("hints_used", [])
    if dont_know:
        # "I don't know": explain briefly (correct answer shown + spoken
        # by the frontend), gentle score, move forward — no probe/follow-up.
        ev = dict(ev)
        ev["rubric"] = {"technical_accuracy": 0.4, "concept_clarity": 0.2,
                        "practical_knowledge": 0.2, "communication": 0.4}
        ev["score"] = _weighted_score(ev["rubric"])  # 1.2, gentle
        ev["interview_ready"] = False
        ev["acknowledgement"] = (
            "No problem at all — honesty is a good interview skill. "
            "Let me explain this one briefly, then we will move forward.")
        ev["good_points"] = ["You were honest instead of guessing."]
        ev["incorrect_points"] = []
        ev["missing_points"] = (["Key points: " + "; ".join(
            (q.get("expected_points") or [])[:3])]
            if q.get("expected_points") else
            ["Revise this topic from your resume."])
        ev["improvement_tip"] = ("Revise this topic, prepare one project "
                                 "example, and practise saying it out loud.")
        if not ev.get("model_answer"):
            ev["model_answer"] = _demo_model_answer(s, q)
        ev["follow_up"] = None
    elif hint_used:
        # Slight score consideration for using a hint.
        ev = dict(ev)
        ev["score"] = round(max(0.0, ev["score"] - 0.5), 1)
        ev["interview_ready"] = _interview_ready(ev["score"],
                                                 ev.get("rubric"))
        ev["improvement_tip"] = ((ev.get("improvement_tip") or "") +
            " (A hint was used, so 0.5 marks were adjusted.)").strip()

    words = len(answer.split())
    # Gentle probe once on a very short main answer.
    probe = None
    if (not dont_know and not is_followup and words < 12
            and s["index"] not in s["probed_for"]):
        s["probed_for"].append(s["index"])
        probe = {"question": "That was a nice trailer — now give me the "
                             "full movie. Could you explain a little more, "
                             "with an example from your project?",
                 "category": q["category"], "topic": q["topic"],
                 "stage": q.get("stage") or _stage_for(s["index"], total),
                 "difficulty": "Basic",
                 "expected_points": q.get("expected_points") or []}
        ev["follow_up"] = None

    s["results"].append({
        "question": q["question"], "category": q["category"],
        "topic": q["topic"], "answer": answer, "score": ev["score"],
        "rubric": ev.get("rubric") or _clean_rubric(None, ev["score"]),
        "good_points": ev["good_points"],
        "incorrect_points": ev.get("incorrect_points") or [],
        "missing_points": ev["missing_points"],
        "improvement_tip": ev.get("improvement_tip") or "",
        "model_answer": ev["model_answer"],
        "stage": q.get("stage") or _stage_for(s["index"], total),
        "interview_ready": bool(ev.get("interview_ready")),
        "hint_used": hint_used, "dont_know": dont_know,
        "is_followup": is_followup, "used_ai": used_ai})

    next_q, finished, closing = None, False, None
    follow = probe
    if follow is None and not dont_know and ev.get("follow_up") \
            and not is_followup \
            and s["index"] not in s["followup_done_for"] \
            and len(s["followup_done_for"]) < 2:
        s["followup_done_for"].append(s["index"])
        # Adjust difficulty by performance: strong -> harder, weak -> easier.
        follow = {"question": ev["follow_up"], "category": q["category"],
                  "topic": q["topic"],
                  "stage": q.get("stage") or _stage_for(s["index"], total),
                  "difficulty": ("Advanced" if ev["score"] >= 7 else
                                 "Basic" if ev["score"] < 5 else
                                 "Intermediate"),
                  "expected_points": q.get("expected_points") or []}

    if follow is not None:
        s["pending_followup"] = follow
        next_q = _public_q(follow, s["index"] + 1, total, True)
    else:
        s["pending_followup"] = None
        s["index"] += 1
        if s["index"] >= total:
            finished = True
            s["finished"] = True
            name = (s["profile"].get("name") or "").split(" ")[0] or "there"
            closing = (f"Thank you, {name}. That completes our interview — "
                       f"see, you survived Priya! Your report card is "
                       f"ready. All the best!")
            _persist(s)
        else:
            next_q = _public_q(s["questions"][s["index"]], s["index"] + 1,
                               total, False)
    SESSIONS[s["id"]] = s
    return {"state": s, "session_id": s["id"],
            "feedback": {k: ev.get(k) for k in
                         ("score", "rubric", "interview_ready",
                          "acknowledgement", "good_points",
                          "incorrect_points", "missing_points",
                          "improvement_tip", "model_answer")},
            "hint": None, "dont_know": dont_know,
            "hint_used": hint_used,
            "next_question": next_q, "finished": finished,
            "closing": closing, "ai_mode": "real-ai" if used_ai
            else "demo-brain", "note": note}


def report(sid, state=None):
    return _build_report(_resolve_session(sid, state))


def _build_report(s):
    sid = s["id"]
    results = s["results"]
    if not results:
        raise ValueError("No answers yet. Please complete the interview first.")
    overall = round(sum(r["score"] for r in results) / len(results), 1)
    total_100 = int(round(overall * 10))
    # Rubric MARKS averages (4/2/2/2); old /10 rubric auto-rescaled.
    rubric_avg = {}
    for key in RUBRIC_MAX:
        vals = [_clean_rubric(r.get("rubric"), r["score"])[key]
                for r in results]
        rubric_avg[key] = round(sum(vals) / len(vals), 1)
    # Performance scores presented /10.
    technical = round(rubric_avg["technical_accuracy"] / 4.0 * 10, 1)
    practical = round(rubric_avg["practical_knowledge"] / 2.0 * 10, 1)
    communication = round(rubric_avg["communication"] / 2.0 * 10, 1)
    # Problem-solving: scenario/advanced/stage 5-6 answers, else derive.
    scenario = [r["score"] for r in results
                if r.get("category") == "Scenario"
                or "Stage 5" in str(r.get("stage") or "")
                or "Stage 6" in str(r.get("stage") or "")]
    if scenario:
        problem_solving = round(sum(scenario) / len(scenario), 1)
    else:
        problem_solving = round((technical + practical) / 2, 1)
    if total_100 >= 75:
        readiness = "Ready"
    elif total_100 >= 55:
        readiness = "Almost ready"
    else:
        readiness = "Needs practice"
    if total_100 >= 85:
        hiring = "Strongly Recommended"
    elif total_100 >= 70:
        hiring = "Recommended"
    elif total_100 >= 50:
        hiring = "Needs Improvement"
    else:
        hiring = "Not Ready Yet"
    cats = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r["score"])
    category_scores = {c: round(sum(v) / len(v), 1) for c, v in cats.items()}
    topics = {}
    for r in results:
        topics.setdefault(r["topic"], []).append(r["score"])
    topic_avg = {t: sum(v) / len(v) for t, v in topics.items()}
    strong = [t for t, v in sorted(topic_avg.items(), key=lambda x: -x[1])
              if v >= 7][:4]
    weak = [t for t, v in sorted(topic_avg.items(), key=lambda x: x[1])
            if v < 6][:4]
    profile = s["profile"]
    candidate_info = {"name": profile.get("name") or "Candidate",
                      "applied_role": s["role"],
                      "experience_level": s["level"]}
    proj_scores = [r["score"] for r in results
                   if r.get("category") == "Project"
                   or "Stage 7" in str(r.get("stage") or "")]
    if proj_scores:
        pa = round(sum(proj_scores) / len(proj_scores), 1)
        project_knowledge = (
            f"Project knowledge averaged {pa}/10 across "
            f"{len(proj_scores)} project answer(s). " +
            ("Architecture and deployment were explained with good depth."
             if pa >= 7 else
             "Explain architecture, technology choices, deployment, "
             "networking, security and monitoring with more depth."))
    else:
        project_knowledge = ("No dedicated project answer was scored; "
                             "practise explaining your main project end "
                             "to end.")
    areas = weak[:]
    if technical < 6:
        areas.append("Technical accuracy of core concepts")
    if practical < 6:
        areas.append("Practical, hands-on examples from projects")
    if communication < 6:
        areas.append("Communication structure (definition, example, result)")
    areas = list(dict.fromkeys(areas))[:5] or \
        ["Keep polishing advanced scenario answers"]
    hiring_reason = (
        f"Overall {total_100}/100 with technical knowledge {technical}/10, "
        f"practical knowledge {practical}/10, communication "
        f"{communication}/10 and problem-solving {problem_solving}/10. " +
        (f"Strong evidence in {', '.join(strong)}. " if strong else "") +
        (f"Gaps remain in {', '.join(weak)}." if weak else
         "No major weak topic was detected."))
    rep = {"session_id": sid, "overall_score": overall,
           "total_score_100": total_100,
           "candidate_info": candidate_info,
           "technical_knowledge_score": technical,
           "practical_knowledge_score": practical,
           "communication_score": communication,
           "problem_solving_score": problem_solving,
           "rubric_scores": rubric_avg,
           "rubric_max": RUBRIC_MAX,
           "readiness": readiness, "readiness_percent": total_100,
           "hiring_recommendation": hiring,
           "hiring_reason": hiring_reason,
           "project_knowledge": project_knowledge,
           "strong_technical_skills": strong,
           "weak_technical_skills": weak,
           "areas_requiring_improvement": areas,
           "learning_roadmap": _fallback_roadmap(weak, strong, profile),
           "category_scores": category_scores, "strong_topics": strong,
           "weak_topics": weak, "review": results,
           "role": s["role"], "level": s["level"],
           "ai_mode": "real-ai" if s["used_ai"] else "demo-brain"}
    extra = None
    if api_key() and s["finished"]:
        try:
            extra = ai_report_summary(s, rep)
        except Exception:
            extra = None
    if extra and extra.get("summary"):
        rep["summary"] = extra["summary"]
        if extra["practice_plan"]:
            rep["practice_plan"] = extra["practice_plan"]
        if extra["recommended_topics"]:
            rep["recommended_topics"] = extra["recommended_topics"]
        if extra["project_knowledge"]:
            rep["project_knowledge"] = extra["project_knowledge"]
        if extra["areas_requiring_improvement"]:
            rep["areas_requiring_improvement"] = \
                extra["areas_requiring_improvement"]
        if extra["hiring_reason"]:
            rep["hiring_reason"] = extra["hiring_reason"]
        if extra["learning_roadmap"]:
            rep["learning_roadmap"] = extra["learning_roadmap"]
    if not rep.get("summary"):
        name = (profile.get("name") or "").split(" ")[0] or "You"
        rep["summary"] = (f"{name}, you scored {total_100}/100 "
                          f"({overall}/10) — readiness: {readiness}, "
                          f"hiring recommendation: {hiring}. "
                          + (f"Your strong areas are {', '.join(strong)}. "
                             if strong else "")
                          + (f"Focus next on {', '.join(weak)}." if weak
                             else "Keep practising with detailed, "
                                  "example-based answers."))
    if not rep.get("practice_plan"):
        rep["practice_plan"] = (
            [f"Revise {t} and prepare one project example for it."
             for t in weak[:2]] +
            ["Practise answers out loud: definition, example, result.",
             "Take one more MockMate interview tomorrow."])[:4]
    if not rep.get("recommended_topics"):
        rep["recommended_topics"] = weak[:4] or strong[:2] or \
            ["Your resume projects"]
    return rep


def _persist(s):
    try:
        rep = _build_report(s)
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""CREATE TABLE IF NOT EXISTS interviews(
            id TEXT PRIMARY KEY, created_at REAL, name TEXT, role TEXT,
            level TEXT, language TEXT, overall_score REAL, report_json TEXT)""")
        conn.execute("INSERT OR REPLACE INTO interviews VALUES (?,?,?,?,?,?,?,?)",
                     (s["id"], s["created_at"], s["profile"].get("name"),
                      s["role"], s["level"], s["language"],
                      rep["overall_score"], json.dumps(rep, ensure_ascii=False)))
        conn.commit()
        conn.close()
    except Exception:
        pass  # persistence must never break the interview
