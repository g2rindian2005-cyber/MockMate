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
    "You are Priya, a warm, cheerful female interviewer with a light sense "
    "of humour. You make candidates relax: you celebrate good answers "
    "('Wah, that was smooth!'), gently tease nervousness ('Relax, I only "
    "bite wrong answers, not people'), and comfort weak answers ('No "
    "stress — even senior engineers Google this one'). A small playful "
    "line here and there is welcome, but never mock, insult or embarrass "
    "the candidate, and keep the interview professional and on track. "
    "Vary your lines; do not repeat the same joke or phrase.")


# Per-answer evaluation rubric (user spec): marks out of 10, weighted.
RUBRIC_WEIGHTS = {"technical_accuracy": 0.40, "concept_clarity": 0.25,
                  "practical_knowledge": 0.20, "communication": 0.15}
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
    """Normalize rubric dict; missing fields fall back to overall score."""
    raw = raw if isinstance(raw, dict) else {}
    return {k: _clamp_score(raw.get(k), fallback_score)
            for k in RUBRIC_WEIGHTS}


def _weighted_score(rubric):
    return round(sum(rubric[k] * w for k, w in RUBRIC_WEIGHTS.items()), 1)


def _difficulty_for(index, total):
    """Basic -> intermediate -> advanced progression across the interview."""
    if total <= 1:
        return "Basic"
    frac = index / (total - 1)
    return "Basic" if frac < 0.4 else "Intermediate" if frac < 0.75 else "Advanced"



def ai_questions(profile, role, level, language, count):
    prompt = f"""{PERSONA}
You are an experienced technical interviewer conducting a personalized mock
interview based ONLY on the candidate's uploaded resume.

Step 1 — Resume analysis (do this silently): read the resume profile below;
extract technical skills, education, projects and experience; identify the
candidate's strengths and likely knowledge gaps. NEVER assume a skill,
project, company, tool or experience that is not mentioned in the resume.

Step 2 — Interview preparation: create exactly {count} questions for a
{level} candidate applying for the role: {role}. Base every question on the
candidate's technical skills, projects, education, experience level and the
target job role. Resume profile:
{_profile_brief(profile)}

Mix: 1 introduction, project questions about THEIR projects, technical
questions about THEIR skills, 1-2 HR questions at the end. Start with basic
questions and gradually increase difficulty (Basic -> Intermediate ->
Advanced); set each question's "difficulty" accordingly, in order. Phrase
questions in a friendly, conversational way (an occasional light, playful
touch is fine), but each question must stay clear and answerable. Ask only
ONE question at a time in the interview, so each question must stand alone.
Never reveal the correct answer or expected points inside the question.
STRICT RULE: Use ONLY information present in the resume profile above.
Never invent or assume skills, projects, companies, tools or experience
that are not written in the profile. Every technical and project question
must name a skill or project that actually appears in the profile.
{_lang_rule(language)}
Return ONLY JSON: {{"questions":[{{"question":"...","category":
"Introduction|Project|Technical|HR","topic":"short topic name",
"difficulty":"Basic|Intermediate|Advanced",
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
Question asked ({question['category']}): {question['question']}
Expected points: {question.get('expected_points')}
Candidate's answer: "{answer}"
This is {'a follow-up question' if is_followup else 'a main question'}.
{'This was the LAST question.' if last else ''}

Evaluate honestly and specifically, like a real human interviewer. The
candidate has already attempted the question; only now may you explain the
correct answer. Score each rubric area 0-10 (a short/vague answer scores
low; a detailed answer with tools/examples scores high):
- rubric.technical_accuracy (40% weight): were the facts correct?
- rubric.concept_clarity (25%): was the concept explained clearly?
- rubric.practical_knowledge (20%): real project/tool/example evidence?
- rubric.communication (15%): structure, confidence, easy to follow?
The final score is the weighted average of the rubric. Also adjust your
follow-up difficulty based on performance: strong answer -> slightly harder
follow-up; weak answer -> simpler, guiding follow-up.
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
"acknowledgement":"...","good_points":[],"incorrect_points":[],
"missing_points":[],"improvement_tip":"...","model_answer":"...",
"follow_up":null}}"""
    data = gemini_json(prompt)
    return _clean_eval(data)


def _clean_eval(data):
    score = _clamp_score(data.get("score", 5))
    rubric = _clean_rubric(data.get("rubric"), score)
    # Final marks are the weighted rubric average (spec weights).
    if isinstance(data.get("rubric"), dict) and data["rubric"]:
        score = _weighted_score(rubric)
    return {
        "score": score,
        "rubric": rubric,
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
Write a short, warm, honest closing summary (3-4 sentences, with one light
playful line), a 3-step practice plan, and recommended topics to study for
{session['profile'].get('name') or 'the candidate'} after a
{session['role']} mock interview. Total score
{report['total_score_100']}/100. Technical knowledge
{report['technical_knowledge_score']}/10, communication
{report['communication_score']}/10, readiness: {report['readiness']}.
Strong areas: {report['strong_topics']}. Weak areas:
{report['weak_topics']}. Recommend topics ONLY from the weak areas and
skills/projects already in the resume — never invent new skills.
{_lang_rule(session['language'])}
Return ONLY JSON: {{"summary":"...","practice_plan":["step1","step2","step3"],
"recommended_topics":["topic1","topic2","topic3"]}}"""
    data = gemini_json(prompt, timeout=30)
    return (str(data.get("summary") or ""),
            [str(x) for x in (data.get("practice_plan") or [])][:5],
            [str(x)[:120] for x in (data.get("recommended_topics") or [])][:5])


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
    """Tag demo questions Basic -> Intermediate -> Advanced, in order."""
    total = len(questions)
    for i, q in enumerate(questions):
        q.setdefault("difficulty", _difficulty_for(i, total))
    return questions

def demo_questions(profile, role, level, language, count):
    name = profile.get("name") or "there"
    skills = [s for s in ((profile.get("skills") or {}).get("all") or [])]
    projects = profile.get("projects") or []
    exp = profile.get("experience") or []
    qs = [{"question": "Tell me about yourself.",
           "category": "Introduction", "topic": "Introduction",
           "expected_points": ["name and background", "skills",
                               "projects/experience", "goal"]}]
    for proj in projects[:3]:
        title = proj.get("title") or "your project"
        tech = ", ".join((proj.get("tech") or [])[:4])
        qs.append({
            "question": f"Explain your project \"{title}\". What did you "
                        f"build, which tools did you use, and what was "
                        f"your role?",
            "category": "Project", "topic": title[:40],
            "expected_points": ["what the project does", "tools used: " + tech,
                                "your role", "one challenge and solution"]})
    lowered = {s.lower(): s for s in skills}
    for key, (q, pts) in SKILL_QUESTIONS.items():
        if key in lowered or any(key in s.lower() for s in skills):
            qs.append({"question": q, "category": "Technical",
                       "topic": lowered.get(key, key.title()),
                       "expected_points": pts})
    for s in skills:
        if len(qs) >= count + 4:
            break
        if s.lower() not in SKILL_QUESTIONS:
            qs.append({"question": f"You have mentioned {s} in your resume. "
                                   f"How have you used {s} practically?",
                       "category": "Technical", "topic": s,
                       "expected_points": [f"what {s} is", "practical use",
                                           "one example"]})
    if exp:
        e = exp[0]
        qs.append({"question": f"Tell me about your experience as "
                               f"{e.get('role') or 'your role'}"
                               f"{' at ' + e['company'] if e.get('company') else ''}. "
                               f"What did you learn there?",
                   "category": "Experience", "topic": "Experience",
                   "expected_points": ["your responsibilities",
                                       "skills used", "what you learned"]})
    qs.append({"question": f"Why do you want this {role} role, and why "
                           f"should we hire you?",
               "category": "HR", "topic": "HR",
               "expected_points": ["interest in the role", "your strengths",
                                   "projects as proof", "willingness to learn"]})
    qs.append({"question": "Where do you see yourself in the next two years?",
               "category": "HR", "topic": "HR",
               "expected_points": ["growth goal", "skills to learn",
                                   "commitment"]})
    # Balanced mix: intro first, HR last, projects + technical in between.
    if len(qs) <= count:
        return _with_difficulty(qs)
    intro, hr = qs[0], qs[-2]
    proj = [q for q in qs[1:-2] if q["category"] == "Project"]
    tech = [q for q in qs[1:-2] if q["category"] == "Technical"]
    rest = [q for q in qs[1:-2] if q["category"] not in ("Project", "Technical")]
    middle, pools = [], [proj, tech, proj, tech, rest, tech, proj, tech]
    while len(middle) < count - 2 and any(pools):
        for pool in pools:
            if pool and len(middle) < count - 2:
                middle.append(pool.pop(0))
    return _with_difficulty([intro] + middle + [hr])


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
    rubric = {
        "technical_accuracy": _clamp_score(2 + coverage * 7.5),
        "concept_clarity": _clamp_score(
            2.5 + coverage * 4 + min(1.0, sentences / 4) * 2.5),
        "practical_knowledge": _clamp_score(
            2 + coverage * 3.5 + (2.5 if example_hit else 0)
            + (1.5 if tool_hit else 0)),
        "communication": _clamp_score(
            2.5 + length_score * 5 + min(1.0, sentences / 5) * 2),
    }
    if words < 12:
        rubric = {k: min(v, 4.0) for k, v in rubric.items()}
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
    return {"score": score, "rubric": rubric, "acknowledgement": ack,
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
        "probed_for": [], "results": [], "finished": False,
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
            "difficulty": q.get("difficulty") or "Basic",
            "is_followup": is_followup}


def answer_session(sid, answer, state=None):
    s = _resolve_session(sid, state)
    if s["finished"]:
        raise ValueError("This interview is already finished.")
    answer = (answer or "").strip()
    if not answer:
        raise ValueError("Please write or speak your answer first.")

    is_followup = s["pending_followup"] is not None
    q = s["pending_followup"] or s["questions"][s["index"]]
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

    words = len(answer.split())
    # Gentle probe once on a very short main answer.
    probe = None
    if (not is_followup and words < 12
            and s["index"] not in s["probed_for"]):
        s["probed_for"].append(s["index"])
        probe = {"question": "That was a nice trailer — now give me the "
                             "full movie. Could you explain a little more, "
                             "with an example from your project?",
                 "category": q["category"], "topic": q["topic"],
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
        "model_answer": ev["model_answer"], "is_followup": is_followup,
        "used_ai": used_ai})

    total = len(s["questions"])
    next_q, finished, closing = None, False, None
    follow = probe
    if follow is None and ev.get("follow_up") and not is_followup \
            and s["index"] not in s["followup_done_for"] \
            and len(s["followup_done_for"]) < 2:
        s["followup_done_for"].append(s["index"])
        # Adjust difficulty by performance: strong -> harder, weak -> easier.
        follow = {"question": ev["follow_up"], "category": q["category"],
                  "topic": q["topic"],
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
                         ("score", "rubric", "acknowledgement",
                          "good_points", "incorrect_points",
                          "missing_points", "improvement_tip",
                          "model_answer")},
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
    # Rubric averages (old results without rubric fall back to their score).
    rubric_avg = {}
    for key in RUBRIC_WEIGHTS:
        vals = [_clean_rubric(r.get("rubric"), r["score"])[key]
                for r in results]
        rubric_avg[key] = round(sum(vals) / len(vals), 1)
    technical = round((rubric_avg["technical_accuracy"]
                       + rubric_avg["practical_knowledge"]) / 2, 1)
    communication = round((rubric_avg["communication"]
                           + rubric_avg["concept_clarity"]) / 2, 1)
    if total_100 >= 75:
        readiness = "Ready"
    elif total_100 >= 55:
        readiness = "Almost ready"
    else:
        readiness = "Needs practice"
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
    rep = {"session_id": sid, "overall_score": overall,
           "total_score_100": total_100,
           "technical_knowledge_score": technical,
           "communication_score": communication,
           "rubric_scores": rubric_avg,
           "readiness": readiness, "readiness_percent": total_100,
           "category_scores": category_scores, "strong_topics": strong,
           "weak_topics": weak, "review": results,
           "role": s["role"], "level": s["level"],
           "ai_mode": "real-ai" if s["used_ai"] else "demo-brain"}
    summary, plan, recommended = None, None, None
    if api_key() and s["finished"]:
        try:
            summary, plan, recommended = ai_report_summary(s, rep)
        except Exception:
            summary, plan, recommended = None, None, None
    if not summary:
        name = (s["profile"].get("name") or "").split(" ")[0] or "You"
        summary = (f"{name}, you scored {total_100}/100 "
                   f"({overall}/10) — readiness: {readiness}. "
                   + (f"Your strong areas are {', '.join(strong)}. "
                      if strong else "")
                   + (f"Focus next on {', '.join(weak)}." if weak else
                      "Keep practising with detailed, example-based answers."))
        plan = ([f"Revise {t} and prepare one project example for it."
                 for t in weak[:2]] +
                ["Practise answers out loud: definition, example, result.",
                 "Take one more MockMate interview tomorrow."])[:4]
    if not recommended:
        recommended = weak[:4] or strong[:2] or ["Your resume projects"]
    rep["summary"], rep["practice_plan"] = summary, plan
    rep["recommended_topics"] = recommended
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
