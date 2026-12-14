"""MockMate resume parser — rule-based, offline, honest.

Extracts structured data from resume PDF text using section detection,
regex (email/phone/URLs) and a skills dictionary. Anything not found
is returned empty/null — nothing is invented.
"""
import io
import re

from pypdf import PdfReader

# ---------------------------------------------------------------- skills ---
# Broad dictionary across DevOps / Java / Data / Frontend / general.
SKILL_CATEGORIES = {
    "Cloud & DevOps": [
        "AWS", "Amazon Web Services", "Azure", "Google Cloud", "GCP",
        "EC2", "S3", "RDS", "IAM", "VPC", "Lambda", "CloudWatch", "EKS",
        "ECS", "ALB", "Auto Scaling", "Route 53", "CloudFront", "SNS", "SQS",
        "Terraform", "Ansible", "Docker", "Kubernetes", "Helm", "ArgoCD",
        "Jenkins", "GitHub Actions", "GitLab CI", "CI/CD", "GitOps",
        "Prometheus", "Grafana", "Linux", "Nginx", "Bash", "Shell Scripting",
        "Networking", "Security Groups", "High Availability",
        "Infrastructure as Code", "IaC", "SonarQube", "Nexus", "Maven",
        "Gradle", "Vagrant", "OpenShift", "Istio", "Kafka",
    ],
    "Programming": [
        "Python", "Java", "JavaScript", "TypeScript", "C", "C++", "C#",
        "Go", "Golang", "PHP", "Ruby", "Kotlin", "Swift", "Rust",
        "HTML", "CSS", "SQL", "PL/SQL",
    ],
    "Frontend": [
        "React", "React.js", "Angular", "Vue", "Vue.js", "Next.js",
        "Tailwind", "Tailwind CSS", "Bootstrap", "jQuery", "Redux",
    ],
    "Backend & Frameworks": [
        "Node.js", "Express", "FastAPI", "Flask", "Django", "Spring Boot",
        "Spring", "Hibernate", "REST API", "REST APIs", "GraphQL",
        "Microservices", "Socket.IO", "WebSockets",
    ],
    "Databases": [
        "MySQL", "PostgreSQL", "MongoDB", "Redis", "SQLite", "DynamoDB",
        "Oracle", "SQL Server", "Firebase", "Supabase", "Elasticsearch",
    ],
    "Data & AI": [
        "Machine Learning", "Deep Learning", "Data Analysis", "Pandas",
        "NumPy", "TensorFlow", "PyTorch", "Scikit-learn", "Power BI",
        "Tableau", "Excel", "Spark", "Hadoop", "NLP", "Computer Vision",
    ],
    "Tools & Practices": [
        "Git", "GitHub", "GitLab", "Bitbucket", "Jira", "Agile", "Scrum",
        "Postman", "VS Code", "IntelliJ", "Eclipse", "Figma",
        "Unit Testing", "Selenium", "JUnit", "Pytest",
    ],
}

# Aliases normalised to a canonical display name.
ALIASES = {
    "Amazon Web Services": "AWS",
    "React.js": "React",
    "Vue.js": "Vue",
    "Golang": "Go",
    "Tailwind CSS": "Tailwind",
}

# ---------------------------------------------------------------- sections -
SECTION_HEADINGS = {
    "summary": ["SUMMARY", "PROFESSIONAL SUMMARY", "PROFILE", "OBJECTIVE",
                "CAREER OBJECTIVE", "ABOUT"],
    "experience": ["PROFESSIONAL EXPERIENCE", "EXPERIENCE", "WORK EXPERIENCE",
                   "EMPLOYMENT HISTORY", "INTERNSHIP", "INTERNSHIPS"],
    "skills": ["TECHNICAL SKILLS", "SKILLS", "CORE SKILLS", "TECHNICAL EXPERTISE",
               "SKILL SET", "KEY SKILLS"],
    "projects": ["PROJECTS", "PERSONAL PROJECTS", "KEY PROJECTS",
                 "ACADEMIC PROJECTS", "PROJECT EXPERIENCE"],
    "education": ["EDUCATION", "EDUCATIONAL QUALIFICATION", "ACADEMIC BACKGROUND",
                  "ACADEMICS"],
    "certifications": ["CERTIFICATIONS AND ACHIEVEMENTS", "CERTIFICATIONS",
                       "CERTIFICATES", "ACHIEVEMENTS", "AWARDS"],
    "training": ["TRAINING", "COURSES", "PROFESSIONAL TRAINING"],
}

DATE_RE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\.?\s+\d{4}(\s*[–—-]\s*(Present|Current|"
    r"(January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\.?\s+\d{4}))?",
    re.IGNORECASE,
)


def extract_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def split_sections(text: str) -> dict:
    """Split resume text into sections by known headings (whole-line match)."""
    heading_to_key = {}
    for key, names in SECTION_HEADINGS.items():
        for name in names:
            heading_to_key[name] = key

    sections = {"header": []}
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        key = heading_to_key.get(line.upper().rstrip(":"))
        if key:
            current = key
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(raw_line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _clean_bullets(block: str) -> list:
    """Join wrapped lines into bullet items."""
    bullets, current = [], None
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("•", "-", "▪", "·", "*")):
            if current:
                bullets.append(current.strip())
            current = line.lstrip("•-▪·* ").strip()
        elif current is not None:
            current += " " + line
        else:
            current = line
    if current:
        bullets.append(current.strip())
    return [b for b in bullets if b]


def parse_contact(text: str, header: str) -> dict:
    email_m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phone_m = re.search(r"(\+\d{1,3}[\s-]?)?(\d[\d\s-]{8,}\d)", text)
    linkedin_m = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/[^\s|,]+", text, re.I)
    github_m = re.search(r"(?:https?://)?(?:www\.)?github\.com/[^\s|,]+", text, re.I)

    # Name: first header line, up to a title separator if glued together.
    name = None
    title = None
    header_lines = [ln.strip() for ln in header.splitlines() if ln.strip()]
    if header_lines:
        first = header_lines[0]
        # e.g. "GOKUL RATHODCloud Engineer | DevOps Engineer – Fresher"
        glued = re.match(r"^([A-Z][A-Z .']{2,}?)([A-Z][a-z].*)$", first)
        if glued:
            name = glued.group(1).strip().title()
            title = glued.group(2).strip()
        elif "|" in first or "–" in first or "-" in first:
            parts = re.split(r"\||–|-", first)
            name = parts[0].strip().title() if parts[0].isupper() else parts[0].strip()
            title = first[len(parts[0]):].strip(" |–-") or None
        else:
            name = first.title() if first.isupper() else first
        if not title and len(header_lines) > 1 and "@" not in header_lines[1] \
                and not re.search(r"\d{5,}", header_lines[1]):
            title = header_lines[1]

    location = None
    for line in header_lines[:3]:
        m = re.match(r"^([A-Za-z .]+,\s*[A-Za-z .]+(?:,\s*[A-Za-z .]+)?)\s*\|", line)
        if m:
            location = m.group(1).strip()
            break

    return {
        "name": name,
        "title": title,
        "email": email_m.group(0) if email_m else None,
        "phone": phone_m.group(0).strip() if phone_m else None,
        "location": location,
        "linkedin": linkedin_m.group(0) if linkedin_m else None,
        "github": github_m.group(0) if github_m else None,
    }


def parse_skills(text: str, skills_section: str) -> dict:
    """Match dictionary skills against the whole resume (word boundaries)."""
    found = {}
    for category, skills in SKILL_CATEGORIES.items():
        hits = []
        for skill in skills:
            pattern = r"(?<![A-Za-z0-9+#])" + re.escape(skill) + r"(?![A-Za-z0-9+#])"
            if re.search(pattern, text, re.IGNORECASE):
                canonical = ALIASES.get(skill, skill)
                if canonical not in hits:
                    hits.append(canonical)
        if hits:
            found[category] = hits

    # Also keep the resume's own skill lines (category: items) verbatim.
    own_lines = []
    for raw in skills_section.splitlines():
        line = raw.strip()
        if ":" in line and len(line) > 3:
            own_lines.append(line)
    return {"by_category": found, "resume_lines": own_lines,
            "all": sorted({s for v in found.values() for s in v})}


def _looks_like_title(line: str, next_line: str) -> bool:
    """A new entry title vs a wrapped continuation of a bullet.

    Wrapped bullet lines usually end with a full stop or start lowercase.
    Titles usually carry a date, or are followed by a tech/date/bullet line.
    """
    if DATE_RE.search(line):
        return True
    if line.endswith(".") or (line and line[0].islower()):
        return False
    if next_line.startswith(("•", "▪", "·")):
        return True
    if "," in next_line and not next_line.endswith("."):
        return True  # tech-stack line follows the title
    if DATE_RE.search(next_line):
        return True
    return False


def _split_entries(block: str) -> list:
    """Split a section into entries: a title line starts a new entry."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    entries, current = [], None
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        if line.startswith(("•", "▪", "·")):
            if current is None:
                current = {"title_line": "", "lines": []}
            current["lines"].append(line)
        elif current is None:
            current = {"title_line": line, "lines": []}
        elif not any(l.startswith(("•", "▪", "·")) for l in current["lines"]):
            # still in title area: date / tech / location line
            current["lines"].append(line)
        elif _looks_like_title(line, next_line):
            entries.append(current)
            current = {"title_line": line, "lines": []}
        else:
            # wrapped continuation of the last bullet
            current["lines"].append(line)
    if current:
        entries.append(current)
    return entries


def _entry_parts(entry: dict):
    """Return (meta_lines, bullet_texts) joining wrapped bullet lines."""
    meta, bullets = [], []
    for line in entry["lines"]:
        if line.startswith(("•", "▪", "·")):
            bullets.append(line.lstrip("•▪· ").strip())
        elif not bullets:
            meta.append(line)  # date / tech / location before bullets
        else:
            bullets[-1] += " " + line  # wrapped continuation
    return meta, [b.strip() for b in bullets if b.strip()]


def parse_experience(block: str) -> list:
    result = []
    for entry in _split_entries(block):
        title_line = entry["title_line"]
        meta, bullets = _entry_parts(entry)
        dates = None
        for candidate in [title_line] + meta:
            m = DATE_RE.search(candidate)
            if m:
                dates = m.group(0)
                break
        role, company = title_line, None
        m = re.split(r"\s+[—–-]\s+", title_line, maxsplit=1)
        if len(m) == 2:
            role, company = m[0].strip(), m[1].strip()
            company = DATE_RE.sub("", company).strip(" ,") or None
        result.append({
            "role": role or None,
            "company": company,
            "dates": dates,
            "bullets": bullets,
        })
    return [r for r in result if r["role"] or r["bullets"]]


def parse_projects(block: str) -> list:
    result = []
    for entry in _split_entries(block):
        title_line = entry["title_line"]
        meta, bullets = _entry_parts(entry)
        dates = None
        m = DATE_RE.search(title_line)
        if m:
            dates = m.group(0)
            title_line = title_line[:m.start()].strip()
        tech = []
        for line in meta:
            if "," in line and not DATE_RE.search(line):
                tech.extend(t.strip() for t in line.split(",") if t.strip())
        result.append({
            "title": title_line or None,
            "dates": dates,
            "tech": tech,
            "bullets": bullets,
        })
    return [r for r in result if r["title"] or r["bullets"]]


def parse_education(block: str) -> list:
    result = []
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        line = lines[i]
        dates = None
        m = DATE_RE.search(line)
        if m:
            dates = m.group(0)
        entry = {"text": DATE_RE.sub("", line).strip(" ,"), "dates": dates,
                 "location": None}
        # Next line is often just a location (City, State).
        if i + 1 < len(lines) and re.match(r"^[A-Za-z .]+,\s*[A-Za-z .]+$", lines[i + 1]) \
                and len(lines[i + 1]) < 60:
            entry["location"] = lines[i + 1]
            i += 1
        result.append(entry)
        i += 1
    return result


def parse_resume(pdf_bytes: bytes) -> dict:
    text = extract_text(pdf_bytes)
    if not text.strip():
        raise ValueError("No text could be extracted from this PDF. "
                         "It may be a scanned image PDF.")
    sections = split_sections(text)
    contact = parse_contact(text, sections.get("header", ""))
    summary = " ".join(sections.get("summary", "").split()) or None

    return {
        **contact,
        "summary": summary,
        "skills": parse_skills(text, sections.get("skills", "")),
        "experience": parse_experience(sections.get("experience", "")),
        "projects": parse_projects(sections.get("projects", "")),
        "education": parse_education(sections.get("education", "")),
        "training": _clean_bullets(sections.get("training", "")) if sections.get("training") else [],
        "certifications": _clean_bullets(sections.get("certifications", "")) if sections.get("certifications") else [],
        "sections_found": [k for k, v in sections.items() if k != "header" and v],
    }
