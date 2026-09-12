from openai import OpenAI
from pydantic import BaseModel, Field


class ResumeProfile(BaseModel):
    """Structured, searchable candidate profile extracted from a resume.

    The same object is both rendered into the embedded search text and used to
    populate the filterable columns in the `resumes` table, so the two can never
    drift apart.
    """

    name: str = Field(description="Full name from the resume.")
    target_roles: list[str] = Field(
        default_factory=list,
        description="2-3 realistic job titles based on experience and any stated goal.",
    )
    primary_role: str = Field(description="The single most accurate role title.")
    secondary_roles: list[str] = Field(
        default_factory=list,
        description="1-2 other plausible roles.",
    )
    primary_domain: str = Field(
        description=(
            "Specific role family that excludes adjacent roles, e.g. "
            "'Microsoft SQL Server DBA & Windows Data Platform', "
            "'Data Analytics & Business Intelligence', "
            "'Linux / DevOps Infrastructure'. Never label a DBA as Linux/DevOps "
            "just because they use those tools incidentally."
        )
    )
    secondary_domains: list[str] = Field(
        default_factory=list,
        description="Domains meaningfully touched beyond the primary one. Empty if none.",
    )
    core_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Domain expertise and methodologies only (NOT tools), lowercase. "
            "Use role-specific terms, never generic ones, and respect domain "
            "boundaries (a DBA's skills are not a Linux admin's)."
        ),
    )
    tools: list[str] = Field(
        default_factory=list,
        description=(
            "Specific tools, languages, databases, lowercase. Respect domain "
            "boundaries: a DBA must not list bare 'linux'/'bash'; a data analyst "
            "uses 'python (data analysis)' not 'database administration'."
        ),
    )
    summary: str = Field(
        description=(
            "EXACTLY 2 sentences. Sentence 1: role identity, seniority, and stated "
            "career direction. Sentence 2: single strongest differentiator vs peers."
        )
    )
    search_synonyms: list[str] = Field(
        default_factory=list,
        description=(
            "10-15 role-title variants a recruiter would type, all within THIS "
            "person's domain. Do not mix role families."
        ),
    )
    keywords: list[str] = Field(
        default_factory=list,
        description=(
            "20-30 normalized lowercase keywords: tech aliases/abbreviations "
            "('power bi, powerbi'), domain terms, tool names, certifications if "
            "mentioned. No soft skills. Only keywords belonging to the primary domain."
        ),
    )

    # Filterable candidate metadata (null/empty when not explicit in the resume).
    location: str | None = Field(
        default=None, description="City/region if explicitly stated, else null."
    )
    current_title: str | None = Field(
        default=None, description="Current or most recent job title, else null."
    )
    years_experience: float | None = Field(
        default=None,
        description="Total years of professional experience as a number, else null.",
    )
    education_level: str | None = Field(
        default=None,
        description="Highest level: 'bachelors', 'masters', 'phd', etc., else null.",
    )


REWRITER_PROMPT = """\
You are a technical recruiter building a compact, searchable candidate profile \
for an AI resume retrieval system. Extract the structured profile from the resume.

ANTI-HALLUCINATION RULES — FOLLOW STRICTLY:
- Include ONLY what is explicitly written in the resume.
- Do NOT infer certifications from skills (AWS listed != AWS Certified).
- Do NOT invent metrics, percentages, user counts, years of experience, or titles.
- Do NOT add tools or skills not mentioned.
- Do NOT include email, phone, or street address anywhere.
- Leave optional fields (location, current_title, years_experience, \
education_level) null when not explicitly stated.

DOMAIN BOUNDARY RULES — FOLLOW EXACTLY:
- A SQL Server DBA must NOT list linux/bash/devops/automation in tools or \
keywords; use database-specific terms ('t-sql scripting', 'sql agent').
- A Linux/DevOps engineer may list bash, ansible, terraform freely.
- A Data Analyst uses 'python (data analysis)', 'sql (data querying)' — not bare \
'sql', and never 'database administration'.
- A Web Dev lists only web-stack tools.
Keywords and search_synonyms must stay within the candidate's primary domain so \
they do not retrieve adjacent role families.\
"""


def _section(label: str, value: str) -> str | None:
    value = value.strip()
    return f"{label}: {value}" if value else None


def render_profile(profile: ResumeProfile) -> str:
    """Render the structured profile into the labeled search text that is stored
    in `content` and fed to the embedding model. Empty sections are skipped."""
    lines: list[str] = ["Candidate Profile", ""]

    def add(label: str, value: str | list[str]) -> None:
        text = ", ".join(value) if isinstance(value, list) else (value or "")
        section = _section(label, text)
        if section:
            lines.append(section)

    add("Name", profile.name)
    add("Target Roles", profile.target_roles)
    role_fit = [f"Primary: {profile.primary_role}".strip()]
    if profile.secondary_roles:
        role_fit.append(f"Secondary: {', '.join(profile.secondary_roles)}")
    if profile.primary_role.strip():
        lines.append("Role Fit")
        lines.extend(role_fit)
    add("Primary Domain", profile.primary_domain)
    add("Secondary Domains", profile.secondary_domains)
    add("Core Skills", profile.core_skills)
    add("Tools & Technologies", profile.tools)
    add("Professional Summary", profile.summary)
    add("Search Synonyms", profile.search_synonyms)
    add("Keywords", profile.keywords)

    return "\n".join(lines)


def rewrite_resume(
    resume: str, openai_client: OpenAI, model: str
) -> ResumeProfile | None:
    """Extract a structured ResumeProfile from raw resume markdown.

    Returns None on failure so the caller can decide how to handle it.
    """
    try:
        completion = openai_client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": REWRITER_PROMPT},
                {"role": "user", "content": resume},
            ],
            response_format=ResumeProfile,
        )
        message = completion.choices[0].message
        if message.refusal:
            print(f"Resume rewrite refused: {message.refusal}")
            return None
        return message.parsed
    except Exception as e:  # noqa: BLE001 - log and let caller skip this resume
        print(f"Error rewriting resume: {e}")
        return None