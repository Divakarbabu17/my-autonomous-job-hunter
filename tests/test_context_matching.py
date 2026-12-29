"""Context-aware matching: responsibilities, scope, real seniority and domain vs. resume + target context."""

from __future__ import annotations

from app.services.context_matching import context_fit, job_level, parse_context, responsibilities
from app.services.profile import CandidatePreferences
from app.services.profile_matching import JobFacts, score_job

CONTEXT = ("Staff-level AI infrastructure engineer. Focus on distributed inference architecture at scale, "
           "high availability and technical leadership. Not interested in frontend.")
RESUME = ("Built an LLM inference platform on Kubernetes with GPU scheduling. Designed multi-region model serving "
          "with high availability. Led a team of 6 engineers and mentored engineers. Python, Go, Kafka, distributed systems.")

PLATFORM_JOB = """About the role
You will design and build the distributed inference platform that serves LLMs at scale on GPUs.
Responsibilities
- Architect multi-region model serving with high availability
- Set technical direction across teams and mentor engineers
- Own the inference platform end-to-end on Kubernetes, including GPU scheduling
Requirements
- 8+ years building distributed systems in Python or Go
"""
# Same keywords (Python, Go, Kafka, Kubernetes, LLM) but the work is a UI role.
KEYWORD_LOOKALIKE = """Responsibilities
- Build React dashboards that display LLM and Kubernetes metrics for customers
- Work with designers on UI polish, CSS and accessibility of the frontend
- Add small Python and Go endpoints for the frontend team, consuming Kafka events
Requirements
- 2+ years of React; Python, Go, Kafka, Kubernetes, LLM familiarity
"""


def facts(title: str, description: str) -> JobFacts:
    return JobFacts(title=title, country="India", location="Bengaluru, India", work_mode="hybrid",
                    required_skills=["Python", "Go", "Kafka", "Kubernetes"], experience_years_min=None,
                    sponsorship_status="unknown", description=description)


PREFS = CandidatePreferences(countries=["India"], current_country="India", needs_sponsorship=False,
                             years_experience=11, families=["ai_infrastructure"],
                             target_titles=["Staff Software Engineer"])
SKILLS = ["Python", "Go", "Kafka", "Kubernetes"]


def test_parse_context_reads_level_domain_focus_and_avoid() -> None:
    context = parse_context(CONTEXT)
    assert context.level == 4
    assert context.domains == ["AI/ML infrastructure"]
    assert {"scale", "system design/architecture", "reliability/availability", "technical leadership"} <= set(context.focus)
    assert context.avoid_domains == ["frontend/mobile"]
    assert parse_context("   ") is None
    # "no" inside words (technology, knowledge) doesn't start an avoid list
    assert parse_context("Senior payments technology role with knowledge of distributed systems").avoid_domains == []


def test_responsibilities_and_real_seniority_come_from_the_description() -> None:
    items = responsibilities(PLATFORM_JOB)
    assert items[0].startswith("You will design") and items[1].startswith("Architect multi-region") and len(items) == 4
    assert job_level("Software Engineer", PLATFORM_JOB) == 4  # untitled level, staff-scope work
    assert job_level("Senior Software Engineer", "Great for new grad and entry-level engineers.") == 2
    assert job_level("Software Engineer", KEYWORD_LOOKALIKE) == 2


def test_same_keywords_different_work_ranks_by_profile_fit() -> None:
    context = parse_context(CONTEXT)
    right = context_fit("Software Engineer, Inference Platform", PLATFORM_JOB, context, RESUME)
    wrong = context_fit("Software Engineer, Dashboards", KEYWORD_LOOKALIKE, context, RESUME)
    assert right.score >= 80 and wrong.score <= 30
    assert any("Domain matches" in r for r in right.reasons)
    assert any("avoid" in c for c in wrong.concerns)

    # Keyword scoring alone can't tell them apart; with the context it can.
    plain_right = score_job(facts("Software Engineer, Inference Platform", PLATFORM_JOB), PREFS, SKILLS)
    plain_wrong = score_job(facts("Software Engineer, Dashboards", KEYWORD_LOOKALIKE), PREFS, SKILLS)
    assert abs(plain_right.match_score - plain_wrong.match_score) <= 5
    with_right = score_job(facts("Software Engineer, Inference Platform", PLATFORM_JOB), PREFS, SKILLS, context=context, resume_text=RESUME)
    with_wrong = score_job(facts("Software Engineer, Dashboards", KEYWORD_LOOKALIKE), PREFS, SKILLS, context=context, resume_text=RESUME)
    assert with_right.match_score - with_wrong.match_score >= 25
    assert with_right.context["keyword_score"] == plain_right.match_score
    assert "context" in with_right.breakdown and "target context" in with_right.explanation


def test_without_a_context_scores_are_unchanged() -> None:
    plain = score_job(facts("Staff Engineer", PLATFORM_JOB), PREFS, SKILLS)
    again = score_job(facts("Staff Engineer", PLATFORM_JOB), PREFS, SKILLS, context=None, resume_text=RESUME)
    assert plain.to_dict() == again.to_dict() and plain.context is None and "context" not in plain.breakdown


def test_hard_rules_still_apply_with_a_context() -> None:
    context = parse_context(CONTEXT)
    blocked = JobFacts(title="Staff Engineer, Inference", country="Germany", location="Berlin, Germany", work_mode="onsite",
                       required_skills=SKILLS, experience_years_min=None, sponsorship_status="unavailable", description=PLATFORM_JOB)
    prefs = CandidatePreferences(countries=["Germany"], current_country="India", needs_sponsorship=True, years_experience=11,
                                 families=["ai_infrastructure"])
    result = score_job(blocked, prefs, SKILLS, context=context, resume_text=RESUME)
    assert result.match_score <= 40 and result.recommendation == "Skip"


def test_matching_is_independent_of_account_connections() -> None:
    import ast
    from pathlib import Path

    for module in ("app/services/context_matching.py", "app/services/profile_matching.py", "app/services/discovery.py"):
        tree = ast.parse(Path(module).read_text(encoding="utf-8"))
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("connections" in name for name in imported), module


def test_target_context_api_rescores(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app
    from app.database.database import init_db, session_scope
    from app.database.repository import Repository

    init_db()
    with session_scope() as session:
        Repository(session).save_candidate_profile("Test", SKILLS, CandidatePreferences(countries=["India"]).to_dict())
    with TestClient(app) as client:
        saved = client.put("/api/profile/target-context", json={"text": CONTEXT}).json()
        assert saved["understood"]["level"] == 4 and saved["understood"]["avoid"] == ["frontend/mobile"]
        assert client.get("/api/profile").json()["profile"]["preferences"]["target_context"] == CONTEXT
        assert client.put("/api/profile/target-context", json={"text": ""}).json()["understood"] is None
        assert client.put("/api/profile/primary-resume", json={"filename": "missing.pdf"}).status_code == 404
