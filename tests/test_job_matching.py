from app.services.job_matching import match_job


def test_matching_returns_apply_for_strong_match() -> None:
    result = match_job(
        title="Senior AI Platform Engineer",
        description="Python distributed systems Kubernetes CUDA vLLM model serving",
        location="Berlin",
        visa_sponsorship=True,
        relocation_supported=True,
        profile_skills=["Python", "Distributed Systems", "Kubernetes", "CUDA", "vLLM"],
        target_titles=["AI Platform Engineer", "GPU Infrastructure Engineer"],
        min_score=70,
    )
    assert result.match_score >= 70
    assert result.recommendation == "Apply"
    assert "Python" in result.matching_skills


def test_matching_returns_skip_for_weak_match() -> None:
    result = match_job(
        title="Junior Designer",
        description="Figma and visual design",
        location=None,
        visa_sponsorship=False,
        relocation_supported=False,
        profile_skills=["C++", "Go", "Kubernetes", "Python"],
        target_titles=["AI Infrastructure Engineer"],
    )
    assert result.recommendation == "Skip"
