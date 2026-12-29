from app.services.duplicate_detection import DuplicateMatch, duplicate_application


def test_duplicate_detector_normalizes_company_and_similar_title() -> None:
    prior = [DuplicateMatch("Example Systems Inc.", "Senior Backend Software Engineer", "Submitted")]
    duplicates = duplicate_application("Example Systems", "Senior Backend Engineer", prior)
    assert len(duplicates) == 1


def test_duplicate_detector_allows_different_roles() -> None:
    prior = [DuplicateMatch("Example Systems Inc.", "Frontend Engineer", "Submitted")]
    duplicates = duplicate_application("Example Systems", "Backend Platform Engineer", prior)
    assert duplicates == []
