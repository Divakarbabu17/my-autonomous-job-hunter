from app.services.tailoring import check_tailored_resume


def test_truth_guard_accepts_master_resume_data() -> None:
    master = {
        "name": "Jane Engineer",
        "experience": [
            {"company": "Systems Lab", "title": "Senior Software Engineer", "start": "January 2020", "end": "Present"}
        ],
    }
    tailored = {
        "name": "Jane Engineer",
        "experience": [
            {"company": "Systems Lab", "title": "Senior Software Engineer", "start": "Jan 2020", "end": "Present"}
        ],
    }
    assert check_tailored_resume(master, tailored).passed


def test_truth_guard_rejects_unverified_employer_and_title() -> None:
    master = {
        "name": "Jane Engineer",
        "experience": [
            {"company": "Systems Lab", "title": "Software Engineer", "start": "2020", "end": "2023"}
        ],
    }
    tailored = {
        "name": "Jane Engineer",
        "experience": [
            {"company": "Invented Company", "title": "CTO", "start": "2024", "end": "Present"}
        ],
    }
    result = check_tailored_resume(master, tailored)
    assert not result.passed
    assert any("Invented Company" in warning for warning in result.warnings)
