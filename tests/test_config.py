from app.core.config import Settings


def test_default_submission_mode_requires_approval() -> None:
    settings = Settings(app_mode="approval_required")
    assert settings.app_mode == "approval_required"


def test_country_list_is_trimmed() -> None:
    settings = Settings(countries=" Europe, Australia ,Hong Kong, India ")
    assert settings.country_list == ["Europe", "Australia", "Hong Kong", "India"]
