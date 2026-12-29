"""The user's application profile (job_application_profile.json) as the source of truth for forms.

Uses a made-up profile; browser tests run against the mocked careers site in tests/mock_ats.py.
"""

from __future__ import annotations

import copy

from app.services.applications import pipeline
from app.services.applications.answers import ApplicantContext, build_plan
from app.services.applications.forms import FormField, parse_form
from app.services.applications.profile_facts import closest_option, fit_to_field, lookup, role_in_india
from tests.mock_ats import form_page
from tests.test_applications import app_row, ats, browser_channel, clean, make_job, run, save_profile  # noqa: F401

FAKE_PROFILE = {
    "profile": {
        "full_name": "Asha Example Rao", "email": "asha@example.test", "phone": "+91 90000 00000",
        "country": "India", "city": "Bengaluru", "linkedin_profile": "https://www.linkedin.com/in/asha-example",
        "current_company": "Examplesoft", "most_recent_job_title": "Platform Engineer",
        "previous_full_time_company": "Acme Corp", "previous_full_time_job_title": "Cloud Developer",
        "education": {"degree": "Bachelor of Engineering", "field_of_study": "Information Science",
                      "institution": "Example College of Engineering", "graduation_year": "2013"},
        "languages_spoken_fluently": ["English", "Kannada"],
        "cities_available_to_work": ["Bengaluru", "Remote"],
    },
    "compensation_and_availability": {"current_ctc": "30 LPA", "expected_ctc_or_salary": "Negotiable / Open",
                                      "notice_period": "Immediate", "available_to_start": "Immediately"},
    "work_authorization": {
        "unrestricted_right_to_work_countries": ["India"], "source_of_right_to_work": "Citizenship",
        "located_in_greece_spain_portugal_ireland_uk": "No",
        "if_role_is_in_india": {"legally_authorized_in_target_country": "Yes", "requires_sponsorship_now_or_future": "No"},
        "if_role_is_outside_india": {"legally_authorized_in_target_country": "No", "requires_sponsorship_now_or_future": "Yes"},
    },
    "compliance_and_sanctions": {
        "located_in_restricted_regions_belarus_cuba_iran_dprk_syria_russia_annexed_ukraine": "No",
        "most_recent_citizenship_cuba_iran_dprk_syria": "No",
        "most_recent_permanent_residency_cuba_iran_dprk_syria": "No",
        "us_sanctions_export_controls_applies": "None of the above",
    },
    "company_history": {"previously_worked_at_mongodb": "No"},
    "experience_and_technical": {"total_years_experience": "11+", "more_than_9_years_experience": "Yes",
                                 "technically_led_a_team": "Yes", "public_cloud_experience": "Yes",
                                 "public_cloud_platforms": ["AWS", "Azure"],
                                 "monitoring_tools_prometheus_grafana_equivalent": "Yes",
                                 "monitoring_tools_used": ["Prometheus", "Grafana"]},
    "application_meta_and_demographics": {"how_did_you_hear_about_opportunity": "Company Website", "gender_identity": "Male"},
    "standard_consents_and_acknowledgements": {"privacy_policy_acknowledged": True, "demographic_data_collection_consent": True,
                                               "information_is_true_and_correct_certification": True,
                                               "ai_responsible_use_policy_acknowledged": True},
}


def field(label: str, kind: str = "text", options=None, role: str | None = None, required: bool = True) -> FormField:
    from app.services.applications.forms import ROLE_PATTERNS

    if role is None:
        role = next((r for r, pattern in ROLE_PATTERNS if pattern.search(label)), "custom")
    return FormField("k", label, kind, required, options or [], role)


def ask(label: str, kind: str = "text", options=None, company: str = "Acme", country: str | None = "Germany", location: str | None = None):
    return lookup(field(label, kind, options), FAKE_PROFILE, company=company, job_country=country, job_location=location)


# ------------------------------------------------------------------ rules (no browser)
def test_work_authorisation_and_sponsorship_follow_the_job_location() -> None:
    auth = "Are you legally authorized to work in the country where this role is located?"
    sponsor = "Will you now or in the future require sponsorship for employment visa status?"
    assert ask(auth, country="India") == ["Yes"] and ask(sponsor, country="India") == ["No"]
    assert ask(auth, country="Germany") == ["No"] and ask(sponsor, country="Germany") == ["Yes"]
    assert ask(auth, country=None, location="Bengaluru, Karnataka") == ["Yes"]
    assert ask(auth, country=None, location="Dublin, Ireland") == ["No"]
    assert ask(auth, country=None, location="Remote") is None  # can't tell: the user is asked
    assert ask("Are you authorized to work in India?", country="Germany") == ["Yes"]  # the question names India
    assert role_in_india(None, None) is None


def test_profile_answers_common_screening_questions() -> None:
    assert ask("Who is your current or previous employer?") == ["Examplesoft"]
    assert ask("What is your current or previous job title?") == ["Platform Engineer"]
    assert ask("Previous employer") == ["Acme Corp"]
    assert ask("Notice period") == ["Immediate"]
    assert ask("Current CTC") == ["30 LPA"]
    assert ask("Expected salary") == ["Negotiable / Open"]
    assert ask("Expected salary", kind="number") is None  # never turns "Negotiable" into a number
    assert ask("How did you hear about this opportunity?") == ["Company Website"]
    assert ask("Were you referred by a current employee?") is None
    assert ask("School") == ["Example College of Engineering"]
    assert ask("Degree") == ["Bachelor of Engineering"]
    assert ask("Field of study") == ["Information Science"]
    assert ask("Please select the country where you currently reside.") == ["India"]
    assert ask("Location (City)") == ["Bengaluru"]
    assert ask("Which cities are you available to work in?") == ["Bengaluru", "Remote"]
    assert ask("Are you willing to work from the office 3 days a week?") is None
    assert ask("If this role offers the option to work from a remote location, do you plan to work remotely?") is None
    assert ask("Please select the country or countries you anticipate working in for this role.") == ["India"]
    assert ask("Which languages do you speak fluently?") == ["English", "Kannada"]
    assert ask("Gender") == ["Male"]
    assert ask("Race / Ethnicity") is None  # other demographics: unchanged (declined or blank)
    assert ask("How many years of experience do you have?", kind="number") == ["11"]
    assert ask("Do you have more than 9 years of experience?") == ["Yes"]
    assert ask("Do you have 15+ years of experience?") == ["No"]
    assert ask("Do you have 5+ years of experience with Rust?") is None  # skill-specific: not the total
    assert ask("Have you technically led a team?") == ["Yes"]
    assert ask("Do you have public cloud experience?") == ["Yes"]
    assert ask("Do you have experience with GCP?") is None
    assert ask("Experience with Prometheus, Grafana or equivalent monitoring tools?") == ["Yes"]
    assert ask("Do you use Datadog?") is None


def test_compliance_history_and_consents() -> None:
    assert ask("Are you located in Belarus, Cuba, Iran, North Korea, Syria, Russia or Crimea?") == ["No"]
    assert ask("Is your most recent citizenship Cuba, Iran, DPRK or Syria?") == ["No"]
    assert ask("Do U.S. sanctions or export controls apply to you?") == ["None of the above"]
    assert ask("What is the source of your right to work?") == ["Citizenship"]
    assert ask("Have you previously worked at MongoDB?") == ["No"]
    assert ask("Have you ever been employed by Stripe or a Stripe affiliate?", company="Stripe") is None
    assert ask("I acknowledge the Privacy Policy", kind="checkbox") == ["Yes"]
    assert ask("I certify that the information provided is true and correct", kind="checkbox") == ["Yes"]
    assert ask("I have read the Responsible AI Use Policy and acknowledge it", kind="checkbox") == ["Yes"]
    assert ask("I agree to the arbitration agreement", kind="checkbox") is None  # not in the profile: user


def test_closest_option_picks_the_right_dropdown_entry() -> None:
    assert closest_option(["British Indian Ocean Territory", "Germany", "India"], "India") == "India"
    assert closest_option(["British Indian Ocean Territory", "Germany"], "India") is None
    assert closest_option(["Master of Engineering", "Bachelor's Degree", "High School"], "Bachelor of Engineering") == "Bachelor's Degree"
    assert closest_option(["0-2 years", "3-5", "6-10 years", "10+ years"], "11+") == "10+ years"
    assert closest_option(["Yes, I acknowledge", "No"], "Yes") == "Yes, I acknowledge"
    assert closest_option(["Yes", "None of the above"], "No") is None
    assert closest_option(["Select...", "LinkedIn", "Company website / careers page"], "Company Website") == "Company website / careers page"
    assert closest_option(["RV College of Engineering", "Other"], "Example College of Engineering") is None
    assert closest_option(["Prefer not to say", "Male", "Female"], "Male") == "Male"
    checkboxes = FormField("c", "Which public cloud platforms have you used?", "checkbox", True, ["AWS", "Google Cloud (GCP)", "Microsoft Azure"])
    assert fit_to_field(checkboxes, ["AWS", "Azure"]) == ["AWS", "Microsoft Azure"]


def context(profile=None) -> ApplicantContext:
    return ApplicantContext(
        contact={"first_name": "Asha", "last_name": "Example Rao", "email": "asha@example.test", "phone": "+91 90000 00000"},
        contact_verified=True, full_name="Asha Example Rao", headline=None, years_experience=11, skills=[],
        resumes=[], saved_answers=[{"question": "Notice period", "key": "notice period", "answer": "3 months", "role": "notice_period"}],
        application_profile=FAKE_PROFILE if profile is None else profile,
    )


def test_plan_uses_the_profile_before_saved_answers_and_by_location() -> None:
    schema = parse_form(form_page("screening").decode(), "http://x/jobs/screening")
    plans = {}
    for country in ("Germany", "India"):
        plan = build_plan(schema, context(), company="Acme", title="SRE", job_skills=[], matching_skills=[], job_country=country)
        plans[country] = {a.key: a.value for a in plan.answers}
        assert [p.key for p in plan.pending] == ["resume"]  # no resume in this context; everything else answered
    de, india = plans["Germany"], plans["India"]
    assert (de["auth"], de["sponsor"], india["auth"], india["sponsor"]) == ("No", "Yes", "Yes", "No")
    assert de["country"] == "India" and de["years"] == "10+ years" and de["nine"] == "Yes"
    assert de["degree"] == "Bachelor's Degree" and de["source"] == "Company website" and de["gender"] == "Male"
    assert de["notice"] == "Immediate"  # the profile wins over the older saved answer ("3 months")
    assert de["ctc"] == "30 LPA" and de["mongodb"] == "No" and de["sanctions"] == "No" and de["privacy"] == "Yes"
    assert "portfolio_note" not in de and "linkedin" not in de  # optional and not known: blank
    without = build_plan(schema, context(profile={}), company="Acme", title="SRE", job_skills=[], matching_skills=[], job_country="Germany")
    assert {"auth", "sponsor", "mongodb", "privacy"} <= {p.key for p in without.pending}  # old behaviour unchanged


def test_unknown_required_question_still_pauses_for_the_user() -> None:
    profile = copy.deepcopy(FAKE_PROFILE)
    profile["company_history"] = {}
    schema = parse_form(form_page("screening").decode(), "http://x/jobs/screening")
    plan = build_plan(schema, context(profile), company="Acme", title="SRE", job_skills=[], matching_skills=[], job_country="Germany")
    assert {p.key for p in plan.pending} == {"resume", "mongodb"}
    remote = build_plan(schema, context(), company="Acme", title="SRE", job_skills=[], matching_skills=[], job_country=None, job_location="Remote")
    assert {p.key for p in remote.pending} == {"resume", "auth", "sponsor"}


# ------------------------------------------------------------------ end to end (browser + API)
def test_screening_form_is_submitted_from_the_profile(clean, ats, browser_channel) -> None:
    save_profile(clean, application_profile=FAKE_PROFILE)
    app_id = pipeline.queue_application(make_job(f"{ats.base}/jobs/screening"))["id"]  # job in Germany
    before = len(ats.submissions)
    assert run(app_id, "submit", channel=browser_channel) == "Applied"
    sent = ats.submissions[before:]
    assert len(sent) == 1 and sent[0]["form"] == "screening"
    fields = sent[0]["fields"]
    assert (fields["auth"], fields["sponsor"], fields["country"], fields["years"]) == ("0", "Yes", "India", "10+ years")
    assert (fields["nine"], fields["degree"], fields["source"], fields["mongodb"]) == ("y", "Bachelor's Degree", "Company website", "no")
    assert (fields["notice"], fields["ctc"], fields["sanctions"], fields["privacy"], fields["gender"]) == ("Immediate", "30 LPA", "no", "ack", "Male")
    row = app_row(app_id)
    assert row["confirmation_reference"] and row["status"] == "Applied"


def test_application_profile_api_confirms_contact_and_requeues_waiting(clean, ats, browser_channel) -> None:
    from fastapi.testclient import TestClient

    from app.api.main import app

    save_profile(clean, verified=False, contact={})
    waiting = pipeline.queue_application(make_job(f"{ats.base}/jobs/screening"))["id"]
    run(waiting, channel=browser_channel)
    assert app_row(waiting)["status"] == "Human Action Required"

    with TestClient(app) as client:
        assert client.put("/api/profile/application-profile", json={"profile": {"full_name": "x"}}).status_code == 422
        saved = client.put("/api/profile/application-profile", json=FAKE_PROFILE).json()
        assert saved["contact_verified"] is True and saved["requeued_applications"] == [waiting]
        assert {"first_name", "last_name", "email", "phone", "linkedin", "city"} <= set(saved["contact_fields"])
        assert client.get("/api/profile/application-profile").json()["application_profile"]["profile"]["city"] == "Bengaluru"
        profile = client.get("/api/profile").json()
        assert profile["profile"]["preferences"]["contact"]["last_name"] == "Example Rao"
    assert app_row(waiting)["status"] == "Queued"
    assert run(waiting, channel=browser_channel) == "Applied"
