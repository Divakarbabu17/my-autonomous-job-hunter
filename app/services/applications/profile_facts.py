"""Answer form questions from the user's application profile (job_application_profile.json).

The profile is the user's own statement of facts and their single source of truth for forms:
* Work authorisation and sponsorship follow the job's location: roles in India use
  ``if_role_is_in_india``, roles elsewhere ``if_role_is_outside_india``. Unknown location: ask.
* Dropdowns, radios and checkbox groups get the closest matching option; no match: ask (if required).
* A question the profile does not cover returns None, so the normal rules apply
  (optional: blank, required: the user is asked). Nothing is guessed: e.g. "worked at Stripe before?"
  is only answered for the companies listed in ``company_history``.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from app.services.applications.forms import FormField

INDIA_PLACES = re.compile(
    r"\bindia\b|bengaluru|bangalore|mumbai|\bdelhi\b|hyderabad|chennai|\bpune\b|gurugram|gurgaon|noida|kolkata|ahmedabad|kochi",
    re.I,
)
SANCTIONED = re.compile(r"belarus|cuba|iran|north korea|dprk|syria|crimea|donetsk|luhansk|russia", re.I)
PLACEHOLDER_OPTIONS = re.compile(r"^(select|choose|please select|--|—|-)", re.I)
CLOUDS = {"aws": "aws", "amazon web services": "aws", "azure": "azure", "gcp": "gcp", "google cloud": "gcp",
          "oracle cloud": "oci", "oci": "oci", "alibaba": "alibaba", "ibm cloud": "ibm"}
MONITORING = ("prometheus", "grafana", "datadog", "new relic", "splunk", "dynatrace", "elk", "kibana", "nagios", "zabbix")
GENERIC_WORDS = {"of", "the", "and", "a", "an", "in", "at", "for", "college", "university", "institute", "school",
                 "engineering", "technology", "science", "sciences", "india", "page", "site", "other", "degree"}
DEGREE_LEVELS = ("bachelor", "master", "doctor", "phd", "associate", "diploma", "high school")


def _get(data: dict[str, Any], *path: str) -> Any:
    for name in path:
        if not isinstance(data, dict):
            return None
        data = data.get(name)
    return data


def _text(value: Any) -> list[str] | None:
    """Profile value -> list of answer strings (booleans become Yes/No)."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, bool):
        return ["Yes" if value else "No"]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()] or None
    return [str(value)]


def _norm(text: str) -> str:
    text = re.sub(r"[’']s\b", "", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+ ]", " ", text)).strip()


def _years(value: Any) -> int | None:
    match = re.search(r"\d+", str(value or ""))
    return int(match.group()) if match else None


def role_in_india(job_country: str | None, job_location: str | None, label: str = "") -> bool | None:
    """True for a role in India, False for one elsewhere, None when we can't tell (then ask)."""
    if re.search(r"location\(?s?\)? you (have )?selected|selected above", label, re.I):
        return True  # the agent answers "where do you want to work" with the profile: India
    if INDIA_PLACES.search(label):
        return True
    if re.search(r"\b(united states|u\.s\.|usa|canada|united kingdom|\buk\b|ireland|germany|europe|singapore|australia)\b", label, re.I):
        return False
    if job_country and job_country.strip():
        return job_country.strip().lower() in ("india", "in", "ind")
    location = (job_location or "").strip()
    if INDIA_PLACES.search(location):
        return True
    if location and not re.fullmatch(r"(remote|anywhere|worldwide|global|hybrid)[\s,/()-]*", location, re.I):
        return False
    return None


def lookup(f: FormField, profile: dict[str, Any], *, company: str = "", job_country: str | None = None,
           job_location: str | None = None) -> list[str] | None:
    """The profile's answer to this question, or None when the profile doesn't cover it."""
    label = f.label or ""
    role = f.role

    def has(pattern: str) -> bool:
        return re.search(pattern, label, re.I) is not None

    p = profile.get("profile", {}) or {}
    pay = profile.get("compensation_and_availability", {}) or {}
    auth = profile.get("work_authorization", {}) or {}
    compliance = profile.get("compliance_and_sanctions", {}) or {}
    history = profile.get("company_history", {}) or {}
    tech = profile.get("experience_and_technical", {}) or {}
    meta = profile.get("application_meta_and_demographics", {}) or {}
    consents = profile.get("standard_consents_and_acknowledgements", {}) or {}
    education = p.get("education", {}) or {}

    # --- sanctions / export control ---
    if SANCTIONED.search(label):
        if has(r"citizen"):
            return _text(compliance.get("most_recent_citizenship_cuba_iran_dprk_syria"))
        if has(r"permanent resid"):
            return _text(compliance.get("most_recent_permanent_residency_cuba_iran_dprk_syria"))
        if has(r"locat|resid|based|live|present"):
            return _text(compliance.get("located_in_restricted_regions_belarus_cuba_iran_dprk_syria_russia_annexed_ukraine"))
        return None
    if has(r"export control|sanction"):
        return _text(compliance.get("us_sanctions_export_controls_applies"))
    if has(r"greece|spain|portugal") and has(r"locat|resid|based|live"):
        return _text(auth.get("located_in_greece_spain_portugal_ireland_uk"))

    # --- previous employment at this employer: only companies the profile lists ---
    if has(r"\b(previously|ever|before|formerly|in the past)\b") and has(r"\b(work|worked|employ|employed|intern)"):
        haystack = _norm(label).replace(" ", "") + " " + _norm(company).replace(" ", "")
        for key, value in history.items():
            name = key.removeprefix("previously_worked_at_").replace("_", "")
            if name and name in haystack:
                return _text(value)
        return None

    # --- right to work ---
    if has(r"(source|basis) of (your )?right to work|right to work (is )?(based|derived)|how do you have the right"):
        return _text(auth.get("source_of_right_to_work"))
    if has(r"unrestricted right to work|which countr(y|ies).*right to work|right to work in which"):
        return _text(auth.get("unrestricted_right_to_work_countries"))
    if role in ("sponsorship", "work_authorization"):
        india = role_in_india(job_country, job_location, label)
        if india is None:
            return None
        branch = auth.get("if_role_is_in_india" if india else "if_role_is_outside_india") or {}
        key = "requires_sponsorship_now_or_future" if role == "sponsorship" else "legally_authorized_in_target_country"
        return _text(branch.get(key))

    # --- standard consents (only these four; other declarations still go to the user) ---
    if has(r"policy|acknowledg|consent|agree|certif|confirm|attest|true and|accurate"):
        if has(r"\bai\b|artificial intelligence"):
            return _text(consents.get("ai_responsible_use_policy_acknowledged"))
        if has(r"demographic|self[- ]identif|voluntary (self|disclosure)|diversity"):
            return _text(consents.get("demographic_data_collection_consent"))
        if has(r"privacy"):
            return _text(consents.get("privacy_policy_acknowledged"))
        if has(r"true and (correct|complete|accurate)|accurate and complete|correct and complete|certify that"):
            return _text(consents.get("information_is_true_and_correct_certification"))
        if role == "legal":
            return None

    # --- demographics: gender only; everything else keeps the decline/blank rule ---
    if role == "eeo":
        if has(r"\bgender\b|\bsex\b") and not has(r"transgender|orientation|differ"):
            return _text(meta.get("gender_identity"))
        return None

    # --- experience ---
    total = _years(tech.get("total_years_experience"))
    # "experience with Kubernetes" is about one skill: the overall total doesn't answer it.
    skill_specific = has(r"\b(with|using)\b") or has(
        r"\bin\b\s+(?!(the )?(industry|total|software|tech|it\b|engineering|professional|overall))")
    asks_list = (f.options and len(f.options) > 2) or (not f.options and has(r"^\s*(which|what|list|name)\b"))
    threshold = re.search(r"(\d+)\s*\+?\s*(or more |plus )?years", label, re.I)
    if threshold and total is not None and not has(r"how many") and not skill_specific:
        wanted = int(threshold.group(1))
        strict = has(rf"(more than|over|greater than|exceed\w*)\s*{wanted}")
        if wanted < total or (wanted == total and not strict):
            return ["Yes"]
        if wanted > total:
            return ["No"]
        return None  # "more than 11" with "11+": the profile can't say
    if has(r"years of (professional |total |overall |work |industry )?experience|how many years|total experience") \
            and not skill_specific:
        return [str(total)] if f.kind == "number" and total is not None else _text(tech.get("total_years_experience"))
    if has(r"\b(led|lead|leading|managed|manage)\b.*\bteams?\b|\bteam lead"):
        return _text(tech.get("technically_led_a_team"))
    named_clouds = {v for k, v in CLOUDS.items() if re.search(rf"\b{re.escape(k)}\b", label, re.I)}
    if has(r"public cloud|cloud (platform|provider|service)") or named_clouds:
        mine = {CLOUDS.get(c.lower(), c.lower()) for c in tech.get("public_cloud_platforms", []) or []}
        if asks_list:
            return _text(tech.get("public_cloud_platforms"))
        if named_clouds and not named_clouds & mine:
            return None  # e.g. "GCP experience?": the profile doesn't say
        return _text(tech.get("public_cloud_experience"))
    named_tools = {t for t in MONITORING if t in label.lower()}
    if has(r"monitoring|observability") or named_tools:
        mine = {t.lower() for t in tech.get("monitoring_tools_used", []) or []}
        if asks_list:
            return _text(tech.get("monitoring_tools_used"))
        if named_tools and not named_tools & mine and not has(r"equivalent|similar|or other"):
            return None
        return _text(tech.get("monitoring_tools_prometheus_grafana_equivalent"))
    if has(r"\blanguages?\b") and not has(r"programming|coding|scripting"):
        return _text(p.get("languages_spoken_fluently"))

    # --- education ---
    if has(r"\b(school|university|college|institution|alma mater)\b"):
        return _text(education.get("institution"))
    if has(r"field of study|discipline|\bmajor\b|speciali[sz]ation|\bbranch\b"):
        return _text(education.get("field_of_study"))
    if has(r"graduat|year of (completion|passing)|passing year"):
        return _text(education.get("graduation_year")) if f.kind != "date" else None
    if has(r"\bdegree\b|qualification|level of education"):
        return _text(education.get("degree"))

    # --- pay and availability ---
    if has(r"(current|present|existing) (ctc|salary|compensation|package|pay)"):
        return _text(pay.get("current_ctc")) if f.kind != "number" else None
    if has(r"currency"):
        return None
    if role == "salary" or (has(r"expect|desired") and has(r"salary|ctc|compensation|pay")):
        return _text(pay.get("expected_ctc_or_salary")) if f.kind != "number" else None
    if has(r"notice period"):
        return _text(pay.get("notice_period"))
    if role == "notice_period" or has(r"start date|when can you start|available to (start|join)|earliest"):
        return _text(pay.get("available_to_start")) if f.kind != "date" else None
    if has(r"how did you (hear|find|learn|come)|where did you (hear|find|learn|see)|hear about"):
        return _text(meta.get("how_did_you_hear_about_opportunity"))

    # --- employment ---
    if has(r"previous (full[- ]time )?(employer|company)") and not has(r"current|most recent"):
        return _text(p.get("previous_full_time_company"))
    if has(r"previous (full[- ]time )?(job )?(title|role|position)") and not has(r"current|most recent"):
        return _text(p.get("previous_full_time_job_title"))
    if role == "current_company":
        return _text(p.get("current_company"))
    if role == "current_title":
        return _text(p.get("most_recent_job_title"))

    # --- location (never as the answer to a yes/no question such as "do you plan to work remotely?") ---
    if has(r"^\s*(if\b[^?]*?,\s*)?(do|does|are|is|will|would|have|has|can|could|should)\b"):
        return None
    if has(r"\b(cities|locations)\b") or has(r"(preferred|willing|open|available).{0,30}\b(locations?|city|cities)\b"):
        if not has(r"relocat"):
            return _text(p.get("cities_available_to_work"))
    if has(r"anticipate working|countr(y|ies) .*(work|working) in"):
        return _text(p.get("country"))
    if has(r"\bcountry\b") and not has(r"citizen|code"):
        return _text(p.get("country"))
    if role == "city":
        return _text(p.get("city"))
    return None


def closest_option(options: list[str], value: str) -> str | None:
    """The form option that best matches the profile's value, or None when nothing is close."""
    candidates = [(o, _norm(o)) for o in options if o.strip() and not PLACEHOLDER_OPTIONS.match(o.strip())]
    wanted = _norm(value)
    if not wanted or not candidates:
        return None
    for option, normed in candidates:
        if normed == wanted:
            return option
    if wanted in ("yes", "no"):
        return next((o for o, n in candidates if n.split(" ")[0] == wanted), None)
    level = next((lvl for lvl in DEGREE_LEVELS if lvl in wanted), None)
    if level:
        same = [(o, n) for o, n in candidates if level in n]
        if not same:
            return None
        candidates = same
        if len(same) == 1:
            return same[0][0]
    number = _years(value) if re.fullmatch(r"\d+\s*\+?", value.strip()) else None
    if number is not None:
        for option, normed in candidates:
            span = re.search(r"(\d+)\s*(?:-|to)\s*(\d+)", normed)
            if span and int(span.group(1)) <= number <= int(span.group(2)):
                return option
            plus = re.search(r"(\d+)\s*\+|(\d+) (or more|plus)", normed)
            if plus and number >= int(plus.group(1) or plus.group(2)):
                return option
    def within(small: str, big: str) -> bool:
        return len(small) >= 3 and re.search(rf"(^| ){re.escape(small)}( |$)", big) is not None

    for option, normed in candidates:
        if within(wanted, normed) or within(normed, wanted):
            return option
    # Fuzzy match: the distinctive words must agree ("Example College" is not "RV College").
    words = set(wanted.split()) - GENERIC_WORDS
    if not words:
        return None
    scored = sorted(
        ((len(words & set(n.split())), difflib.SequenceMatcher(None, wanted, n).ratio(), o) for o, n in candidates),
        reverse=True,
    )
    best_overlap, best_ratio, best = scored[0]
    if best_overlap * 2 >= len(words) and best_ratio >= 0.5:
        return best
    return None


def fit_to_field(f: FormField, values: list[str]) -> list[str]:
    """Shape the profile's values for this input. Empty list: they don't fit (ask the user)."""
    if f.kind == "checkbox" and len(f.options) <= 1:
        # A single box ("I agree"): tick only for a yes; a "no" on a required box is the user's call.
        return ["Yes"] if values and _norm(values[0]) in ("yes", "true") else []
    if f.options and f.kind in ("select", "radio", "checkbox"):
        chosen = list(dict.fromkeys(c for c in (closest_option(f.options, v) for v in values) if c))
        if f.kind in ("select", "radio"):
            return chosen[:1]
        return chosen
    if f.kind == "number":
        number = _years(values[0]) if values else None
        return [str(number)] if number is not None and re.fullmatch(r"\s*\d+\s*\+?\s*", values[0]) else []
    return [", ".join(values)]
