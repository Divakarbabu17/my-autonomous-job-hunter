import json
import sys
from pathlib import Path

# `streamlit run app/dashboard/main.py` only puts this file's folder on sys.path; make the
# project root importable however Streamlit is launched (bare `streamlit` or `python -m`).
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import base64  # noqa: E402
from datetime import datetime  # noqa: E402

import httpx  # noqa: E402
import streamlit as st  # noqa: E402

from app.core.config import settings  # noqa: E402

API_URL = settings.resolved_api_base_url
SPONSORSHIP_BADGE = {
    "confirmed": "✅ confirmed", "possible": "🟡 possible", "unknown": "❔ unknown", "unavailable": "⛔ unavailable",
}


def api(method: str, path: str, timeout: float = 15, **kwargs):
    """Call the API; returns parsed JSON or None after showing the error."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"API not reachable at {API_URL}: {exc}")
        return None
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"{method} {path} failed ({response.status_code}): {detail}")
        return None
    return response.json()


def api_bytes(path: str) -> bytes | None:
    try:
        response = httpx.request("GET", f"{API_URL}{path}", timeout=30)
    except httpx.HTTPError:
        return None
    return response.content if response.status_code == 200 else None


def when(value: str | None) -> str:
    if not value:
        return "never"
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M UTC")


st.set_page_config(page_title=settings.app_name, page_icon="A", layout="wide")
st.title(settings.app_name)
st.caption("Local, manually controlled job search assistant: nothing is ever submitted without you.")

status = api("GET", "/api/status") or {"state": "Unknown", "mode": settings.app_mode}
options = api("GET", "/api/options") or {}
profile = (api("GET", "/api/profile") or {}).get("profile")
history = api("GET", "/api/discovery/history") or {"history": [], "tasks": {}, "last_successful_discovery": None}

app_summary = api("GET", "/api/my-applications/summary") or {"counts": {}, "mode": settings.app_mode}
needs_action_count = app_summary.get("counts", {}).get("Human Action Required", 0)
if needs_action_count:
    st.warning(f"🔔 {needs_action_count} application(s) need your action (CAPTCHA, a question or a declaration). "
               "Open **My applications** to finish them.")
connections_data = api("GET", "/api/connections") or {"connections": [], "needs_action": []}
for item in connections_data["connections"]:
    if item.get("needs_action"):
        st.warning(f"🔔 {item['label']}: {(item.get('latest_refresh') or {}).get('detail') or item.get('detail') or 'needs your action'} "
                   "Open **Account connections**.")
connections_label = "Account connections" + (" (!)" if connections_data["needs_action"] else "")
overview, profile_tab, jobs_tab, apps_tab, review_tab, history_tab, connections_tab = st.tabs(
    ["Overview", "Profile", "Jobs", f"My applications ({needs_action_count})" if needs_action_count else "My applications",
     "Review queue", "Discovery history", connections_label]
)

# ---------------------------------------------------------------- Overview
with overview:
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    col1.metric("Agent status", status["state"])
    if col2.button("Start Agent", width="stretch", disabled=profile is None):
        if api("POST", "/api/start", timeout=30) is not None:
            st.rerun()
    if col3.button("Stop Agent", width="stretch"):
        with st.spinner("Stopping after the current task finishes..."):
            if api("POST", "/api/stop", timeout=300) is not None:
                st.rerun()
    if col4.button("Discover now", width="stretch", disabled=profile is None):
        result = api("POST", "/api/discovery/run")
        if result:
            st.success(f"Queued {result['enqueued']} boards" if result["enqueued"] else result["reason"])
            if result.get("note"):
                st.info(result["note"])
    if profile is None:
        st.warning("Start here: open the **Profile** tab and upload your resume. The agent needs it to search and match.")

    approved_sites = app_summary.get("allowed_domains") or []
    if app_summary.get("auto_submit"):
        mode = "Automatic submission"
        mode_text = ("the agent submits as soon as every answer is known, on approved sites only ("
                     + (", ".join(approved_sites) if approved_sites else "none approved yet: everything comes to you") + ")")
    else:
        mode = "Approval required"
        mode_text = "the agent fills in applications and waits for you to press **Approve and submit**"
    queue_text = "processes your Apply matches automatically" if app_summary.get("auto_apply") else "applies only when you press **Apply with the agent**"
    st.info(
        f"Submission: **{mode}**: {mode_text}. The agent {queue_text}. CAPTCHAs, verification codes, declarations "
        "and questions it can't answer always come to you under **My applications → Needs your action**."
    )
    counts = app_summary.get("counts", {})
    a1, a2, a3 = st.columns(3)
    a1.metric("Needs your action", counts.get("Human Action Required", 0))
    a2.metric("Ready to submit", counts.get("Ready to Submit", 0))
    a3.metric("Submitted", sum(counts.get(s, 0) for s in ("Applied", "Interview", "Rejected")))

    matches = api("GET", "/api/matches") or []
    applications = api("GET", "/api/applications") or []
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Jobs discovered", len(matches))
    m2.metric(f"Relevant (≥{settings.min_match_score})", len([m for m in matches if m["match"]["score"] >= settings.min_match_score]))
    m3.metric("Awaiting your approval", len([a for a in applications if a["status"] == "Ready for Review"]))
    m4.metric("Approved", len([a for a in applications if a["status"] == "Approved"]))
    m5.metric("Applied", len([a for a in applications if a["status"] == "Applied"]))
    tasks = history.get("tasks", {})
    st.caption(
        f"Last successful discovery: **{when(history.get('last_successful_discovery'))}** · "
        f"tasks pending {tasks.get('pending', 0)}, running {tasks.get('in_progress', 0)}, "
        f"failed {tasks.get('failed', 0)} · checks every {settings.discovery_interval_minutes} min while running"
    )

# ---------------------------------------------------------------- Profile
with profile_tab:
    st.subheader("1. Upload your resume")
    st.caption("Skills, years of experience, location and job titles are read from your resume only, never invented. "
               "Upload more than one resume to combine them.")
    uploads = st.file_uploader(
        "Resume (.md, .txt, .pdf, .docx)", type=["md", "txt", "pdf", "docx"], accept_multiple_files=True,
    )
    replace = st.checkbox("Replace my existing profile (instead of adding to it)", value=profile is None)
    if uploads and st.button("Read resume(s)", type="primary"):
        for index, upload in enumerate(uploads):
            result = api("POST", "/api/profile/resume", timeout=60, json={
                "filename": upload.name,
                "content_base64": base64.b64encode(upload.getvalue()).decode(),
                "replace_existing": replace and index == 0,
            })
            if result:
                extracted = result["extracted"]
                st.success(f"{upload.name}: {len(extracted['skills'])} skills, "
                           f"{extracted['years_experience'] or '?'} years, location {extracted['current_location'] or 'not found'}")
        st.rerun()

    if profile:
        prefs = profile["preferences"]
        st.subheader("2. Check what was found")
        st.write(f"**{profile['name'] or 'Name not found'}**: {prefs.get('headline') or ''}")
        st.write("**Skills from your resume:** " + ", ".join(profile["skills"]))
        resume_names = [r["filename"] for r in prefs.get("resumes", [])]
        st.caption("Resumes: " + ", ".join(resume_names))
        if resume_names:
            current_primary = prefs.get("primary_resume") or ""
            choices = [""] + resume_names
            chosen = st.selectbox("Primary resume (uploaded to Naukri on every login)", choices,
                                  index=choices.index(current_primary) if current_primary in choices else 0,
                                  format_func=lambda n: n or "Latest PDF/DOCX (automatic)")
            if chosen and chosen != current_primary and st.button("Use as primary resume"):
                if api("PUT", "/api/profile/primary-resume", json={"filename": chosen}):
                    st.rerun()

        st.subheader("3. Where and what to search")
        country_choices = options.get("regions", []) + options.get("countries", [])
        family_names = options.get("families", {})
        with st.form("preferences"):
            countries = st.multiselect("Countries / regions to search", country_choices,
                                       default=[c for c in prefs.get("countries", []) if c in country_choices])
            c1, c2, c3 = st.columns(3)
            current_options = [""] + options.get("countries", [])
            current = c1.selectbox("You live in", current_options,
                                   index=current_options.index(prefs.get("current_country") or ""))
            needs_sponsorship = c2.checkbox("I need visa sponsorship outside my country",
                                            value=prefs.get("needs_sponsorship", True))
            relocate = c3.checkbox("I'm willing to relocate", value=prefs.get("willing_to_relocate", True))
            years = st.number_input("Years of experience", 0, 60, value=int(prefs.get("years_experience") or 0))
            families = st.multiselect("Profile families", list(family_names),
                                      default=prefs.get("families", []), format_func=lambda key: family_names.get(key, key))
            suggestions = list(dict.fromkeys(
                prefs.get("target_titles", []) + [t for f in families for t in options.get("family_titles", {}).get(f, [])]
            ))
            titles = st.multiselect("Job titles to search for (suggested from your resume)", suggestions,
                                    default=prefs.get("target_titles", []))
            extra = st.text_input("Add more job titles (comma separated)")
            if st.form_submit_button("Save and re-score jobs", type="primary"):
                titles = list(dict.fromkeys(titles + [t.strip() for t in extra.split(",") if t.strip()]))
                result = api("PUT", "/api/profile", json={
                    "countries": countries, "target_titles": titles, "families": families,
                    "current_country": current or None, "needs_sponsorship": needs_sponsorship,
                    "willing_to_relocate": relocate, "years_experience": int(years) or None,
                })
                if result:
                    st.success(f"Saved. Re-scored {result['rescored_jobs']} jobs.")
                    st.rerun()

        st.subheader("Target role context")
        st.caption("Describe the job you want in your own words: role, domain, level, architecture focus, and what to avoid. "
                   "Jobs are then ranked on their actual responsibilities, system scope and seniority against this and your "
                   "resume, not just shared keywords (45% of the score; the rest is the keyword/fact score).")
        with st.form("target_context"):
            context_text = st.text_area(
                "What I'm looking for", prefs.get("target_context", ""), height=120, max_chars=4000,
                placeholder="e.g. Staff-level AI infrastructure role: distributed inference/serving architecture at scale, "
                            "high availability, technical leadership. Not interested in frontend.")
            if st.form_submit_button("Save context and re-score jobs", type="primary"):
                saved = api("PUT", "/api/profile/target-context", json={"text": context_text}, timeout=120)
                if saved:
                    understood = saved.get("understood")
                    if understood:
                        level_names = {1: "junior", 2: "mid-level", 3: "senior", 4: "staff/principal/lead", 5: "director"}
                        st.success(f"Re-scored {saved['rescored_jobs']} jobs. Understood: level "
                                   f"{level_names.get(understood['level'], 'not stated')}; domains "
                                   f"{', '.join(understood['domains']) or 'none recognised'}; focus "
                                   f"{', '.join(understood['focus']) or 'none recognised'}; avoid "
                                   f"{', '.join(understood['avoid']) or 'nothing'}.")
                    else:
                        st.success(f"Context cleared; re-scored {saved['rescored_jobs']} jobs on keywords and facts only.")

        st.subheader("4. Contact details for applications")
        contact = prefs.get("contact", {})
        if prefs.get("contact_verified"):
            st.success("Confirmed. The agent fills application forms with exactly these details.")
        else:
            st.warning("Read from your resume; check and confirm them. Nothing is filled in on any form until you do.")
        with st.form("contact"):
            k1, k2, k3 = st.columns(3)
            first = k1.text_input("First name", contact.get("first_name", ""))
            last = k2.text_input("Last name", contact.get("last_name", ""))
            preferred = k3.text_input("Preferred first name (optional)", contact.get("preferred_name", ""))
            k4, k5, k6 = st.columns(3)
            email = k4.text_input("Email", contact.get("email", ""))
            phone = k5.text_input("Phone (with country code)", contact.get("phone", ""))
            city = k6.text_input("City", contact.get("city", ""))
            k7, k8, k9 = st.columns(3)
            linkedin = k7.text_input("LinkedIn URL", contact.get("linkedin", ""))
            github = k8.text_input("GitHub URL", contact.get("github", ""))
            website = k9.text_input("Website", contact.get("website", ""))
            confirm = st.checkbox("These details are correct; use them in my applications", value=prefs.get("contact_verified", False))
            if st.form_submit_button("Save contact details"):
                saved = api("PUT", "/api/profile/contact", json={
                    "first_name": first, "last_name": last, "preferred_name": preferred or None, "email": email,
                    "phone": phone, "city": city or None, "linkedin": linkedin or None, "github": github or None,
                    "website": website or None, "verified": confirm,
                })
                if saved:
                    st.rerun()
        resume_types = {r["filename"].rsplit(".", 1)[-1].lower() for r in prefs.get("resumes", [])}
        if not resume_types & {"pdf", "docx", "doc"}:
            st.warning("Employers' forms need a **PDF or DOCX** resume. Upload one above (your current uploads are "
                       f"{', '.join(sorted(resume_types)) or 'none'}).")

        st.subheader("5. Automatic applications")
        auto = st.toggle("Process my “Apply” matches automatically", value=prefs.get("auto_apply", False))
        if auto != prefs.get("auto_apply", False):
            if api("PUT", "/api/profile/automation", json={"auto_apply": auto}):
                st.rerun()
        auto_submit = st.toggle("Submit automatically when every answer is known and the site is approved "
                                "(otherwise wait for my approval)", value=prefs.get("auto_submit", False))
        if auto_submit != prefs.get("auto_submit", False):
            if api("PUT", "/api/profile/automation", json={"auto_submit": auto_submit}):
                st.rerun()
        with st.form("approved-domains"):
            domains_text = st.text_input(
                "Sites approved for automatic submission (comma separated, e.g. jobs.example.com or .example.com)",
                ", ".join(prefs.get("approved_domains", [])),
            )
            st.caption("Only approve sites whose terms allow automated applications. CAPTCHAs, sign-ins and "
                       "robots.txt rules are respected on every site regardless.")
            if st.form_submit_button("Save approved sites"):
                if api("PUT", "/api/profile/automation", json={"approved_domains": [d.strip() for d in domains_text.split(",") if d.strip()]}):
                    st.rerun()
        domains = app_summary.get("allowed_domains") or []
        st.caption(
            f"Up to {settings.auto_apply_batch_size} new applications every {settings.applications_interval_minutes} min · "
            f"automatic submissions in the last 24 h: {app_summary.get('automated_last_24h', 0)} of "
            f"{app_summary.get('max_per_day', settings.max_applications_per_day)} allowed · sites allowed for "
            f"automatic submission: {', '.join(domains) if domains else 'none (applications are prepared and handed to you)'}"
        )
        st.subheader("Application profile (source of truth)")
        st.caption("Upload your job_application_profile.json. The agent answers form questions from it first: "
                   "work authorisation and sponsorship follow the job's location (India / outside India), dropdowns "
                   "get the closest option, unknown optional questions stay blank and unknown required ones come to you. "
                   "It also confirms the contact details it states.")
        current_facts = (api("GET", "/api/profile/application-profile") or {}).get("application_profile") or {}
        if current_facts:
            st.success("Loaded sections: " + ", ".join(sorted(current_facts)))
        facts_file = st.file_uploader("job_application_profile.json", type=["json"], key="application_profile_upload")
        f1, f2 = st.columns(2)
        if facts_file is not None and f1.button("Save application profile", type="primary"):
            try:
                parsed = json.loads(facts_file.getvalue().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                st.error(f"Not valid JSON: {exc}")
            else:
                if api("PUT", "/api/profile/application-profile", json=parsed):
                    st.success("Saved. Applications waiting for answers will use it when retried.")
                    st.rerun()
        if current_facts and f2.button("Remove application profile"):
            if api("DELETE", "/api/profile/application-profile") is not None:
                st.rerun()
        st.subheader("6. Saved answers")
        st.caption("Answer a question once and the agent fills it in on every later form: by the same wording, or by "
                   "meaning (e.g. “Most recent employer” = “Current company”). Work authorisation, sponsorship and "
                   "salary are kept per country and only used for jobs in that country.")
        memory = api("GET", "/api/profile/answers") or {"answers": [], "common_questions": {}}
        saved_list = memory["answers"]
        by_role = {e.get("role"): e for e in saved_list if e.get("role") and not e.get("country")}
        with st.form("common-answers"):
            st.write("**Common questions**")
            common_values = {}
            columns = st.columns(2)
            for index, (role, question) in enumerate(memory.get("common_questions", {}).items()):
                common_values[role] = columns[index % 2].text_input(question, by_role.get(role, {}).get("answer", ""), key=f"common-{role}")
            if st.form_submit_button("Save common answers"):
                for role, value in common_values.items():
                    if value.strip() and value.strip() != by_role.get(role, {}).get("answer"):
                        api("PUT", "/api/profile/answers", json={"question": memory["common_questions"][role], "answer": value, "role": role})
                st.rerun()
        with st.form("country-answers"):
            st.write("**Per country**")
            c1, c2, c3, c4 = st.columns(4)
            answer_country = c1.selectbox("Country", options.get("countries", []), key="answer-country")
            authorized = c2.selectbox("Authorised to work there?", ["", "Yes", "No"], key="answer-auth")
            sponsorship = c3.selectbox("Need visa sponsorship there?", ["", "Yes", "No"], key="answer-sponsor")
            salary = c4.text_input("Salary expectation there", key="answer-salary")
            if st.form_submit_button("Save for this country"):
                for role, question, value in (
                    ("work_authorization", "Are you legally authorized to work in this country?", authorized),
                    ("sponsorship", "Will you now or in the future require visa sponsorship?", sponsorship),
                    ("salary", "Salary expectation", salary),
                ):
                    if value.strip():
                        api("PUT", "/api/profile/answers", json={"question": question, "answer": value, "role": role, "country": answer_country})
                st.rerun()
        if saved_list:
            st.write(f"**All saved answers ({len(saved_list)})**")
            for entry in saved_list:
                e1, e2, e3, e4 = st.columns([3, 3, 1, 1])
                scope = entry.get("country") or ("declaration" if entry.get("legal") else "all jobs")
                e1.markdown(f"{entry['question']}  \n*{scope}*")
                edited = e2.text_input("Answer", entry["answer"], key=f"edit-{entry['key']}-{entry.get('country')}", label_visibility="collapsed")
                if e3.button("Save", key=f"save-{entry['key']}-{entry.get('country')}") and edited.strip():
                    api("PUT", "/api/profile/answers", json={"question": entry["question"], "answer": edited, "role": entry.get("role"),
                                                             "country": entry.get("country"), "legal": entry.get("legal", False)})
                    st.rerun()
                if e4.button("Forget", key=f"forget-{entry['key']}-{entry.get('country')}"):
                    params = {"key": entry["key"]}
                    if entry.get("country"):
                        params["country"] = entry["country"]
                    if api("DELETE", "/api/profile/answers", params=params) is not None:
                        st.rerun()

# ---------------------------------------------------------------- Jobs
with jobs_tab:
    f1, f2, f3, f4, f5 = st.columns([1.2, 1.5, 1, 1, 1])
    all_matches = api("GET", "/api/matches") or []
    country_filter = f1.selectbox("Country", ["All"] + sorted({m["country"] for m in all_matches if m["country"]}))
    title_filter = f2.text_input("Title contains")
    min_score = f3.slider("Minimum score", 0, 100, 0)
    rec_filter = f4.selectbox("Recommendation", ["All", "Apply", "Review", "Skip"])
    sponsor_filter = f5.selectbox("Sponsorship", ["All", "confirmed", "possible", "unknown", "unavailable"])
    params = {"min_score": min_score}
    if country_filter != "All":
        params["country"] = country_filter
    if title_filter:
        params["title"] = title_filter
    if rec_filter != "All":
        params["recommendation"] = rec_filter
    if sponsor_filter != "All":
        params["sponsorship"] = sponsor_filter
    rows = api("GET", "/api/matches", params=params) or []
    st.caption(f"{len(rows)} jobs · scores are calculated by fixed rules (the AI never sets them)")
    if rows:
        st.dataframe(
            [{
                "Score": r["match"]["score"], "Recommendation": r["match"]["recommendation"],
                "Title": r["title"], "Company": r["company"], "Country": r["country"] or "",
                "Mode": r["work_mode"] or "", "Sponsorship": SPONSORSHIP_BADGE.get(r["visa_sponsorship_status"], ""),
                "Posted": (r["posted_at"] or "")[:10], "Review": (r["application"] or {}).get("status", ""),
                "Link": r["application_url"],
            } for r in rows],
            column_config={"Link": st.column_config.LinkColumn("Apply link", display_text="open"),
                           "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")},
            hide_index=True, width="stretch",
        )
        labels = {r["id"]: f"{r['match']['score']:>3} · {r['title']} · {r['company']} · {r['country'] or '?'}" for r in rows}
        selected = st.selectbox("Job details", list(labels), format_func=labels.get)
        detail = api("GET", f"/api/jobs/{selected}")
        if detail:
            match = detail["match"]
            st.markdown(f"### {detail['title']} · {detail['company']}")
            st.markdown(f"[Open the employer's posting]({detail['application_url']}) · {detail['location'] or ''} · "
                        f"{detail['work_mode'] or ''} · posted {(detail['posted_at'] or 'n/a')[:10]}"
                        + (f" · {detail['salary']}" if detail["salary"] else ""))
            d1, d2 = st.columns(2)
            with d1:
                st.metric("Match score", f"{match['score']}/100", match["recommendation"])
                breakdown = {k: v for k, v in match["breakdown"].items() if isinstance(v, (int, float))}
                st.write("**Score breakdown:** " + " · ".join(f"{k} {v:g}" for k, v in breakdown.items()))
                st.write(f"**Best profile:** {options.get('families', {}).get(match['profile_family'], match['profile_family'])}")
                st.write(f"**Seniority:** {match['seniority_fit']}")
                st.write(f"**Experience:** {match['experience_fit']}")
                st.write(f"**Location:** {match['location_fit']}")
            with d2:
                st.write("**Your matching skills:** " + (", ".join(match["matching_skills"]) or "none"))
                st.write("**Skills not in your resume:** " + (", ".join(match["missing_skills"]) or "none"))
                st.write(f"**Visa sponsorship:** {SPONSORSHIP_BADGE.get(detail['visa_sponsorship_status'], '')}")
                if detail["visa_sponsorship_evidence"]:
                    st.caption(f"Evidence: \"{detail['visa_sponsorship_evidence']}\" ([source]({detail['visa_sponsorship_source_url']}))")
                else:
                    st.caption("The posting does not mention sponsorship. Treat it as unknown, not as available.")
            fit = match["breakdown"].get("context_fit")
            if fit:
                with st.container(border=True):
                    st.write(f"**Fit with your target context: {fit['score']}/100** (keyword/fact score {fit['keyword_score']})")
                    st.caption(" · ".join(f"{k} {v:.0%}" for k, v in fit["components"].items()))
                    for reason in fit["reasons"]:
                        st.write("✅ " + reason)
                    for concern in fit["concerns"]:
                        st.write("⚠️ " + concern)
                    if fit["unmatched_responsibilities"]:
                        st.caption("Responsibilities your resume doesn't show yet: " + " | ".join(fit["unmatched_responsibilities"][:3]))
            st.write("**Why this score (rule-based):** " + (match["explanation"] or "not available"))
            if match["ai_status"] == "done":
                st.info("**Qwen3 explanation** (based only on the facts above):\n\n" + match["ai_explanation"])
            elif match["ai_status"] == "pending":
                st.caption("Qwen3 explanation queued (generated in the background while the agent runs).")
            elif match["ai_status"] == "failed":
                st.caption("Qwen3 explanation unavailable for this job; the rule-based explanation above is complete.")
            if detail["application"]:
                st.success(f"Application status: {detail['application']['status']} (see My applications)")
            else:
                b1, b2 = st.columns(2)
                if b1.button("Apply with the agent", type="primary", width="stretch"):
                    if api("POST", f"/api/jobs/{selected}/apply"):
                        st.rerun()
                if b2.button("Send to my review queue (apply myself)", width="stretch"):
                    if api("POST", f"/api/jobs/{selected}/prepare"):
                        st.rerun()
            with st.expander("Job description"):
                st.text(detail.get("description") or "")
    elif profile is None:
        st.info("Upload your resume in the Profile tab, then press Start Agent.")
    else:
        st.info("No jobs yet. Press **Start Agent** (or **Discover now**) on the Overview tab.")

# ---------------------------------------------------------------- My applications
KIND_LABEL = {
    "captcha": "CAPTCHA", "login": "Sign-in needed", "otp": "Verification code", "assessment": "Assessment",
    "legal": "Declaration needed", "custom_question": "Questions to answer", "missing_information": "Missing information",
    "policy": "Site does not allow automation", "automation_not_permitted": "Apply yourself (prepared)",
    "unverified_submission": "Check if it was received", "unsupported_form": "Form not recognised", "duplicate": "Duplicate",
}


def question_input(question: dict, key: str):
    label = question["label"]
    if question["kind"] in ("select", "radio") and question["options"]:
        return st.selectbox(label, [""] + question["options"], key=key)
    if question["kind"] == "checkbox":
        return "yes" if st.checkbox(label, key=key) else ""
    if question["kind"] == "textarea":
        return st.text_area(label, key=key)
    return st.text_input(label, key=key)


def render_actions(item: dict, detail: dict) -> None:
    app_id = item["id"]
    status_now = detail["status"]
    if status_now == "Human Action Required":
        if detail["human_action_kind"] == "unverified_submission":
            u1, u2 = st.columns(2)
            if u1.button("It went through: mark as applied", key=f"ok-{app_id}"):
                if api("POST", f"/api/my-applications/{app_id}/manual-submitted", json={}):
                    st.rerun()
            if u2.button("It did not go through: try again", key=f"nr-{app_id}"):
                if api("POST", f"/api/my-applications/{app_id}/not-received"):
                    st.rerun()
            return
        prepared = [a for a in detail["answers"] if a.get("value")]
        if prepared and detail["human_action_kind"] in ("captcha", "assessment", "automation_not_permitted"):
            st.markdown(f"**Prepared for you:** open the [application form]({detail['application_url']}) and use these answers:")
            st.dataframe([{"Question": a["label"], "Answer": a["value"]} for a in prepared], hide_index=True, width="stretch")
            resume_doc = next((d for d in detail["documents"] if d["kind"] == "resume" and d["submitted"]), None)
            if resume_doc:
                data = api_bytes(f"/api/my-applications/{app_id}/documents/{resume_doc['id']}")
                if data:
                    st.download_button(f"Resume to upload: {resume_doc['filename']}", data,
                                       file_name=resume_doc["filename"], key=f"prep-{app_id}")
        questions = detail["pending_questions"]
        if questions:
            with st.form(f"answers-{app_id}"):
                values, remember = {}, []
                for q in questions:
                    values[q["key"]] = question_input(q, f"q-{app_id}-{q['key']}")
                    st.caption(q["explanation"])
                    if q["role"] == "legal":
                        reuse_label, reuse_default = "Reuse for this exact declaration on other applications", False
                    elif q["role"] in ("work_authorization", "sponsorship", "salary"):
                        reuse_label, reuse_default = f"Save for other jobs in {detail['country'] or 'this country'}", True
                    else:
                        reuse_label, reuse_default = "Save and reuse on other applications", True
                    if st.checkbox(reuse_label, value=reuse_default, key=f"r-{app_id}-{q['key']}"):
                        remember.append(q["key"])
                if st.form_submit_button("Save answers and continue", type="primary"):
                    answered = {k: str(v) for k, v in values.items() if str(v).strip()}
                    if answered and api("POST", f"/api/my-applications/{app_id}/answers", json={"answers": answered, "remember": remember}):
                        st.rerun()
        with st.form(f"manual-{app_id}"):
            st.caption("Completed it yourself on the employer's site (e.g. after a CAPTCHA or sign-in)?")
            reference = st.text_input("Confirmation number or reference (optional)", key=f"ref-{app_id}")
            if st.form_submit_button("I submitted this application"):
                if api("POST", f"/api/my-applications/{app_id}/manual-submitted", json={"reference": reference or None}):
                    st.rerun()
        h1, h2 = st.columns(2)
        if h1.button("Retry automation", key=f"retry-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/retry"):
                st.rerun()
        if h2.button("Cancel application", key=f"cancel-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/cancel"):
                st.rerun()
    elif status_now == "Ready to Submit":
        r1, r2 = st.columns(2)
        if r1.button("Approve and submit", type="primary", key=f"submit-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/approve"):
                st.rerun()
        if r2.button("Cancel application", key=f"cancel-r-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/cancel"):
                st.rerun()
    elif status_now in ("Failed", "Cancelled"):
        if st.button("Try again", key=f"again-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/retry"):
                st.rerun()
    elif status_now in ("Applied", "Interview", "Rejected"):
        o1, o2, o3 = st.columns(3)
        if status_now != "Interview" and o1.button("Interview invitation", key=f"int-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/outcome", json={"outcome": "Interview"}):
                st.rerun()
        if status_now != "Rejected" and o2.button("Rejected", key=f"rej-{app_id}"):
            if api("POST", f"/api/my-applications/{app_id}/outcome", json={"outcome": "Rejected"}):
                st.rerun()
        pack = api("GET", f"/api/my-applications/{app_id}/interview-pack")
        if pack:
            o3.download_button("Interview prep pack (.md)", pack["markdown"].encode("utf-8"),
                               file_name=f"interview_{app_id}.md", key=f"pack-{app_id}")


def render_detail(item: dict) -> None:
    detail = api("GET", f"/api/my-applications/{item['id']}")
    if not detail:
        return
    snapshot = detail["snapshot"] or {}
    st.markdown(f"### {detail['title']} · {detail['company']}")
    st.markdown(f"**{detail['status']}** · {detail['location'] or ''} · score {detail['score'] or '?'} · "
                f"[employer's application page]({detail['application_url']})"
                + (f" · submitted {when(detail['submitted_at'])} ({detail['submission_method']})" if detail["submitted_at"] else ""))
    if detail["human_action_reason"]:
        st.warning(f"**{KIND_LABEL.get(detail['human_action_kind'], detail['human_action_kind'])}:** {detail['human_action_reason']}")
    if detail["last_error"] and detail["status"] in ("Failed", "Queued"):
        st.caption(f"Last error: {detail['last_error']}")
    render_actions(item, detail)
    with st.expander("Job description (saved when the application was prepared)"):
        st.caption(f"Captured {when(snapshot.get('captured_at'))} · SHA-256 {str(snapshot.get('content_sha256'))[:16]}…")
        st.text(snapshot.get("description") or "")
    with st.expander("Resume and cover letter"):
        for document in detail["documents"]:
            if document["kind"] == "confirmation_screenshot":
                continue
            data = api_bytes(f"/api/my-applications/{item['id']}/documents/{document['id']}")
            if data:
                label = f"{document['kind'].replace('_', ' ').title()}: {document['filename']}" + (" (submitted)" if document["submitted"] else "")
                st.download_button(label, data, file_name=document["filename"], key=f"doc-{document['id']}")
        if detail["cover_letter"]:
            st.text(detail["cover_letter"])
    with st.expander("Questions and answers"):
        if detail["answers"]:
            st.dataframe([{"Question": a["label"], "Answer": a["value"], "From": a["source"]} for a in detail["answers"]],
                         hide_index=True, width="stretch")
        else:
            st.caption("The form has not been read yet.")
    if detail["confirmation"]["reference"] or detail["confirmation"]["text"]:
        with st.expander("Submission confirmation"):
            st.write(f"Reference: **{detail['confirmation']['reference'] or 'none shown'}**")
            st.caption(detail["confirmation"]["text"] or "")
            shot = next((d for d in detail["documents"] if d["kind"] == "confirmation_screenshot"), None)
            if shot:
                image = api_bytes(f"/api/my-applications/{item['id']}/documents/{shot['id']}")
                if image:
                    st.image(image)
    with st.expander("Execution history"):
        st.dataframe([{"When": when(e["at"]), "From": e["from"] or "", "To": e["to"],
                       "Details": ", ".join(f"{k}: {v}" for k, v in e["details"].items() if k != "steps")} for e in detail["events"]],
                     hide_index=True, width="stretch")


with apps_tab:
    needs_me = api("GET", "/api/my-applications", params={"group": "human"}) or []
    st.subheader(f"Needs your action ({len(needs_me)})")
    if not needs_me:
        st.caption("Nothing needs you right now.")
    for item in needs_me:
        st.markdown(f"**{item['title']}** · {item['company']} · "
                    f"{KIND_LABEL.get(item['human_action_kind'], item['human_action_kind'])}: {item['human_action_reason']}")
        pending_detail = api("GET", f"/api/my-applications/{item['id']}") or {}
        for question in pending_detail.get("pending_questions", []):
            st.markdown(f"- {question['label']}")

    st.subheader("All applications")
    groups = {"All": None, "Needs your action": "human", "Ready to submit": "ready", "In progress": "in_progress",
              "Submitted": "submitted", "Interview": "interview", "Rejected": "rejected", "Failed": "failed",
              "Cancelled": "cancelled"}
    g1, g2, g3, g4 = st.columns(4)
    group = g1.selectbox("Show", list(groups))
    company_filter = g2.text_input("Company")
    every = api("GET", "/api/my-applications") or []
    app_country = g3.selectbox("Country ", ["All"] + sorted({a["country"] for a in every if a["country"]}))
    app_title = g4.text_input("Job title")
    params = {}
    if groups[group]:
        params["group"] = groups[group]
    if company_filter:
        params["company"] = company_filter
    if app_country != "All":
        params["country"] = app_country
    if app_title:
        params["title"] = app_title
    listed = api("GET", "/api/my-applications", params=params) or []
    if listed:
        st.dataframe([{
            "Status": a["status"], "Title": a["title"], "Company": a["company"], "Country": a["country"] or "",
            "Score": a["score"], "Submitted": when(a["submitted_at"]) if a["submitted_at"] else "",
            "How": a["submission_method"] or "", "Reference": a["confirmation_reference"] or "",
        } for a in listed], hide_index=True, width="stretch")
        by_id = {a["id"]: a for a in listed}
        chosen = st.selectbox("Application details", list(by_id),
                              format_func=lambda i: f"{by_id[i]['status']} · {by_id[i]['title']} · {by_id[i]['company']}")
        render_detail(by_id[chosen])
    else:
        st.caption("No applications here yet. Use **Apply with the agent** on a job, or turn on automatic applications in the Profile tab.")

# ---------------------------------------------------------------- Review queue
with review_tab:
    applications = api("GET", "/api/applications") or []
    waiting = [a for a in applications if a["status"] == "Ready for Review"]
    approved = [a for a in applications if a["status"] == "Approved"]
    st.subheader(f"Awaiting your approval ({len(waiting)})")
    if not waiting:
        st.caption("Nothing waiting. Send jobs here from the Jobs tab.")
    for application in waiting:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{application['title']}** · {application['company']} · {application['country'] or ''} · "
                    f"score {application['score']} · [posting]({application['application_url']})")
        if c2.button("Approve", key=f"approve-{application['id']}"):
            if api("POST", f"/api/applications/{application['id']}/approve"):
                st.rerun()
    st.subheader(f"Approved: apply via the employer's site ({len(approved)})")
    for application in approved:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{application['title']}** · {application['company']} · [apply here]({application['application_url']})")
        if c2.button("I've applied", key=f"applied-{application['id']}"):
            if api("POST", f"/api/applications/{application['id']}/status",
                   json={"status": "Applied", "submission_confirmed": True}):
                st.rerun()
    done = [a for a in applications if a["status"] not in ("Ready for Review", "Approved")]
    if done:
        st.subheader("History")
        st.dataframe([{k: a[k] for k in ("status", "title", "company", "country", "score", "updated_at")} for a in done],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- Discovery history
with history_tab:
    st.write(f"Last successful discovery: **{when(history.get('last_successful_discovery'))}**")
    entries = history.get("history", [])
    if entries:
        runs: dict[str, dict] = {}
        for entry in entries:
            run = runs.setdefault(entry["run_id"], {"Run": entry["run_id"], "Boards": 0, "Failed": 0, "Seen": 0,
                                                     "In scope": 0, "New": 0, "Updated": 0, "Unchanged": 0,
                                                     "Duplicates": 0, "Relevant": 0})
            run["Boards"] += 1
            run["Failed"] += entry["status"] == "failed"
            for key, field in [("Seen", "jobs_seen"), ("In scope", "jobs_in_scope"), ("New", "jobs_new"),
                               ("Updated", "jobs_updated"), ("Unchanged", "jobs_unchanged"),
                               ("Duplicates", "jobs_duplicate"), ("Relevant", "jobs_relevant")]:
                run[key] += entry[field]
        st.subheader("Discovery cycles")
        st.dataframe(list(runs.values()), hide_index=True, width="stretch")
        st.subheader("Per board")
        st.dataframe([{
            "Run": e["run_id"], "Board": e["board"], "Status": e["status"], "Seen": e["jobs_seen"],
            "In scope": e["jobs_in_scope"], "New": e["jobs_new"], "Relevant": e["jobs_relevant"],
            "Finished": when(e["finished_at"]), "Error": e["error"] or "",
        } for e in entries], hide_index=True, width="stretch")
    else:
        st.caption("No discovery has run yet.")


# ---------------------------------------------------------------- Account connections
STATUS_ICON = {"Connected": "🟢", "Disconnected": "⚪", "Login Required": "🟠", "Connecting": "🔵"}
with connections_tab:
    st.caption("Each account is separate: its own login window, session and history. Passwords and OTPs are typed by you "
               "in the window and never stored; the saved session is encrypted. Job discovery never waits for these.")
    if st.button("Refresh status"):
        st.rerun()
    cards = st.columns(2)
    for column, item in zip(cards, connections_data["connections"]):
        platform = item["platform"]
        with column.container(border=True):
            st.subheader(f"{STATUS_ICON.get(item['status'], '')} {item['label']}")
            shown = "Login Required" if item["status"] == "Connecting" else item["status"]
            st.write(f"**Status:** {shown}" + (" (login window open on your desktop)" if item["window_open"] else ""))
            if item.get("detail"):
                st.caption(item["detail"])
            st.write(f"**Last successful login:** {when(item.get('last_login_at'))}")
            sync_label = "Last resume refresh" if platform == "naukri" else "Session saved"
            st.write(f"**{sync_label}:** {when(item.get('last_sync_at'))}")
            if item.get("session_expires_at"):
                st.caption(f"Saved login valid until {when(item['session_expires_at'])}")
            b1, b2 = st.columns(2)
            if item["status"] == "Disconnected":
                if b1.button("Connect", key=f"connect-{platform}", type="primary", disabled=item["window_open"]):
                    if api("POST", f"/api/connections/{platform}/connect"):
                        st.info("A browser window is opening on your desktop: log in there.")
                        st.rerun()
            else:
                if b1.button("Reconnect", key=f"reconnect-{platform}", type="primary", disabled=item["window_open"]):
                    if api("POST", f"/api/connections/{platform}/reconnect"):
                        st.info("A browser window is opening on your desktop: log in there.")
                        st.rerun()
                if b2.button("Disconnect", key=f"disconnect-{platform}"):
                    if api("POST", f"/api/connections/{platform}/disconnect", timeout=60):
                        st.rerun()
            if platform == "naukri":
                latest = item.get("latest_refresh")
                st.markdown("**Resume refresh (every login)**")
                if latest:
                    badge = {"success": "✅ success", "failure": "❌ failure", "in_progress": "⏳ in progress"}.get(latest["status"], latest["status"])
                    st.write(f"{badge} · {when(latest.get('finished_at') or latest.get('started_at'))} · {latest.get('resume_id') or 'no resume'}")
                    if latest.get("detail"):
                        st.caption(latest["detail"])
                    if latest["status"] == "failure" and item["status"] == "Connected":
                        if st.button("Retry resume refresh", key="retry-naukri", disabled=item["window_open"]):
                            if api("POST", "/api/connections/naukri/refresh-resume"):
                                st.rerun()
                    with st.expander("Refresh history"):
                        attempts = (api("GET", "/api/connections/naukri/refresh-attempts") or {}).get("attempts", [])
                        st.dataframe([{
                            "When": (a["started_at"] or "")[:19].replace("T", " "), "Trigger": a["trigger"], "Status": a["status"],
                            "Needs you": a["intervention"] or "", "Resume": a["resume_id"] or "", "Detail": a["detail"] or "",
                        } for a in attempts], hide_index=True, width="stretch")
                else:
                    st.caption("No refresh yet: your primary resume is uploaded right after each Connect/Reconnect.")
            else:
                st.caption("Status only. The agent does nothing on LinkedIn by itself (LinkedIn prohibits unapproved "
                           "automation): no job discovery, no messages. It just records the login you do in the window.")
