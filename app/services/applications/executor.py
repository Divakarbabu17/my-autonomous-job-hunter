"""Drive an employer's application page in a real browser (Playwright).

Safety properties:
* Nothing is typed until the form has been read, blockers checked and every required
  answer is known; then the page is filled in one pass.
* ``on_before_submit`` is called (and must persist "submit clicked") *before* the click, so
  that a crash at any later point can never lead to a second submission.
* A job is only reported as submitted when the page shows a confirmation; anything else after
  the click is "unverified" and goes to the user.
* Failures before the click raise TransientApplicationError, so the task can be retried.
* No stealth, fingerprint spoofing or CAPTCHA solving of any kind.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from app.core.config import settings
from app.services.applications.answers import ApplicationPlan
from app.services.applications.forms import (
    CAPTCHA_MARKERS,
    CONFIRMATION_MARKERS,
    ERROR_MARKERS,
    REFERENCE_RE,
    FormSchema,
    page_text,
    parse_form,
)
from app.services.applications.policy import PolicyDecision, automation_permitted

logger = logging.getLogger("job_hunter.applications")
TRUTHY = {"yes", "true", "on", "1", "i agree", "agree", "checked"}


class TransientApplicationError(RuntimeError):
    """Browser/network failure before anything was submitted: safe to retry."""


@dataclass
class ExecutionRequest:
    url: str
    build_plan: Callable[[FormSchema], ApplicationPlan]
    submit: bool
    on_before_submit: Callable[[], None]
    submission_check: Callable[[str], PolicyDecision]


@dataclass
class ExecutionResult:
    outcome: str  # submitted | ready | human | unverified
    kind: str | None = None  # human-action kind
    reason: str | None = None
    plan: ApplicationPlan | None = None
    schema: dict[str, Any] | None = None
    confirmation_reference: str | None = None
    confirmation_text: str | None = None
    final_url: str | None = None
    screenshot: bytes | None = None
    steps: list[str] = field(default_factory=list)


class ApplicationExecutor(Protocol):
    def run(self, request: ExecutionRequest) -> ExecutionResult: ...


def _css_name(key: str) -> str:
    return '[name="' + key.replace("\\", "\\\\").replace('"', '\\"') + '"]'


def describe_pending(plan: ApplicationPlan) -> str:
    profile = [p for p in plan.pending if p.reason == "missing_information"]
    questions = [p for p in plan.pending if p.reason != "missing_information"]
    parts = []
    if profile:
        parts.append("complete your Profile (" + "; ".join(dict.fromkeys(p.explanation.rstrip(".") for p in profile)) + ")")
    if questions:
        parts.append(f"answer {len(questions)} question(s): " + "; ".join(p.label for p in questions[:5])
                     + ("…" if len(questions) > 5 else ""))
    text = " and ".join(parts) + "."
    return text[:1].upper() + text[1:]


def application_form_url(url: str) -> str:
    """Go straight to the form on ATSs whose job page and form page differ."""
    if re.match(r"^https://jobs\.ashbyhq\.com/[^/?#]+/[0-9a-f-]{36}/?$", url):
        return url.rstrip("/") + "/application"
    if re.match(r"^https://jobs(\.eu)?\.lever\.co/[^/?#]+/[0-9a-f-]{36}/?$", url):
        return url.rstrip("/") + "/apply"
    return url


class PlaywrightExecutor:
    def __init__(self, headless: bool | None = None, channel: str | None = None, timeout_seconds: float | None = None) -> None:
        self.headless = settings.headless if headless is None else headless
        self.channel = (settings.browser_channel if channel is None else channel) or None
        self.timeout_ms = int((timeout_seconds or settings.browser_timeout_seconds) * 1000)

    def run(self, request: ExecutionRequest) -> ExecutionResult:
        steps: list[str] = []
        decision = automation_permitted(request.url)
        if not decision.allowed:
            return ExecutionResult("human", "policy", decision.reason, steps=["policy check: not permitted"])
        steps.append("policy check: robots.txt permits automation")

        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
            raise TransientApplicationError(f"Playwright is not installed: {exc}") from exc

        submit_clicked = False
        try:
            with sync_playwright() as playwright:
                try:
                    browser = playwright.chromium.launch(headless=self.headless, channel=self.channel)
                except PlaywrightError as exc:
                    raise TransientApplicationError(f"Could not start the browser: {exc}") from exc
                try:
                    page = browser.new_page()
                    page.set_default_timeout(self.timeout_ms)
                    target = application_form_url(request.url)
                    if target != request.url:
                        target_decision = automation_permitted(target)
                        if not target_decision.allowed:
                            return ExecutionResult("human", "policy", target_decision.reason, steps=steps)
                    page.goto(target, wait_until="domcontentloaded", timeout=self.timeout_ms)
                    self._settle(page)
                    self._wait_for_inputs(page)
                    steps.append(f"opened {page.url}")

                    frame, schema = self._find_form(page)
                    if not schema.fields:
                        if self._click_apply(page):
                            steps.append("clicked the page's Apply button")
                            self._wait_for_inputs(page)
                            frame, schema = self._find_form(page)
                    frame_url = getattr(frame, "url", "") or page.url
                    if frame_url != request.url and frame_url.startswith("http"):
                        frame_decision = automation_permitted(frame_url)
                        if not frame_decision.allowed:
                            return ExecutionResult("human", "policy", frame_decision.reason, schema=schema.summary(), steps=steps)
                    if any(CAPTCHA_MARKERS.search(f.url or "") for f in page.frames):
                        schema.captcha = True
                    steps.append(f"read form: {len(schema.fields)} fields")
                    blocker = schema.blocker
                    if blocker:
                        # The form is readable behind a CAPTCHA/assessment: prepare everything so
                        # finishing it by hand takes a minute. Nothing is typed into the page.
                        plan = request.build_plan(schema) if blocker[0] in ("captcha", "assessment") and schema.fields else None
                        reason = blocker[1]
                        if plan is not None:
                            reason += " Your answers are prepared: open the form, fill it in with them, then press “I submitted this application”."
                            if plan.pending:
                                reason += " Before that: " + describe_pending(plan)
                        return ExecutionResult("human", blocker[0], reason, plan=plan, schema=schema.summary(), steps=steps)

                    plan = request.build_plan(schema)
                    if plan.pending:
                        kinds = {p.reason for p in plan.pending}
                        kind = "missing_information" if "missing_information" in kinds else ("legal" if "legal" in kinds else "custom_question")
                        return ExecutionResult("human", kind, describe_pending(plan), plan=plan, schema=schema.summary(), steps=steps)
                    steps.append(f"prepared {len(plan.answers)} answers")

                    if not request.submit:
                        return ExecutionResult("ready", plan=plan, schema=schema.summary(), steps=steps)
                    permission = request.submission_check(frame_url)
                    if not permission.allowed:
                        return ExecutionResult("human", "automation_not_permitted", permission.reason, plan=plan, schema=schema.summary(), steps=steps)

                    form = frame.locator("form").nth(schema.form_index) if schema.form_index is not None else frame
                    self._fill(form, frame, plan)
                    steps.append("filled the form")
                    submit_button = self._find_submit(form)  # before the marker: nothing clicked yet
                    request.on_before_submit()
                    submit_clicked = True
                    submit_button.click()
                    steps.append("clicked submit")
                    self._settle(page)
                    return self._verify(page, plan, schema, steps)
                finally:
                    browser.close()
        except TransientApplicationError:
            raise
        except Exception as exc:  # browser crash, timeout, detached frame...
            if submit_clicked:
                logger.warning("Error after clicking submit on %s: %s", request.url, exc)
                return ExecutionResult(
                    "unverified", "unverified_submission",
                    f"The browser failed after Submit was clicked ({type(exc).__name__}). The application may or may "
                    "not have been received: check your email or the employer's site. It will not be resubmitted.",
                    steps=[*steps, f"error after submit: {exc}"],
                )
            raise TransientApplicationError(f"{type(exc).__name__}: {exc}") from exc

    # ------------------------------------------------------------------ helpers
    def _settle(self, page: Any) -> None:
        try:
            page.wait_for_load_state("networkidle", timeout=min(self.timeout_ms, 10000))
        except Exception:  # pages with long-polling never go idle; the DOM is enough
            pass

    def _wait_for_inputs(self, page: Any) -> None:
        """JavaScript-rendered forms (Ashby, new Greenhouse) appear after load."""
        try:
            page.wait_for_selector("form input:not([type=hidden]), textarea, input[type=file]", timeout=min(self.timeout_ms, 8000))
        except Exception:
            pass

    def _find_form(self, page: Any) -> tuple[Any, FormSchema]:
        best: tuple[Any, FormSchema] | None = None
        captcha = login = otp = assessment = False
        for index, frame in enumerate(page.frames):
            try:
                html = frame.content()
            except Exception:
                continue
            schema = parse_form(html, frame.url, index, require_application=True)
            captcha |= schema.captcha
            login |= schema.login_required
            otp |= schema.otp_required
            assessment |= schema.assessment
            if best is None or len(schema.fields) > len(best[1].fields):
                best = (frame, schema)
        frame, schema = best if best else (page.main_frame, FormSchema(page.url, []))
        schema.captcha, schema.login_required, schema.otp_required, schema.assessment = captcha, login, otp, assessment
        return frame, schema

    APPLY_TEXT = re.compile(r"^\s*apply( now| for this (job|role|position))?\s*[→>»]?\s*$", re.I)

    def _click_apply(self, page: Any) -> bool:
        """Follow the page's own Apply link/button once (job page -> application form)."""
        candidates = [
            page.get_by_role("link", name=self.APPLY_TEXT),
            page.get_by_role("button", name=self.APPLY_TEXT),
            # Accessible names sometimes carry hidden extra text; match what is visible instead.
            page.locator("a, button").filter(has_text=self.APPLY_TEXT),
        ]
        for target in candidates:
            for i in range(min(target.count(), 5)):
                element = target.nth(i)
                try:
                    if element.is_visible():
                        element.click()
                        self._settle(page)
                        return True
                except Exception:
                    continue
        return False

    def _fill(self, form: Any, frame: Any, plan: ApplicationPlan) -> None:
        """Fill only inside the application <form>; labels are looked up in the frame."""
        for answer in plan.answers:
            locator = form.locator(_css_name(answer.key))
            if answer.kind == "file":
                document = plan.documents[answer.key]
                locator.first.set_input_files(
                    files=[{"name": document.filename, "mimeType": document.media_type, "buffer": document.content}]
                )
            elif answer.kind == "select":
                locator.first.select_option(label=answer.value)
            elif answer.kind == "radio":
                self._check_option(form, frame, answer.key, answer.value)
            elif answer.kind == "checkbox":
                count = locator.count()
                if count > 1:
                    self._check_option(form, frame, answer.key, answer.value)
                elif str(answer.value).strip().lower() in TRUTHY or answer.value == answer.label:
                    locator.first.check()
            else:
                locator.first.fill(answer.value or "")

    def _check_option(self, form: Any, frame: Any, key: str, wanted: str | None) -> None:
        options = form.locator(_css_name(key))
        for i in range(options.count()):
            option = options.nth(i)
            value = (option.get_attribute("value") or "").strip()
            element_id = option.get_attribute("id")
            label = ""
            if element_id:
                label_locator = frame.locator(f'label[for="{element_id}"]')
                if label_locator.count():
                    label = label_locator.first.inner_text().strip()
            if wanted and wanted.strip().lower() in (value.lower(), label.lower()):
                option.check()
                return
        raise ValueError(f"Option {wanted!r} not found for {key}")

    def _find_submit(self, form: Any) -> Any:
        """The submit button of the application form itself, never another form's."""
        named = form.get_by_role("button", name=re.compile(r"submit|apply|send application", re.I))
        if named.count():
            return named.first
        submit = form.locator("button[type=submit], input[type=submit], button:not([type])")
        if submit.count():
            return submit.first
        raise TransientApplicationError("No submit button found in the application form")

    def _page_text(self, page: Any) -> str:
        texts = []
        for frame in page.frames:
            try:
                texts.append(page_text(frame.content()))
            except Exception:  # frame navigating or detached: read it on the next poll
                continue
        return " ".join(texts)

    def _verify(self, page: Any, plan: ApplicationPlan, schema: FormSchema, steps: list[str]) -> ExecutionResult:
        # The confirmation may appear in a frame that only starts navigating after the main
        # page looks idle, so poll: stop on a confirmation, or on an error still shown after 3 s.
        import time

        deadline = time.monotonic() + min(self.timeout_ms / 1000, 30)
        started = time.monotonic()
        text = self._page_text(page)
        while time.monotonic() < deadline:
            if CONFIRMATION_MARKERS.search(text):
                break
            if ERROR_MARKERS.search(text) and time.monotonic() - started > 3:
                break
            page.wait_for_timeout(500)
            text = self._page_text(page)
        screenshot = None
        try:
            screenshot = page.screenshot(full_page=True)
        except Exception:
            pass
        confirmation = CONFIRMATION_MARKERS.search(text)
        if confirmation:
            reference = REFERENCE_RE.search(text)
            start = max(0, confirmation.start() - 200)
            return ExecutionResult(
                "submitted", plan=plan, schema=schema.summary(),
                confirmation_reference=reference.group(1) if reference else None,
                confirmation_text=text[start:start + 600],
                final_url=page.url, screenshot=screenshot, steps=[*steps, "confirmation page detected"],
            )
        errors = ERROR_MARKERS.search(text)
        reason = (
            (f"After Submit the page showed an error instead of a confirmation (“{text[max(0, errors.start() - 80):errors.end() + 80].strip()}”)"
             if errors else "After Submit no confirmation appeared")
            + ". Check your email or the employer's site; the agent will not resubmit."
        )
        return ExecutionResult(
            "unverified", "unverified_submission", reason, plan=plan, schema=schema.summary(),
            final_url=page.url, screenshot=screenshot, steps=[*steps, "no confirmation found"],
        )
