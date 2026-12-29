"""Naukri connection: after every successful login, upload the primary resume to the profile.

Forced refresh: the resume is uploaded on EVERY login, even when the file is byte-for-byte the
one uploaded last time. No hash, timestamp or version check decides whether to upload; the
file's sha256 is recorded only to identify which file was sent.

The upload counts as successful only when Naukri visibly confirms it after the upload (a
"successfully uploaded/updated" message that wasn't on the page before, or the upload date
changing to today). Anything else is a failure. A CAPTCHA, OTP or confirmation prompt pauses
the refresh immediately: nothing is clicked, typed or dismissed on your behalf except declining
a browser-native confirm() (which cancels, never confirms), and you are notified.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.core.config import settings
from app.services.connections.platform import Platform

PROFILE_PATH = "/mnjuser/profile"
ACCEPTED_TYPES = (".pdf", ".docx", ".doc", ".rtf")
MAX_BYTES = 2 * 1024 * 1024  # Naukri's resume size limit

FILE_INPUTS = ("input#attachCV", "input[type=file][id*=attach i]", "input[type=file][name*=resume i]",
               "input[type=file][id*=resume i]", "input[type=file]")
CAPTCHA_SELECTORS = (".g-recaptcha", ".h-captcha", ".cf-turnstile", "[id*=captcha i]", "[class*=captcha i]",
                     "iframe[src*=recaptcha]", "iframe[src*=hcaptcha]", "iframe[src*=turnstile]")
CAPTCHA_FRAME = re.compile(r"recaptcha|hcaptcha|turnstile|challenges\.cloudflare", re.I)
OTP_TEXT = re.compile(r"\b(enter|verify) (the )?otp\b|one[- ]time password|verification code|otp (has been )?sent", re.I)
CONFIRM_SELECTORS = ("dialog[open]", "[role=dialog]", "[role=alertdialog]", ".modal.show", ".modal[style*='block']")
CONFIRM_TEXT = re.compile(r"are you sure|confirm|replace (your|the) (existing )?(resume|cv)|do you want to", re.I)
SUCCESS_TEXT = re.compile(
    r"resume (has been |was )?(successfully )?(uploaded|updated)( successfully)?|"
    r"(successfully|succesfully) (uploaded|updated)|upload(ed)? successful", re.I)
ERROR_TEXT = re.compile(
    r"upload(ing)? failed|failed to upload|invalid file|file (size|type) (is )?(not supported|too large|exceeds)|"
    r"unable to upload|error (while )?uploading|something went wrong|please try again", re.I)


@dataclass
class UploadOutcome:
    status: str  # success | failure
    intervention: str | None = None  # captcha | otp | confirmation | upload_error | unverified | login_required | ...
    detail: str = ""


def naukri() -> Platform:
    return Platform(
        name="naukri",
        label="Naukri",
        base_url=settings.naukri_base_url,
        login_path="/nlogin/login",
        logged_in=re.compile(r"^/mnjuser/", re.I),
        auth_cookies=("nauk_at",),
        after_login=lambda manager, page, session_id: manager.refresh_resume(page, session_id, trigger="login"),
    )


def _today_patterns() -> re.Pattern[str]:
    now = datetime.now()
    forms = {f"{now:%b} {now.day}, {now.year}", f"{now:%b} {now.day:02d}, {now.year}", f"{now.day} {now:%b} {now.year}",
             f"{now.day:02d} {now:%b} {now.year}", now.strftime("%d-%m-%Y"), now.strftime("%d/%m/%Y"), "today"}
    return re.compile(r"uploaded on\s*:?\s*(" + "|".join(re.escape(f) for f in forms) + ")", re.I)


def _visible(page: Any, selectors: tuple[str, ...]) -> bool:
    for selector in selectors:
        locator = page.locator(selector)
        for i in range(min(locator.count(), 5)):
            try:
                if locator.nth(i).is_visible():
                    return True
            except Exception:
                continue
    return False


def _body_text(page: Any) -> str:
    try:
        return page.inner_text("body", timeout=5000)
    except Exception:
        return ""


def blocker(page: Any) -> str | None:
    """Something only the user may handle: captcha | otp | confirmation."""
    if any(CAPTCHA_FRAME.search(frame.url or "") for frame in page.frames[1:]) or _visible(page, CAPTCHA_SELECTORS):
        return "captcha"
    text = _body_text(page)
    if OTP_TEXT.search(text):
        return "otp"
    for selector in CONFIRM_SELECTORS:
        dialogs = page.locator(selector)
        for i in range(min(dialogs.count(), 5)):
            dialog = dialogs.nth(i)
            try:
                if dialog.is_visible() and CONFIRM_TEXT.search(dialog.inner_text(timeout=2000)):
                    return "confirmation"
            except Exception:
                continue
    return None


PAUSE_DETAIL = {
    "captcha": "Naukri showed a CAPTCHA. The agent stopped: solve it in the open window (then use Retry resume refresh).",
    "otp": "Naukri asked for an OTP. The agent stopped: enter it in the open window (then use Retry resume refresh).",
    "confirmation": "Naukri asked for a confirmation. The agent did not confirm anything: finish it in the open window, "
                    "or use Retry resume refresh.",
}


def upload_resume(page: Any, base_url: str, filename: str, media_type: str, content: bytes,
                  verify_seconds: float | None = None) -> UploadOutcome:
    """Upload the resume on the profile page and verify Naukri accepted it."""
    if not filename.lower().endswith(ACCEPTED_TYPES):
        return UploadOutcome("failure", "unsupported_resume", f"Naukri accepts {', '.join(ACCEPTED_TYPES)}; the primary resume is {filename}.")
    if len(content) > MAX_BYTES:
        return UploadOutcome("failure", "unsupported_resume", "The primary resume is larger than Naukri's 2 MB limit.")

    native_dialogs: list[str] = []

    def on_dialog(dialog: Any) -> None:
        native_dialogs.append(dialog.type)
        dialog.dismiss()  # decline: never confirm on the user's behalf

    page.on("dialog", on_dialog)
    try:
        page.goto(base_url.rstrip("/") + PROFILE_PATH, wait_until="domcontentloaded")
        try:
            page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        if not re.match(r"^/mnjuser/", _path(page.url)):
            return UploadOutcome("failure", "login_required", "Naukri sent the browser back to the login page: log in again.")
        found = blocker(page)
        if found:
            return UploadOutcome("failure", found, PAUSE_DETAIL[found])
        before = _body_text(page)
        target = None
        for selector in FILE_INPUTS:
            if page.locator(selector).count():
                target = page.locator(selector).first
                break
        if target is None:
            return UploadOutcome("failure", "upload_control_not_found", "Couldn't find the resume upload control on the Naukri profile page.")
        target.set_input_files(files=[{"name": filename, "mimeType": media_type, "buffer": content}])

        today = _today_patterns()
        deadline = time.monotonic() + (verify_seconds or settings.naukri_upload_verify_seconds)
        while time.monotonic() < deadline:
            if native_dialogs:
                return UploadOutcome("failure", "confirmation", "Naukri asked for a confirmation (browser dialog); the agent declined it "
                                     "and stopped. Finish the upload yourself or use Retry resume refresh.")
            found = blocker(page)
            if found:
                return UploadOutcome("failure", found, PAUSE_DETAIL[found])
            text = _body_text(page)
            new_text = text.replace(before, "") if before and before in text else text
            success = SUCCESS_TEXT.search(text)
            if (success and (len(SUCCESS_TEXT.findall(text)) > len(SUCCESS_TEXT.findall(before)) or not SUCCESS_TEXT.search(before))) \
                    or (today.search(text) and not today.search(before)):
                note = f"Naukri confirmed: “{(success.group(0) if success else today.search(text).group(0)).strip()}”."
                if filename in text and filename not in before:
                    note += f" The profile now shows {filename}."
                return UploadOutcome("success", None, note)
            error = ERROR_TEXT.search(new_text)
            if error:
                return UploadOutcome("failure", "upload_error", f"Naukri reported: “{error.group(0)}”.")
            page.wait_for_timeout(500)
        return UploadOutcome("failure", "unverified", "Naukri didn't confirm the upload in time: check your profile, "
                             "then use Retry resume refresh.")
    finally:
        page.remove_listener("dialog", on_dialog)


def _path(url: str) -> str:
    from urllib.parse import urlparse

    return urlparse(url).path or "/"
