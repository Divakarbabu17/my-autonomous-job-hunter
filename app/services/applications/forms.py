"""Understand an application form: its fields, their meaning, and anything that blocks automation.

Works on the rendered HTML of a page (from the browser, or a mocked site in tests), using only
the standard library. Nothing here submits anything.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from typing import Any

TEXT_INPUTS = {"text", "email", "tel", "url", "number", "search", "date", ""}
IGNORED_INPUTS = {"hidden", "submit", "button", "image", "reset"}

# Things the agent must never try to get past: they go to the user.
CAPTCHA_MARKERS = re.compile(
    r"g-recaptcha|recaptcha/api|recaptcha/enterprise|grecaptcha|h-captcha|hcaptcha|"
    r"cf-turnstile|challenges\.cloudflare\.com|captcha",
    re.I,
)
OTP_MARKERS = re.compile(r"one[- ]time (pass)?code|verification code|enter the code|\botp\b|2fa|two-factor", re.I)
ASSESSMENT_MARKERS = re.compile(r"hackerrank|codility|codesignal|testgorilla|coderbyte|online assessment|coding challenge", re.I)

# Field roles, matched against "label + name". Order matters: first match wins.
ROLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("eeo", re.compile(r"\b(gender|sex|race|ethnic|hispanic|latino|veteran|disabilit|sexual orientation|pronoun|demographic)", re.I)),
    ("legal", re.compile(
        r"(i (hereby )?(certify|declare|confirm|acknowledge|agree|consent|attest)|declaration|attest|"
        r"terms (and|&) conditions|privacy (policy|notice)|consent|criminal|convicted|background check|"
        r"government official|public official|politically exposed|non-?compete|"
        r"(currently|previously|ever) (work|been employed)|worked for .* (before|in the past)|"
        r"applies to you|true and (complete|accurate))", re.I)),
    ("sponsorship", re.compile(r"sponsor|visa", re.I)),
    ("work_authorization", re.compile(r"(authori[sz]ed|eligible|right) to work|work (permit|authori[sz]ation)|legally", re.I)),
    ("resume", re.compile(r"\b(resume|résumé|cv)\b|curriculum", re.I)),
    ("cover_letter", re.compile(r"cover[ _-]?letter|motivation(al)? letter", re.I)),
    ("first_name", re.compile(r"first[ _-]?name|given[ _-]?name|forename|\bfname\b", re.I)),
    ("last_name", re.compile(r"last[ _-]?name|surname|family[ _-]?name|\blname\b", re.I)),
    ("preferred_name", re.compile(r"preferred[ _-]?(first[ _-]?)?name", re.I)),
    ("current_company", re.compile(r"(current|most recent|present|latest|last|previous)( or (previous|past))? (company|employer|firm)|employer name|firm you|company you", re.I)),
    ("current_title", re.compile(r"(current|most recent|present|latest|last|previous)( or (previous|past))? (job )?(title|role|position|designation)|job title", re.I)),
    ("full_name", re.compile(r"^(full[ _-]?)?name\b(?!\s+of\b)|\bfull[ _-]?name|your (full )?name", re.I)),
    ("email", re.compile(r"e-?mail", re.I)),
    ("phone", re.compile(r"phone|mobile|telephone|\btel\b", re.I)),
    ("linkedin", re.compile(r"linked[ _-]?in", re.I)),
    ("github", re.compile(r"github", re.I)),
    ("website", re.compile(r"website|portfolio|personal (site|url)|\bblog\b", re.I)),
    ("relocation", re.compile(r"relocat", re.I)),
    ("city", re.compile(r"\b(city|current location|where are you (based|located)|location)\b", re.I)),
    ("how_heard", re.compile(r"how did you (hear|find|learn)|source|referr", re.I)),
    ("salary", re.compile(r"salary|compensation|pay expectation|\bctc\b", re.I)),
    ("notice_period", re.compile(r"notice period|start date|when can you start|availability", re.I)),
]
# The order above lists preferred_name after first_name; fix the overlap explicitly.
_PREFERRED_FIRST = re.compile(r"preferred", re.I)


@dataclass
class FormField:
    key: str  # the input's name (or id) on the page; used to fill it
    label: str
    kind: str  # text | email | tel | url | textarea | file | select | radio | checkbox
    required: bool = False
    options: list[str] = field(default_factory=list)
    role: str = "custom"
    frame: int = 0  # index of the frame that holds the form (0 = main page)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FormSchema:
    url: str
    fields: list[FormField]
    captcha: bool = False
    login_required: bool = False
    otp_required: bool = False
    assessment: bool = False
    has_submit: bool = False
    form_index: int | None = None  # which <form> element (document order) holds the fields

    @property
    def blocker(self) -> tuple[str, str] | None:
        """(kind, reason) when the page needs a human before anything else can happen."""
        if self.captcha:
            return "captcha", "The application form is protected by a CAPTCHA, which the agent never bypasses."
        if self.login_required:
            return "login", "The employer's site requires you to sign in (or create an account) to apply."
        if self.otp_required:
            return "otp", "The site asks for a one-time verification code."
        if self.assessment:
            return "assessment", "The application includes an assessment or coding challenge."
        if not self.fields:
            return "unsupported_form", "No application form was found on the page."
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "fields": [f.to_dict() for f in self.fields],
            "captcha": self.captcha,
            "login_required": self.login_required,
            "otp_required": self.otp_required,
            "assessment": self.assessment,
        }


REQUIRED_MARKS = re.compile(r"[*✱∗]")
GENERIC_LABELS = re.compile(
    r"^(type (your|a) (response|answer)|your (answer|response)|answer|select( one| an option)?\.*|choose\.*|"
    r"please select\.*|enter text|start typing\.*|click to upload|attach|upload( file)?)$",
    re.I,
)


def clean_label(text: str) -> str:
    return re.sub(r"\s+", " ", REQUIRED_MARKS.sub("", text)).strip()


def is_meaningful_label(text: str) -> bool:
    cleaned = clean_label(text)
    return len(cleaned) > 1 and not GENERIC_LABELS.match(cleaned)


def classify(label: str, key: str, kind: str) -> str:
    text = f"{label} {key}".strip()
    if _PREFERRED_FIRST.search(text) and re.search(r"name", text, re.I):
        return "preferred_name"
    if kind == "file":
        if re.search(r"cover|motivation", text, re.I):
            return "cover_letter"
        if re.search(r"resume|résumé|\bcv\b|curriculum", text, re.I):
            return "resume"
    for role, pattern in ROLE_PATTERNS:
        if pattern.search(text):
            if role in VALUE_ROLES and YES_NO_QUESTION.match(clean_label(label)):
                return "custom"  # "do you plan to work from a remote location?" wants yes/no, not a city
            return role
    return "custom"


# Roles whose answer is a value (a city, a name, a URL...): never the answer to a yes/no question.
VALUE_ROLES = {"city", "website", "linkedin", "github", "full_name", "first_name", "last_name", "email", "phone",
               "current_company", "current_title", "how_heard", "salary", "notice_period"}
YES_NO_QUESTION = re.compile(r"^\s*(if\b[^?]*?,\s*)?(do|does|did|are|is|was|were|will|would|have|has|can|could|should)\b", re.I)


def normalise_question(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", label.lower())).strip()


class _FormParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.inputs: list[dict[str, Any]] = []
        self.labels_for: dict[str, str] = {}
        self._label_stack: list[dict[str, Any]] = []  # open <label> elements
        self._legend: list[str] = []
        self._in_legend = False
        self._fieldset_legends: list[str] = []
        self._select: dict[str, Any] | None = None
        self._option: dict[str, Any] | None = None
        self._textarea: dict[str, Any] | None = None
        self.password = False
        self.submit = False
        self.captcha_attr = False
        self.form_count = 0
        self._current_form: int | None = None  # index of the open <form>, None outside forms
        self.password_forms: set[int | None] = set()
        self.submit_forms: set[int | None] = set()
        self._skip_depth = 0  # inside <script>/<style>
        self.text_parts: list[str] = []
        self._last_text = ""  # last meaningful text before the current element

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k: (v or "") for k, v in attrs_list}
        if tag in ("script", "style"):
            src = attrs.get("src", "")
            if CAPTCHA_MARKERS.search(src):
                self.captcha_attr = True
            self._skip_depth += 1
            return
        attr_blob = " ".join(f"{k}={v}" for k, v in attrs.items() if k in ("class", "id", "src", "data-sitekey", "name"))
        if CAPTCHA_MARKERS.search(attr_blob) or "data-sitekey" in attrs:
            self.captcha_attr = True
        if tag == "form":
            self._current_form = self.form_count
            self.form_count += 1
        if tag == "label":
            self._label_stack.append({"for": attrs.get("for"), "text": "", "inputs": []})
        elif tag == "legend":
            self._in_legend = True
            self._legend = []
        elif tag == "fieldset":
            self._fieldset_legends.append("")
        elif tag == "input":
            kind = attrs.get("type", "text").lower()
            if kind == "password":
                self.password = True
                self.password_forms.add(self._current_form)
            if kind in ("submit", "image"):
                self.submit = True
                self.submit_forms.add(self._current_form)
            if kind in IGNORED_INPUTS:
                return
            self._add_input(tag, kind, attrs)
        elif tag == "select":
            self._select = self._add_input(tag, "select", attrs)
        elif tag == "option" and self._select is not None:
            self._option = {"value": attrs.get("value"), "text": ""}
        elif tag == "textarea":
            self._textarea = self._add_input(tag, "textarea", attrs)
        elif tag == "button":
            if attrs.get("type", "submit").lower() == "submit":
                self.submit = True
                self.submit_forms.add(self._current_form)

    def _add_input(self, tag: str, kind: str, attrs: dict[str, str]) -> dict[str, Any]:
        item = {
            "tag": tag,
            "kind": kind,
            "name": attrs.get("name") or attrs.get("id") or "",
            "id": attrs.get("id", ""),
            "value": attrs.get("value", ""),
            "required": "required" in attrs or attrs.get("aria-required") == "true",
            "aria_label": attrs.get("aria-label", ""),
            "placeholder": attrs.get("placeholder", ""),
            "options": [],
            "label": "",
            "preceding_text": self._last_text,
            "legend": self._fieldset_legends[-1] if self._fieldset_legends else "",
            "form": self._current_form,
        }
        if self._label_stack:
            self._label_stack[-1]["inputs"].append(item)
            item["wrapping_label"] = self._label_stack[-1]
        self.inputs.append(item)
        return item

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "form":
            self._current_form = None
        if tag == "label" and self._label_stack:
            label = self._label_stack.pop()
            text = re.sub(r"\s+", " ", label["text"]).strip()
            if label["for"]:
                self.labels_for[label["for"]] = text
            for item in label["inputs"]:
                item["label"] = item["label"] or text
        elif tag == "legend":
            self._in_legend = False
            if self._fieldset_legends:
                self._fieldset_legends[-1] = re.sub(r"\s+", " ", "".join(self._legend)).strip()
        elif tag == "fieldset" and self._fieldset_legends:
            self._fieldset_legends.pop()
        elif tag == "option" and self._option is not None and self._select is not None:
            text = re.sub(r"\s+", " ", self._option["text"]).strip()
            if text and (self._option["value"] is None or self._option["value"] != ""):
                self._select["options"].append(text)
            self._option = None
        elif tag == "select":
            self._select = None
        elif tag == "textarea":
            self._textarea = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._label_stack:
            self._label_stack[-1]["text"] += data
        if self._in_legend:
            self._legend.append(data)
        if self._option is not None:
            self._option["text"] += data
        stripped = data.strip()
        if stripped:
            self.text_parts.append(stripped)
            if len(REQUIRED_MARKS.sub("", stripped).strip()) > 2:  # skip lone "*" / "✱" spans
                self._last_text = stripped[-200:]


def looks_like_application(fields: list[FormField]) -> bool:
    """A job application, not a newsletter signup, search box or login form."""
    roles = {f.role for f in fields}
    if "resume" in roles:
        return True
    return "email" in roles and bool(roles & {"first_name", "last_name", "full_name"}) and len(fields) >= 3


def parse_form(html: str, url: str = "", frame: int = 0, require_application: bool = False) -> FormSchema:
    """Read the page's forms separately and return the one that is the application.

    With ``require_application`` (used when automating real pages) a page whose only forms are
    e.g. a newsletter signup yields no fields, so nothing is ever typed into the wrong form.
    """
    parser = _FormParser()
    parser.feed(html)
    page_text = " ".join(parser.text_parts)

    groups: dict[int | None, dict[str, FormField]] = {}
    for item in parser.inputs:
        key = item["name"]
        if not key:
            continue
        fields = groups.setdefault(item.get("form"), {})
        candidates = [
            parser.labels_for.get(item["id"]) if item["id"] else None,
            item["label"], item["aria_label"], item.get("legend"), item["preceding_text"], item["placeholder"],
        ]
        label = next((clean_label(c) for c in candidates if c and is_meaningful_label(c)), key)
        kind = item["kind"]
        if kind in ("radio", "checkbox"):
            group_label = item.get("legend") or label
            option_text = label if item.get("legend") else (item["value"] or label)
            existing = fields.get(key)
            if existing:
                existing.options.append(option_text)
                existing.required = existing.required or item["required"]
                continue
            # A lone checkbox is a yes/no statement; its label is the question.
            fields[key] = FormField(
                key=key, label=group_label, kind=kind, required=item["required"],
                options=[option_text], frame=frame,
            )
            continue
        if kind not in TEXT_INPUTS and kind not in ("file", "select", "textarea"):
            continue
        if kind in ("", "search", "number", "date"):
            kind = "text"
        fields[key] = FormField(
            key=key, label=label, kind=kind, required=item["required"], options=list(item["options"]), frame=frame,
        )

    for fields in groups.values():
        for f in fields.values():
            f.role = classify(f.label, f.key, f.kind)

    ranked = sorted(
        ((looks_like_application(list(f.values())), len(f), index) for index, f in groups.items()),
        key=lambda t: (t[0], t[1]), reverse=True,
    )
    chosen: int | None = None
    chosen_fields: list[FormField] = []
    if ranked and (ranked[0][0] or not require_application):
        chosen = ranked[0][2]
        chosen_fields = list(groups[chosen].values())
    is_application = bool(chosen_fields) and looks_like_application(chosen_fields)
    # A sign-in box elsewhere on the page doesn't block the application form; a page with
    # only a sign-in form (e.g. "Sign in to apply") does.
    login = (chosen in parser.password_forms) if chosen_fields else bool(parser.password_forms)

    return FormSchema(
        url=url,
        fields=chosen_fields,
        captcha=parser.captcha_attr,
        login_required=login,
        otp_required=bool(OTP_MARKERS.search(page_text)) and not is_application,
        assessment=bool(ASSESSMENT_MARKERS.search(page_text)),
        has_submit=chosen in parser.submit_forms,
        form_index=chosen,
    )


CONFIRMATION_MARKERS = re.compile(
    r"application (has been |was )?(submitted|received)|thank you for (your application|applying)|"
    r"thanks for applying|we('ve| have) received your application|successfully (submitted|applied)",
    re.I,
)
REFERENCE_RE = re.compile(
    r"(?:(?:application|confirmation|submission)\s*(?:reference|id|number|no\.?|#|code)|reference(?:\s*(?:id|number|no\.?|code))?)"
    r"\s*(?:is\s*)?[:#]?\s*((?=[A-Z-]*\d)[A-Z0-9][A-Z0-9-]{3,40})",
    re.I,
)
ERROR_MARKERS = re.compile(r"(this field is required|is required|please (fill|complete|correct)|invalid|error)", re.I)


def page_text(html: str) -> str:
    parser = _FormParser()
    parser.feed(html)
    return " ".join(parser.text_parts)
