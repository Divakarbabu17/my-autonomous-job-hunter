"""Fake Naukri and LinkedIn sites for connection tests (never the real sites).

Naukri: login sets an ``nauk_at`` cookie; the profile page uploads the resume with fetch()
(like the real site) and shows a toast. ``mode`` switches its behaviour:
    normal | captcha | otp | confirm (in-page modal) | native_confirm (window.confirm) |
    error | silent (accepted, but nothing shown) | slow (server takes 3 s)
LinkedIn: login sets ``li_at`` (lifetime ``li_at_max_age``) and lands on /feed/.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _page(title: str, body: str) -> bytes:
    return f"<!doctype html><html><head><title>{title}</title></head><body>{body}</body></html>".encode()


LOGIN_FORM = """<h1>Login</h1><form method="post" action="{action}">
<label for="username">Email ID / Username</label><input id="username" name="username">
<label for="password">Password</label><input id="password" name="password" type="password">
<button type="submit" id="login">Login</button></form>"""


class _Server:
    def __init__(self, host: str) -> None:
        self.host = host
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.tokens: set[str] = set()
        self.logins: list[dict] = []  # what the login form posted (tests assert it isn't stored anywhere)

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.server.server_address[1]}"

    def start(self):
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _handler(self):  # pragma: no cover - overridden
        raise NotImplementedError


def _cookies(handler) -> dict[str, str]:
    raw = handler.headers.get("Cookie", "")
    return dict(part.strip().split("=", 1) for part in raw.split(";") if "=" in part)


class MockNaukri(_Server):
    def __init__(self) -> None:
        super().__init__("127.0.0.1")
        self.mode = "normal"
        self.uploads: list[dict] = []
        self.last_upload_date: str | None = None

    def _handler(self):
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, body: bytes, status: int = 200, headers: dict | None = None, content_type="text/html") -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _logged_in(self) -> bool:
                return _cookies(self).get("nauk_at") in site.tokens

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/nlogin/login":
                    return self._send(_page("Naukri login", LOGIN_FORM.format(action="/nlogin/login")))
                if path.startswith("/mnjuser/") and not self._logged_in():
                    return self._send(b"", 302, {"Location": "/nlogin/login"})
                if path == "/mnjuser/homepage":
                    return self._send(_page("Home", "<h1>Welcome back</h1>"))
                if path == "/mnjuser/profile":
                    return self._send(_page("Profile", site._profile()))
                return self._send(_page("Not found", "nope"), 404)

            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                path = self.path.split("?")[0]
                if path == "/nlogin/login":
                    site.logins.append({"size": len(body)})
                    token = secrets.token_hex(16)
                    site.tokens.add(token)
                    return self._send(b"", 302, {"Location": "/mnjuser/homepage",
                                                 "Set-Cookie": f"nauk_at={token}; Path=/; Max-Age=86400; HttpOnly"})
                if path == "/mnjuser/upload":
                    if not self._logged_in():
                        return self._send(b'{"error":"login"}', 401, content_type="application/json")
                    if site.mode == "slow":
                        time.sleep(3)
                    name = re.search(rb'filename="([^"]*)"', body)
                    content = body.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0] if b"\r\n\r\n" in body else b""
                    if site.mode == "error":
                        return self._send(b'{"error":"failed"}', 500, content_type="application/json")
                    site.uploads.append({"filename": name.group(1).decode() if name else None,
                                         "sha256": hashlib.sha256(content).hexdigest(), "size": len(content)})
                    site.last_upload_date = datetime.now().strftime("%b %d, %Y")
                    return self._send(b'{"ok":true}', content_type="application/json")
                return self._send(b"", 404)

        return Handler

    def _profile(self) -> str:
        mode = self.mode
        captcha = '<div class="g-recaptcha" data-sitekey="k" style="width:300px;height:80px">captcha</div>' if mode == "captcha" else ""
        uploaded = f"Uploaded on {self.last_upload_date}" if self.last_upload_date else "Uploaded on Jan 05, 2026"
        after_upload = {
            "otp": "show('Enter OTP sent to your registered mobile number to continue');",
            "silent": "",
            "error": "",
        }.get(mode, "show('Resume has been successfully uploaded.');")
        before_upload = {
            "confirm": "document.getElementById('confirm').style.display='block'; return;",
            "native_confirm": "if (!window.confirm('Are you sure you want to replace your resume?')) { return; }",
        }.get(mode, "")
        return f"""
<h1>Your profile</h1>{captcha}
<div id="resume">Resume · current.pdf · {uploaded}</div>
<input type="file" id="attachCV" name="file">
<div id="toast"></div>
<div id="confirm" role="dialog" style="display:none">Are you sure you want to replace your existing resume?
  <button id="yes">Yes, replace</button></div>
<script>
function show(text) {{ document.getElementById('toast').textContent = text; }}
document.getElementById('attachCV').addEventListener('change', async (event) => {{
  {before_upload}
  const data = new FormData(); data.append('file', event.target.files[0]);
  const response = await fetch('/mnjuser/upload', {{method: 'POST', body: data}});
  if (!response.ok) {{ show('Upload failed. Please try again.'); return; }}
  {after_upload}
}});
</script>"""


class MockLinkedIn(_Server):
    def __init__(self) -> None:
        super().__init__("localhost")
        self.li_at_max_age = 86400
        self.requests: list[str] = []  # every request the agent makes to "LinkedIn"

    def _handler(self):
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, body: bytes, status: int = 200, headers: dict | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/html")
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                site.requests.append(f"GET {self.path}")
                path = self.path.split("?")[0]
                if path == "/login":
                    return self._send(_page("LinkedIn Login", LOGIN_FORM.format(action="/checkpoint/lg/login-submit")))
                if path.startswith("/feed"):
                    if _cookies(self).get("li_at") not in site.tokens:
                        return self._send(b"", 302, {"Location": "/login"})
                    return self._send(_page("Feed", "<h1>Feed</h1>"))
                return self._send(b"", 404)

            def do_POST(self) -> None:  # noqa: N802
                site.requests.append(f"POST {self.path}")
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                token = secrets.token_hex(16)
                site.tokens.add(token)
                return self._send(b"", 302, {"Location": "/feed/",
                                             "Set-Cookie": f"li_at={token}; Path=/; Max-Age={site.li_at_max_age}; HttpOnly"})

        return Handler


def type_credentials(page) -> None:
    """Plays the user in the login window (tests only)."""
    page.fill("#username", "user@example.test")
    page.fill("#password", "not-a-real-password")
    page.click("#login")
