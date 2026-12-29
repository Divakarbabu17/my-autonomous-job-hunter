"""A fake employer careers site for application-automation tests (runs on 127.0.0.1).

Every POST is recorded in ``MockATS.submissions`` so tests can assert exactly what was sent,
and that nothing was sent twice.
"""

from __future__ import annotations

import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STANDARD_FIELDS = """
  <label for="first_name">First Name *</label><input id="first_name" name="first_name" required>
  <label for="last_name">Last Name *</label><input id="last_name" name="last_name" required>
  <label for="email">Email *</label><input id="email" name="email" type="email" required>
  <label for="phone">Phone *</label><input id="phone" name="phone" type="tel" required>
  <label for="resume">Resume/CV *</label><input id="resume" name="resume" type="file" required>
  <label for="linkedin">LinkedIn Profile</label><input id="linkedin" name="linkedin">
  <label for="cover_letter">Cover Letter</label><textarea id="cover_letter" name="cover_letter"></textarea>
  <label for="gender">Gender</label>
  <select id="gender" name="gender"><option value="">Select</option><option>Male</option><option>Female</option><option>Decline to self-identify</option></select>
"""

EXTRAS = {
    "simple": "",
    "captcha": '<div class="g-recaptcha" data-sitekey="test-key"></div>',
    "custom": """
  <label for="why">Why do you want to work at Acme? *</label><textarea id="why" name="why" required></textarea>
  <label for="heard">How did you hear about this job? *</label>
  <select id="heard" name="heard" required><option value="">Select</option><option>LinkedIn</option><option>Company website</option><option>Referral</option></select>
""",
    "legal": """
  <input type="checkbox" id="certify" name="certify" value="yes" required>
  <label for="certify">I certify that the information provided is true and complete *</label>
""",
    "error": "",
    "slow": "",
    # Screening questions as real ATS forms ask them (answered from the application profile).
    "screening": """
  <fieldset><legend>Are you legally authorized to work in the country where this job is located? *</legend>
  <input type="radio" id="auth_y" name="auth" value="1" required><label for="auth_y">Yes</label>
  <input type="radio" id="auth_n" name="auth" value="0"><label for="auth_n">No</label></fieldset>
  <label for="sponsor">Will you now or in the future require visa sponsorship? *</label>
  <select id="sponsor" name="sponsor" required><option value="">Select...</option><option>Yes</option><option>No</option></select>
  <label for="country">Country *</label>
  <select id="country" name="country" required><option value="">Select...</option><option>British Indian Ocean Territory</option><option>Germany</option><option>India</option></select>
  <label for="years">Years of professional experience *</label>
  <select id="years" name="years" required><option value="">Select...</option><option>0-2 years</option><option>3-5 years</option><option>6-10 years</option><option>10+ years</option></select>
  <fieldset><legend>Do you have more than 9 years of experience? *</legend>
  <input type="radio" id="nine_y" name="nine" value="y" required><label for="nine_y">Yes</label>
  <input type="radio" id="nine_n" name="nine" value="n"><label for="nine_n">No</label></fieldset>
  <fieldset><legend>Which public cloud platforms have you used? *</legend>
  <input type="checkbox" id="c_aws" name="clouds" value="aws"><label for="c_aws">AWS</label>
  <input type="checkbox" id="c_gcp" name="clouds" value="gcp"><label for="c_gcp">Google Cloud (GCP)</label>
  <input type="checkbox" id="c_az" name="clouds" value="azure"><label for="c_az">Microsoft Azure</label></fieldset>
  <label for="degree">Highest degree *</label>
  <select id="degree" name="degree" required><option value="">Select...</option><option>Master of Engineering</option><option>Bachelor's Degree</option><option>High School</option></select>
  <label for="notice">Notice period *</label><input id="notice" name="notice" required>
  <label for="ctc">Current CTC *</label><input id="ctc" name="ctc" required>
  <label for="source">How did you hear about this opportunity? *</label>
  <select id="source" name="source" required><option value="">Select...</option><option>LinkedIn</option><option>Company website</option><option>Referral</option></select>
  <fieldset><legend>Have you previously worked at MongoDB? *</legend>
  <input type="radio" id="mdb_y" name="mongodb" value="yes" required><label for="mdb_y">Yes</label>
  <input type="radio" id="mdb_n" name="mongodb" value="no"><label for="mdb_n">No</label></fieldset>
  <fieldset><legend>Are you located in Cuba, Iran, North Korea or Syria? *</legend>
  <input type="radio" id="sanc_y" name="sanctions" value="yes" required><label for="sanc_y">Yes</label>
  <input type="radio" id="sanc_n" name="sanctions" value="no"><label for="sanc_n">No</label></fieldset>
  <input type="checkbox" id="privacy" name="privacy" value="ack" required>
  <label for="privacy">I acknowledge the Privacy Policy *</label>
  <label for="portfolio_note">Anything else you'd like to share?</label><textarea id="portfolio_note" name="portfolio_note"></textarea>
""",
}


def page(title: str, body: str) -> bytes:
    return f"<!doctype html><html><head><title>{title}</title></head><body>{body}</body></html>".encode()


def form_page(name: str) -> bytes:
    return page(f"Apply - {name}", f"""
<h1>Senior Backend Engineer at Acme</h1>
<form method="post" action="/submit/{name}" enctype="multipart/form-data">
{STANDARD_FIELDS}{EXTRAS[name]}
<button type="submit">Submit application</button>
</form>""")


class MockATS:
    def __init__(self) -> None:
        self.submissions: list[dict] = []
        self.slow_remaining = 0  # how many GETs of /jobs/slow hang before it recovers
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def start(self) -> "MockATS":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _handler(self):
        ats = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep test output clean
                pass

            def _send(self, body: bytes, status: int = 200, content_type: str = "text/html") -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/robots.txt":
                    return self._send(b"User-agent: *\nDisallow: /private/\n", content_type="text/plain")
                match = re.fullmatch(r"/(?:private/)?jobs/(\w+)", path)
                if match and match.group(1) in EXTRAS:
                    if match.group(1) == "slow" and ats.slow_remaining > 0:
                        ats.slow_remaining -= 1
                        time.sleep(4)
                    return self._send(form_page(match.group(1)))
                if path == "/jobs/login":
                    return self._send(page("Sign in", """
<h1>Sign in to apply</h1><form method="post" action="/login">
<label for="u">Email</label><input id="u" name="username"><label for="p">Password</label>
<input id="p" name="password" type="password"><button type="submit">Sign in</button></form>"""))
                if path == "/jobs/embedded":
                    return self._send(page("Careers", '<h1>Careers at Acme</h1><iframe src="/jobs/simple" width="800" height="900"></iframe>'))
                newsletter = """<form method="post" action="/submit/newsletter"><label for="nl">Get industry insights and updates from Acme</label>
<input id="nl" name="newsletter_email" type="email" required><button type="submit">Subscribe</button></form>"""
                if path == "/jobs/newsletter":  # like Stripe's listing page: no application form at all
                    return self._send(page("Job", f"<h1>Senior Backend Engineer</h1><p>About the role.</p>{newsletter}"))
                if path == "/jobs/listing":  # newsletter box + an Apply link to the real form
                    # Like stripe.com: the accessible name carries hidden extra text.
                    return self._send(page("Job", f'<h1>Senior Backend Engineer</h1>{newsletter}'
                                       '<a href="/jobs/simple" aria-label="Apply now for Senior Backend Engineer, Berlin">Apply now</a>'))
                if path == "/jobs/mixed":  # header sign-in + newsletter + the application form on one page
                    signin = """<form method="post" action="/login"><input name="username"><input name="password" type="password">
<button type="submit">Sign in</button></form>"""
                    application = form_page("simple").decode().split("<body>")[1].split("</body>")[0].replace("/submit/simple", "/submit/mixed")
                    return self._send(page("Job", signin + newsletter + application))
                if path == "/jobs/landing":
                    return self._send(page("Job", '<h1>Senior Backend Engineer</h1><p>Great job.</p><a href="/jobs/simple">Apply</a>'))
                return self._send(page("Not found", "<h1>Not found</h1>"), status=404)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                name = self.path.rsplit("/", 1)[-1]
                fields = dict(re.findall(rb'name="([^"]+)"\r\n\r\n([^\r]*)', body))
                files = re.findall(rb'name="([^"]+)"; filename="([^"]*)"', body)
                ats.submissions.append({
                    "form": name,
                    "fields": {k.decode(): v.decode(errors="replace") for k, v in fields.items()},
                    "files": {k.decode(): v.decode() for k, v in files},
                    "size": length,
                })
                if name == "newsletter":
                    return self._send(page("Subscribed", "<h1>Thanks for subscribing!</h1>"))
                if name == "error":
                    return self._send(page("Apply", f"""
<h1>Senior Backend Engineer at Acme</h1><p class="error">Error: Phone is required in international format.</p>
<form method="post" action="/submit/error">{STANDARD_FIELDS}<button type="submit">Submit application</button></form>"""))
                reference = f"ACME-{len(ats.submissions):05d}"
                return self._send(page("Thank you", f"""
<h1>Thank you for applying!</h1><p>Your application has been submitted.</p>
<p>Application reference: {reference}</p>"""))

        return Handler
