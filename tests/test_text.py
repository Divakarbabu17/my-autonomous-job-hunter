from app.services.text import detect_remote, html_to_text, parse_salary


def test_html_to_text_preserves_paragraph_breaks() -> None:
    text = html_to_text("<h2>Requirements</h2><ul><li>Go</li><li>Kubernetes</li></ul>")
    assert "Requirements" in text
    assert "- Go" in text
    assert "- Kubernetes" in text


def test_salary_parser_reads_a_k_salary_range() -> None:
    salary = parse_salary("The salary is $150K-$190K per year.")
    assert salary == {"min": 150000, "max": 190000, "currency": "USD"}


def test_detect_remote_location() -> None:
    assert detect_remote("Europe (Remote)")
    assert not detect_remote("Berlin, Germany", "This is not a remote role")
