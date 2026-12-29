import re
from dataclasses import dataclass


COMPANY_SUFFIXES = {"inc", "llc", "ltd", "corp", "co", "ai", "labs", "hq", "technologies"}
LEVEL_WORDS = {"senior", "sr", "staff", "principal", "lead", "junior", "jr", "associate", "intern"}
STOP_WORDS = {"the", "a", "an", "of", "and", "for", "to", "at", "in", "i", "ii", "iii"}


@dataclass(frozen=True)
class DuplicateMatch:
    company: str
    title: str
    application_status: str


def company_key(name: str) -> str:
    words = re.findall(r"[^\W\d]+", name.lower(), flags=re.UNICODE)
    # Strip trailing legal/brand suffixes repeatedly ("Example Corp Inc" -> "example"),
    # keeping at least one word.
    while len(words) > 1 and words[-1] in COMPANY_SUFFIXES:
        words.pop()
    return "".join(words)


def title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in LEVEL_WORDS and word not in STOP_WORDS
    }


def titles_similar(first: str, second: str) -> bool:
    first_tokens = title_tokens(first)
    second_tokens = title_tokens(second)
    if not first_tokens or not second_tokens:
        return False
    union = first_tokens | second_tokens
    shared = first_tokens & second_tokens
    return len(shared) / len(union) >= 0.60


def duplicate_application(
    company: str,
    title: str,
    prior_applications: list[DuplicateMatch],
) -> list[DuplicateMatch]:
    key = company_key(company)
    return [
        prior
        for prior in prior_applications
        if company_key(prior.company) == key and titles_similar(prior.title, title)
    ]
