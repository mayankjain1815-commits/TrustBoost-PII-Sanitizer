#!/usr/bin/env python3
"""Regression tests for the integration example in .cursor/rules.

Run with:  python3 -m unittest test_cursor_rules -v

The rules file tells coding agents to call TrustBoost before sending text to
an LLM. The example must fail closed: if sanitization does not succeed, it
must not hand the original text to the caller.
"""

import pathlib
import unittest
from unittest import mock

RULES = pathlib.Path(__file__).with_name(".cursor") / "rules"


def load_sanitize_before_llm():
    """Execute the Python example embedded in .cursor/rules."""
    text = RULES.read_text(encoding="utf-8")
    start = text.index("def sanitize_before_llm")
    end = text.index("## Context modes")
    namespace = {}
    exec(compile(text[start:end], str(RULES), "exec"), namespace)
    return namespace["sanitize_before_llm"]


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


class FailClosedTests(unittest.TestCase):
    def setUp(self):
        self.sanitize_before_llm = load_sanitize_before_llm()

    def test_non_200_response_does_not_return_unsanitized_text(self):
        """A failed sanitization must raise, not pass the raw text through."""
        with mock.patch("requests.post", return_value=FakeResponse(503)):
            with self.assertRaises(RuntimeError):
                self.sanitize_before_llm("My SSN is 123-45-6789")

    def test_successful_response_returns_sanitized_content(self):
        payload = {"data": {"sanitized_content": "My SSN is [REDACTED]"}}
        with mock.patch("requests.post", return_value=FakeResponse(200, payload)):
            self.assertEqual(
                self.sanitize_before_llm("My SSN is 123-45-6789"),
                "My SSN is [REDACTED]",
            )


if __name__ == "__main__":
    unittest.main()
