"""Deferred evidence checks using fixed excerpts only."""
import unittest

from grounding import audit_answer


class EvidenceChecks(unittest.TestCase):
    rows = [dict(text="Pune recorded 25 degrees.", url="https://example.org/a"),
            dict(excerpt="Mumbai recorded 32 degrees.", url="https://example.org/b")]

    def test_check_cited_source_only(self):
        report = audit_answer("Pune recorded 32 degrees [1].", self.rows)
        self.assertEqual(report["flagged"], 1)
        self.assertIn("32", report["issues"][0]["reasons"][0])
        self.assertEqual(audit_answer("Pune recorded 25 degrees. [1]", self.rows)["state"], "no_flags")

    def test_no_evidence_or_bad_marker(self):
        self.assertEqual(audit_answer("Unverified", [])["state"], "no_evidence")
        self.assertEqual(audit_answer("Claim [2]", self.rows[:1])["state"], "review")
        self.assertEqual(audit_answer("Claim [1]", [dict(kind="review", text="Claim")])["sources"], 0)

    def test_quote_link_negation(self):
        for claim, reason in [('“Pune was sunny” [1]', "Quotation"),
                              ("See https://example.org/b [1]", "Link"),
                              ("Pune never recorded 25 degrees [1]", "negation")]:
            report = audit_answer(claim, self.rows)
            self.assertIn(reason, str(report["issues"]))

    def test_output_limits(self):
        report = audit_answer("Mismatch [9]. " * 200, self.rows)
        self.assertTrue(report["truncated"])
        self.assertEqual(len(report["issues"]), 12)
        self.assertEqual(report["sentences"], 100)
