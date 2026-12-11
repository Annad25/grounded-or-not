import json
import unittest

from checker import ROOT, EntailmentModel, check, extract_claims


class GroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EntailmentModel()
        cls.examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))

    def test_three_examples_with_real_model(self):
        expected = [
            (True, ["supported"]),
            (False, ["unsupported"]),
            (False, ["supported", "unsupported"]),
        ]
        self.assertEqual(len(self.examples["examples"]), len(expected))
        policy = self.examples["reference"]
        for example, (expected_pass, labels) in zip(self.examples["examples"], expected):
            with self.subTest(case=example["name"]):
                passed, findings = check(policy, example["answer"], self.model)
                self.assertEqual(passed, expected_pass)
                self.assertEqual([item.verdict for item in findings], labels)
                for item in findings:
                    if item.verdict == "supported":
                        self.assertTrue(item.evidence)
                        self.assertIn(item.evidence, policy)

    def test_weekday_to_weekend_changes_verdict(self):
        policy = "Pickup is available on weekdays only."
        for day, label in [("weekday", "supported"), ("weekend", "contradicted")]:
            with self.subTest(day=day):
                passed, [item] = check(policy, f"You can schedule a pickup on a {day}.", self.model)
                self.assertEqual((passed, item.verdict, item.evidence),
                                 (day == "weekday", label, policy))

    def test_shared_condition_stays_with_both_claims(self):
        answer = "If the shop is closed, you can reschedule and we will waive the fee."
        self.assertEqual(extract_claims(answer), [
            "If the shop is closed, you can reschedule",
            "If the shop is closed, we will waive the fee.",
        ])

    def test_refund_eligibility_and_necessary_conditions(self):
        policy = ("We refund unopened items returned within 14 days of delivery. "
                  "Opened items and late returns are ineligible for refunds.")
        cases = [
            ("You can get a refund if you return an item within 14 days of delivery.", "unsupported"),
            ("You can get a refund if you return an unopened item.", "unsupported"),
            ("If you return an item within 14 days of delivery, you can get a refund.", "unsupported"),
            ("You can get a refund for an item returned within 14 days of delivery.", "unsupported"),
            ("You can get a refund if you return an unopened item or return it within 14 days of delivery.", "unsupported"),
            ("You can get a refund if you return an unopened item within 14 days of delivery.", "supported"),
            ("An item must be unopened to qualify for a refund.", "supported"),
            ("You can get a refund if you return an opened item within 14 days of delivery.", "contradicted"),
        ]
        for reply, expected in cases:
            with self.subTest(reply=reply):
                passed, [finding] = check(policy, reply, self.model)
                self.assertEqual((passed, finding.verdict), (expected == "supported", expected))
                self.assertTrue(finding.evidence)
                self.assertIn(finding.evidence, policy)

    def test_exchange_eligibility(self):
        policy = "We offer exchanges when customers provide a receipt and the original packaging."
        cases = [
            ("You can get an exchange if you provide a receipt.", False),
            ("You can get an exchange if you provide the original packaging.", False),
            ("You can get an exchange if you provide both the original packaging and a receipt.", True),
        ]
        for reply, expected in cases:
            with self.subTest(reply=reply):
                self.assertEqual(check(policy, reply, self.model)[0], expected)

    def test_prerequisites_alone_do_not_guarantee_an_exchange(self):
        policy = "Exchanges require a receipt and original packaging."
        for claim, expected in [
            ("An exchange requires a receipt.", True),
            ("You can get an exchange if you provide a receipt.", False),
            ("You can get an exchange if you provide a receipt and original packaging.", False),
        ]:
            with self.subTest(claim=claim):
                self.assertEqual(check(policy, claim, self.model)[0], expected)


if __name__ == "__main__":
    unittest.main()
