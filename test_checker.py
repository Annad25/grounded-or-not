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


if __name__ == "__main__":
    unittest.main()
