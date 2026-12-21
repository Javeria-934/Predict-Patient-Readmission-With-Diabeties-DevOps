import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "api")]

from app import app  # noqa: E402


class TriageApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.examples = {
            example["id"]: {**example["data"], "discharge_disposition_id": "1"}
            for example in cls.client.get("/api/presets").get_json()
        }

    def triage(self, patient):
        return self.client.post("/api/triage", json={"patient": patient})

    def test_examples_cover_all_three_results(self):
        expected = {"low": "low", "uncertain": "uncertain", "high": "high"}
        results = {name: self.triage(patient).get_json()["result"] for name, patient in self.examples.items()}
        self.assertEqual(results, expected)

    def test_result_follows_the_cutoffs(self):
        for patient in self.examples.values():
            body = self.triage(patient).get_json()
            low = body["score"] < body["lower_cutoff"]
            high = body["score"] > body["upper_cutoff"]
            self.assertEqual(body["result"], "low" if low else "high" if high else "uncertain")

    def test_cutoffs_change_with_age(self):
        patient = self.examples["uncertain"]
        younger = self.triage({**patient, "age": "[60-70)"}).get_json()
        older = self.triage({**patient, "age": "[80-90)"}).get_json()
        self.assertNotEqual(younger["lower_cutoff"], older["lower_cutoff"])

    def test_missing_field_is_rejected(self):
        patient = dict(self.examples["uncertain"])
        del patient["number_inpatient"]
        self.assertEqual(self.triage(patient).status_code, 422)


if __name__ == "__main__":
    unittest.main()
