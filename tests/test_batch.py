import json
import unittest
import pandas as pd
from fastapi.testclient import TestClient
from api.main import app
from api.batch import rank_csv
from src.segments import REPORT
from src.predict import ROOT, score


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((ROOT / "example.json").read_text())
        self.rows = [dict(self.row, Contract="Two year"), self.row]

    def test_order_and_parity(self):
        client = TestClient(app)
        out = client.post("/predict/batch", json=self.rows).json()
        self.assertEqual(out, [dict(record=i, **score(r)) for i, r in enumerate(self.rows, 1)])
        ranked = rank_csv(pd.DataFrame(self.rows).to_csv(index=False).encode())
        self.assertEqual(ranked.Record.tolist(), [2, 1])
        self.assertEqual(ranked.Review.tolist(), [True, False])

    def test_invalid(self):
        client = TestClient(app)
        for rows in [[], [dict(self.row, tenure=-1)], [dict(self.row, InternetService="No")]]:
            self.assertEqual(client.post("/predict/batch", json=rows).status_code, 422)
            with self.assertRaises(ValueError):
                rank_csv(pd.DataFrame(rows).to_csv(index=False).encode())

    def test_limits(self):
        data = pd.DataFrame([self.row] * 10000).to_csv(index=False).encode()
        self.assertEqual(len(rank_csv(data)), 10000)
        with self.assertRaises(ValueError):
            rank_csv(data + data.splitlines(keepends=True)[1])

    def test_totals(self):
        groups = pd.read_csv(REPORT).groupby("Group")[["Customers", "Churned"]].sum()
        self.assertEqual(groups.values.tolist(), [[7043, 1869]] * 5)
