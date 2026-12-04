import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tests._fixtures import fitted
from illiq.api import create_server, handle_request
from illiq.loader import load_market_csv
from illiq.synth import generate_market


class CsvLoaderTests(unittest.TestCase):
    def test_roundtrip_valid_csv_without_optional_columns(self):
        df = generate_market(40, seed=7).drop(columns=["last_trade_spread_bps", "tenor_yrs", "fair_spread_bps"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "market.csv"
            df.to_csv(p, index=False)
            loaded = load_market_csv(p)
        self.assertEqual(len(loaded), len(df))
        self.assertIn("tenor_yrs", loaded.columns)
        self.assertTrue(loaded["last_trade_spread_bps"].isna().all())

    def test_rejects_bad_schema_and_values(self):
        df = generate_market(10, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            df.drop(columns=["bid_ask_bps"]).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_market_csv(p)

            bad_rating = df.copy()
            bad_rating.loc[0, "rating"] = "CCC"
            bad_rating.to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_market_csv(p)

            bad_y = df.copy()
            bad_y.loc[0, "y_spread_bps"] = -5.0
            bad_y.to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_market_csv(p)

            p_empty = Path(tmp) / "empty.csv"
            df.iloc[0:0].to_csv(p_empty, index=False)
            with self.assertRaises(ValueError):
                load_market_csv(p_empty)

        with self.assertRaises(FileNotFoundError):
            load_market_csv("/nonexistent/path/market.csv")


class JsonApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng, _, _, _ = fitted()
        cls.srv = create_server(cls.eng, host="127.0.0.1", port=0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _req(self, method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_health_and_pricing_endpoints(self):
        st, body = self._req("GET", "/health")
        self.assertEqual(st, 200)
        self.assertTrue(body["fitted"])

        sample = {
            "bond": {"coupon_rate": 0.095, "freq": 2, "maturity": "2031-03-15", "daycount": "30/360"},
            "obs": {"rating": "BBB", "sector": "Financials", "size_mm": 40,
                    "days_since_trade": 75, "bid_ask_bps": 55, "last_trade_spread_bps": 260},
            "level": 0.9,
        }
        st, res = self._req("POST", "/price", sample)
        self.assertEqual(st, 200)
        self.assertLessEqual(res["price_lo"], res["clean_price"])
        self.assertLessEqual(res["clean_price"], res["price_hi"])

        st, batch = self._req("POST", "/price/batch", {"items": [sample, sample], "level": 0.9})
        self.assertEqual(st, 200)
        self.assertEqual(len(batch["results"]), 2)

        bad = {"bond": sample["bond"], "obs": {**sample["obs"], "rating": "INVALID"}}
        st, err = self._req("POST", "/price", bad)
        self.assertEqual(st, 400)
        self.assertIn("error", err)

        st, _ = self._req("GET", "/missing")
        self.assertEqual(st, 404)

    def test_handle_request_dispatcher(self):
        st, body = handle_request(self.eng, "GET", "/health")
        self.assertEqual(st, 200)
        self.assertTrue(body["fitted"])

        st, err = handle_request(self.eng, "POST", "/price", b"{bad json")
        self.assertEqual(st, 400)
        self.assertIn("error", err)

        st, err = handle_request(self.eng, "DELETE", "/health")
        self.assertEqual(st, 405)
