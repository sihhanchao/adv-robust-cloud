"""Tests for service/cost.py (stdlib only): python tests/test_cost.py"""
import csv
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.cost import annotate_csv, breakeven_requests, usd_per_1k  # noqa: E402


def test_usd_per_1k():
    # $0.36/h at 1 req/s -> 3600 req/h -> $0.0001 per request -> $0.1 per 1,000
    assert math.isclose(usd_per_1k(0.36, 1.0), 0.1)
    # doubling throughput halves the cost
    assert math.isclose(usd_per_1k(0.36, 2.0), 0.05)


def test_breakeven():
    # training costs $1, defense adds $1 per 1,000 requests -> 1,000 requests
    assert math.isclose(breakeven_requests(1.0, 0.5, 1.5), 1000.0)
    assert math.isinf(breakeven_requests(1.0, 1.5, 1.5))


def test_annotate_csv():
    prices = {"usd_per_hour": {"e2-standard-2": 0.36}, "source": "test", "verified": True}
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "lt.csv", Path(d) / "lt_cost.csv"
        src.write_text("machine,model,throughput_rps\ne2-standard-2,baseline,1.0\n")
        assert annotate_csv(src, dst, prices) == 1
        row = next(csv.DictReader(open(dst)))
        assert math.isclose(float(row["usd_per_1k_requests"]), 0.1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
