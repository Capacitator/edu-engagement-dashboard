import pandas as pd
import pytest

from edu_dashboard.generate_data import generate
from edu_dashboard.metrics import (ab_compare, session_summary, two_proportion_ztest,
                                   weekly_retention)
from edu_dashboard.app import create_app


@pytest.fixture(scope="module")
def df():
    return generate(n_learners=1500, seed=7)


def test_generator_is_deterministic():
    a = generate(50, seed=1)
    b = generate(50, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_summary_counts(df):
    s = session_summary(df)
    assert s["sessions"] == len(df)
    assert s["learners"] <= 1500
    assert 0 < s["accuracy"] < 1


def test_retention_week0_is_full_and_bounded(df):
    r = weekly_retention(df)
    assert r.loc[r.week == 0, "retention"].iloc[0] == pytest.approx(1.0)
    assert r["retention"].between(0, 1).all()


def test_retention_hand_computed():
    d = pd.DataFrame({
        "session_id": [1, 2, 3, 4], "learner_id": [1, 1, 2, 2], "variant": ["A", "A", "B", "B"],
        "signup_week_start": pd.to_datetime(["2025-01-06"] * 4),
        "session_start": pd.to_datetime(["2025-01-07", "2025-01-14", "2025-01-08", "2025-01-21"]),
        "duration_min": [10] * 4, "problems_attempted": [5] * 4, "problems_correct": [3] * 4})
    r = weekly_retention(d, max_week=1).set_index("week")
    assert r.loc[0, "retention"] == 1.0
    assert r.loc[1, "retention"] == 0.5  # learner 1 returned in week 1, learner 2 did not


def test_ztest_known_value():
    z, p = two_proportion_ztest(50, 100, 50, 100)
    assert z == 0 and p == pytest.approx(1.0)
    z, p = two_proportion_ztest(30, 100, 60, 100)
    assert z > 0 and p < 0.001


def test_ab_recovers_built_in_lift(df):
    ab = ab_compare(df)
    assert ab["session_minutes"]["diff"] > 0
    assert ab["session_minutes"]["p_value"] < 0.05


def test_api_endpoints(tmp_path, df):
    f = tmp_path / "s.csv"
    df.to_csv(f, index=False)
    c = create_app(str(f)).test_client()
    assert c.get("/api/summary").json["sessions"] == len(df)
    assert len(c.get("/api/retention").json) > 0
    assert "session_minutes" in c.get("/api/ab").json
    assert b"synthetic" in c.get("/").data.lower()
