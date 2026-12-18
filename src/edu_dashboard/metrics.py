"""Engagement and retention metrics computed from a session-level DataFrame."""
import numpy as np
import pandas as pd
from scipy import stats

REQUIRED = ["session_id", "learner_id", "variant", "signup_week_start", "session_start",
            "duration_min", "problems_attempted", "problems_correct"]


def load_sessions(path):
    df = pd.read_csv(path, parse_dates=["signup_week_start", "session_start"])
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df


def add_week_index(df):
    """Weeks since the learner's signup week (0 = signup week)."""
    out = df.copy()
    out["week_idx"] = ((out["session_start"] - out["signup_week_start"]).dt.days // 7).astype(int)
    return out


def weekly_retention(df, max_week=6):
    """Share of learners with >=1 session in week k after signup week.

    Learners whose signup cohort has not yet reached week k in the data window
    are excluded from that week's denominator, so late cohorts do not drag
    later weeks down artificially.
    """
    d = add_week_index(df)
    last = d["session_start"].max()
    learners = d.groupby("learner_id")["signup_week_start"].first()
    active = d.groupby(["learner_id", "week_idx"]).size().reset_index()[["learner_id", "week_idx"]]
    rows = []
    for k in range(max_week + 1):
        eligible = learners[learners + pd.Timedelta(weeks=k + 1) <= last + pd.Timedelta(days=1)]
        if len(eligible) == 0:
            continue
        retained = active[(active.week_idx == k) & active.learner_id.isin(eligible.index)].learner_id.nunique()
        rows.append({"week": k, "eligible_learners": int(len(eligible)),
                     "retained": int(retained), "retention": retained / len(eligible)})
    return pd.DataFrame(rows)


def session_summary(df):
    return {
        "sessions": int(len(df)),
        "learners": int(df["learner_id"].nunique()),
        "avg_session_min": float(df["duration_min"].mean()),
        "median_session_min": float(df["duration_min"].median()),
        "sessions_per_learner": float(len(df) / df["learner_id"].nunique()),
        "accuracy": float(df["problems_correct"].sum() / df["problems_attempted"].sum()),
    }


def two_proportion_ztest(x1, n1, x2, n2):
    """Two-sided pooled z-test for a difference in proportions."""
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se if se > 0 else 0.0
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def ab_compare(df, retention_week=3):
    """Compare variant B against A.

    - Session length: Welch t-test on per-learner mean session minutes
      (learner is the unit of analysis, since sessions of one learner are not independent).
    - Retention: two-proportion z-test on 'active in week `retention_week`'.
    """
    per_learner = df.groupby(["learner_id", "variant"])["duration_min"].mean().reset_index()
    a = per_learner[per_learner.variant == "A"]["duration_min"]
    b = per_learner[per_learner.variant == "B"]["duration_min"]
    t, p_t = stats.ttest_ind(b, a, equal_var=False)

    d = add_week_index(df)
    last = d["session_start"].max()
    first = d.groupby("learner_id").agg(variant=("variant", "first"), signup=("signup_week_start", "first"))
    first = first[first.signup + pd.Timedelta(weeks=retention_week + 1) <= last + pd.Timedelta(days=1)]
    act = set(d[d.week_idx == retention_week].learner_id)
    first["retained"] = first.index.isin(act)
    ga, gb = first[first.variant == "A"], first[first.variant == "B"]
    z, p_z = two_proportion_ztest(int(ga.retained.sum()), len(ga), int(gb.retained.sum()), len(gb))
    return {
        "session_minutes": {"mean_A": float(a.mean()), "mean_B": float(b.mean()),
                            "n_A": int(len(a)), "n_B": int(len(b)),
                            "diff": float(b.mean() - a.mean()), "t": float(t), "p_value": float(p_t)},
        "retention": {"week": retention_week,
                      "rate_A": float(ga.retained.mean()), "rate_B": float(gb.retained.mean()),
                      "n_A": int(len(ga)), "n_B": int(len(gb)),
                      "diff": float(gb.retained.mean() - ga.retained.mean()), "z": z, "p_value": p_z},
    }
