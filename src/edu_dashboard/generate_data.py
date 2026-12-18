"""Generate a SYNTHETIC learner-session event log.

No real learner or company data is used. Everything here comes from a seeded
random number generator, so the output is reproducible.

Each learner is randomly assigned to tutor-feature variant "A" (control) or
"B" (treatment). Variant B is given a small built-in lift in session length and
weekly return probability. That lift is an assumption of the simulator, not a
finding about any real product; the analysis code is expected to *recover* it.
"""
import argparse

import numpy as np
import pandas as pd

N_WEEKS = 8
START = pd.Timestamp("2025-01-06")  # a Monday


def generate(n_learners=2000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for lid in range(1, n_learners + 1):
        variant = "A" if rng.random() < 0.5 else "B"
        signup_week = int(rng.integers(0, 4))  # staggered signup cohorts
        base_minutes = rng.lognormal(mean=2.5, sigma=0.4)  # learner-level pace
        p_return = 0.62 if variant == "A" else 0.68
        lift = 1.0 if variant == "A" else 1.08
        active = True
        for week in range(signup_week, N_WEEKS):
            if week > signup_week:
                if active:
                    active = rng.random() < p_return
                else:
                    # once a learner lapses they come back only rarely
                    active = rng.random() < 0.05
            if not active:
                continue
            for _ in range(int(rng.integers(1, 5))):
                day = int(rng.integers(0, 7))
                start = START + pd.Timedelta(weeks=week, days=day, hours=int(rng.integers(8, 22)),
                                             minutes=int(rng.integers(0, 60)))
                dur = max(1.0, rng.normal(base_minutes * lift, 4))
                attempted = max(1, int(dur * rng.uniform(0.4, 0.9)))
                correct = int(rng.binomial(attempted, 0.65))
                rows.append((lid, variant, START + pd.Timedelta(weeks=signup_week), start,
                             round(dur, 2), attempted, correct))
    df = pd.DataFrame(rows, columns=["learner_id", "variant", "signup_week_start", "session_start",
                                     "duration_min", "problems_attempted", "problems_correct"])
    df.insert(0, "session_id", range(1, len(df) + 1))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/sessions.csv")
    ap.add_argument("--learners", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = generate(a.learners, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} sessions for {a.learners} learners to {a.out}")


if __name__ == "__main__":
    main()
