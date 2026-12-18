"""Flask app: JSON API plus a small HTML dashboard."""
import os

from flask import Flask, jsonify, render_template_string

from .metrics import ab_compare, load_sessions, session_summary, weekly_retention

PAGE = """<!doctype html><title>Edu engagement dashboard (synthetic data)</title>
<style>body{font-family:system-ui;max-width:760px;margin:2em auto;padding:0 1em}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}
.note{background:#fff3cd;padding:8px 12px;border-radius:4px}</style>
<h1>Learner engagement dashboard</h1>
<p class="note">All data is synthetic, produced by generate_data.py. It is not real learner data.</p>
<h2>Summary</h2><table>{% for k,v in s.items() %}<tr><th>{{k}}</th><td>{{ '%.3f'|format(v) if v is float else v }}</td></tr>{% endfor %}</table>
<h2>Weekly retention (weeks since signup)</h2>
<table><tr><th>week</th><th>eligible</th><th>retained</th><th>retention</th></tr>
{% for r in ret %}<tr><td>{{r.week}}</td><td>{{r.eligible_learners}}</td><td>{{r.retained}}</td><td>{{'%.1f'|format(r.retention*100)}}%</td></tr>{% endfor %}</table>
<h2>A/B: variant B vs A</h2>
<p>Session minutes per learner: A {{'%.2f'|format(ab.session_minutes.mean_A)}}, B {{'%.2f'|format(ab.session_minutes.mean_B)}}
(Welch t-test p = {{'%.4f'|format(ab.session_minutes.p_value)}}).</p>
<p>Week-{{ab.retention.week}} retention: A {{'%.1f'|format(ab.retention.rate_A*100)}}%, B {{'%.1f'|format(ab.retention.rate_B*100)}}%
(z-test p = {{'%.4f'|format(ab.retention.p_value)}}).</p>
"""


def create_app(csv_path=None):
    csv_path = csv_path or os.environ.get("SESSIONS_CSV", "data/sessions.csv")
    df = load_sessions(csv_path)
    app = Flask(__name__)

    @app.get("/api/summary")
    def summary():
        return jsonify(session_summary(df))

    @app.get("/api/retention")
    def retention():
        return jsonify(weekly_retention(df).to_dict(orient="records"))

    @app.get("/api/ab")
    def ab():
        return jsonify(ab_compare(df))

    @app.get("/")
    def index():
        ret = weekly_retention(df).to_dict(orient="records")
        return render_template_string(PAGE, s=session_summary(df),
                                      ret=[type("R", (), r) for r in ret], ab=_Obj(ab_compare(df)))

    return app


class _Obj(dict):
    """Dict with attribute access for Jinja."""
    def __getattr__(self, k):
        v = self[k]
        return _Obj(v) if isinstance(v, dict) else v


if __name__ == "__main__":
    create_app().run(port=5000)
