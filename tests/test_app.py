"""Streamlit AppTest smoke tests (ARTIFICIAL fixtures only)."""

import pytest
from streamlit.testing.v1 import AppTest

from src.data import load_csv

TIMEOUT = 120


def go(at, page):
    at.radio(key="page").set_value(page).run(timeout=TIMEOUT)
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("TV_OUTPUT_DIR", str(tmp_path / "outputs"))
    at = AppTest.from_file("../app.py", default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def test_pages_block_until_prerequisites(app):
    for page in ["Overview", "Dataset", "Preprocessing", "Train model", "Evaluation", "Classify record", "Reports"]:
        go(app, page)
    # Without data every later page shows guidance instead of results
    assert any("train the model first" in i.value.lower() for i in app.info)


def test_full_workflow_and_invalidation(app, artificial_csv):
    app.session_state["ds"] = load_csv(artificial_csv)
    go(app, "Dataset")
    next(sb for sb in app.selectbox if sb.label.startswith("Target column")).set_value("violation_type").run()
    assert not app.session_state["target_confirmed"]  # choosing is not confirming
    app.number_input[0].set_value(2500).run()
    next(b for b in app.button if b.label == "Confirm target and settings").click().run()
    assert app.session_state["target_confirmed"]
    next(b for b in app.button if b.label.startswith("Next: Preprocessing")).click().run()
    assert app.session_state["page"] == "Preprocessing"

    go(app, "Preprocessing")
    next(b for b in app.button if b.label.startswith("Run cleaning")).click().run(timeout=TIMEOUT)
    assert not app.exception
    assert app.session_state["prepared"] is not None

    go(app, "Train model")
    next(b for b in app.button if b.label.startswith("Train Random Forest")).click().run(timeout=TIMEOUT)
    assert not app.exception
    assert app.session_state["result"] is not None

    go(app, "Evaluation")
    assert len(app.metric) >= 4
    go(app, "Classify record")
    app.button[0].click().run(timeout=TIMEOUT)  # form submit
    assert any("Predicted violation category" in s.value for s in app.success)
    go(app, "Reports")

    # Changing settings must clear the old model and results
    go(app, "Dataset")
    app.number_input[0].set_value(2600).run()
    next(b for b in app.button if b.label == "Confirm target and settings").click().run()
    assert app.session_state["result"] is None
    assert app.session_state["prepared"] is None


def test_quick_start_runs_everything(monkeypatch, tmp_path, artificial_csv):
    monkeypatch.setenv("TV_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("TV_INCLUDED_CSV", str(artificial_csv))
    at = AppTest.from_file("../app.py", default_timeout=TIMEOUT)
    at.run()
    next(b for b in at.button if b.label == "Run the full analysis").click().run(timeout=TIMEOUT)
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["result"] is not None
    assert at.session_state["page"] == "Evaluation"
    assert len(at.metric) >= 4
