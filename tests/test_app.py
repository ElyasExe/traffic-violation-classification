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
    assert any("Train the model first" in i.value or "No successful run" in i.value for i in app.info)


def test_full_workflow_and_invalidation(app, artificial_csv):
    app.session_state["ds"] = load_csv(artificial_csv)
    go(app, "Dataset")
    next(sb for sb in app.selectbox if sb.label.startswith("Target column")).set_value("violation_type").run()
    next(c for c in app.checkbox if c.label.startswith("I confirm")).check().run()
    app.number_input[0].set_value(2500).run()
    next(b for b in app.button if b.label == "Save target and settings").click().run()
    assert app.session_state["target_confirmed"]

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
    next(b for b in app.button if b.label == "Save target and settings").click().run()
    assert app.session_state["result"] is None
    assert app.session_state["prepared"] is None
