"""Regression tests for the public UI without private weights or training."""

from pathlib import Path
from types import SimpleNamespace

import inference
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("raw, expected", [(-1.0, 1), (2.5, 2), (3.5, 4), (4.91, 5), (7.0, 5)])
def test_rating_matches_notebook(monkeypatch, raw, expected):
    monkeypatch.setattr(inference, "sequence", lambda *a, **kw: (np.array([raw]), 3, 5))
    assert inference.rating("sample", (None, None, None)) == (expected, raw, 3, 5)


def test_unknown_review():
    pipeline = SimpleNamespace(
        named_steps={"comptage": SimpleNamespace(transform=lambda _: SimpleNamespace(nnz=0))}
    )
    with pytest.raises(ValueError, match="No recognized words"):
        inference.rating("!!!", (pipeline,))


def test_threshold_equality_is_negative(monkeypatch):
    scores = np.full(14, 0.5)
    monkeypatch.setattr(inference, "sequence", lambda *a, **kw: (scores, 1, 1))
    bundle = (None, None, np.linspace(0.1, 0.9, 14))
    assert not inference.classify("test", bundle, tuned=False)["Selected"].any()
    assert inference.classify("test", bundle, tuned=True)["Selected"].sum() == 7


def test_portfolio_without_model_files(monkeypatch):
    monkeypatch.setattr(inference, "MODELS", Path(__file__).parent / "absent-models")
    script = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(script), default_timeout=60).run()
    assert not app.exception
    app.segmented_control[0].set_value("Model comparison").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 31
    app.radio[0].set_value("PubMed").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 14
