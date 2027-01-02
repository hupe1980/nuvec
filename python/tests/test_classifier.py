"""`lm.SequenceClassifier` against Hugging Face's logits."""

from pathlib import Path

import numpy as np
import pytest

import nuvec as mx
from nuvec.lm import SequenceClassifier

FIXTURES = Path(__file__).parents[2] / "crates/nuvec-lm/tests/fixtures"


@pytest.mark.parametrize("name", ["bert_classifier", "deberta_classifier"])
def test_logits_take_what_a_tokenizer_gives(name: str) -> None:
    reference = {
        k: np.array(v) for k, v in mx.load(FIXTURES / name / "reference.safetensors").items()
    }
    expected = reference.pop("logits")
    model = SequenceClassifier(FIXTURES / name)
    logits = model.logits(**reference)
    assert logits.dtype == mx.float32
    np.testing.assert_allclose(np.array(logits), expected, atol=2e-5)
    assert len(model.labels) == expected.shape[1] and model.max_tokens == 64
    lists = model.logits([[5, 6, 7]], [[1, 1, 0]])
    np.testing.assert_array_equal(np.array(lists), np.array(model.logits([[5, 6]], [[1, 1]])))


def test_refusals_are_value_errors() -> None:
    model = SequenceClassifier(FIXTURES / "deberta_classifier")
    with pytest.raises(ValueError, match="row 0 begins with padding"):
        model.logits([[5, 6]], [[0, 1]])
    with pytest.raises(ValueError, match="unsupported architecture"):
        SequenceClassifier(FIXTURES / "qwen3_f32")
