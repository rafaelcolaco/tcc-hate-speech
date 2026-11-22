import numpy as np
import pandas as pd

from hatespeech.config import LABELS
from hatespeech.data import (
    binarize,
    compute_pos_weight,
    normalize_text,
    split_hash,
    stratified_split,
)


def test_normalize_text_removes_platform_noise_only():
    text = "RT @fulano Olha isso https://t.co/abc  ÓTIMO!!! 😂"
    assert normalize_text(text) == "Olha isso ÓTIMO!!! 😂"


def test_normalize_text_can_keep_mentions():
    assert normalize_text("oi @fulano", remove_mentions=False) == "oi @fulano"
    assert normalize_text("oi @fulano") == "oi"


def test_normalize_text_handles_missing_values():
    assert normalize_text(float("nan")) == ""
    assert normalize_text(None) == ""


def test_binarize_applies_threshold_to_annotator_counts():
    df = pd.DataFrame({"text": list("abc"), **{label: [0, 1, 2] for label in LABELS}})
    assert binarize(df, 1)["racism"].tolist() == [0, 1, 1]
    assert binarize(df, 2)["racism"].tolist() == [0, 0, 1]
    assert df["racism"].tolist() == [0, 1, 2]  # o original não é alterado


def test_compute_pos_weight_modes():
    df = pd.DataFrame({label: [1] * 10 + [0] * 90 for label in LABELS})  # peso natural 9
    np.testing.assert_allclose(compute_pos_weight(df, "none"), 1.0)
    np.testing.assert_allclose(compute_pos_weight(df, "sqrt"), 3.0)
    np.testing.assert_allclose(compute_pos_weight(df, "capped", cap=5.0), 5.0)
    np.testing.assert_allclose(compute_pos_weight(df, "capped", cap=50.0), 9.0)
    assert compute_pos_weight(df).dtype == np.float32


def test_split_hash_depends_on_order_and_content():
    forward = pd.DataFrame({"text": ["x", "y"]})
    backward = pd.DataFrame({"text": ["y", "x"]})
    assert split_hash(forward) != split_hash(backward)
    assert split_hash(forward) == split_hash(forward.copy())
    assert len(split_hash(forward)) == 12


def test_stratified_split_is_disjoint_reproducible_and_stratified():
    rng = np.random.default_rng(0)
    n = 500
    prevalence = [0.05, 0.4, 0.3, 0.06, 0.1, 0.08]
    df = pd.DataFrame({
        "text": [f"texto {i}" for i in range(n)],
        **{label: (rng.random(n) < p).astype(int)
           for label, p in zip(LABELS, prevalence, strict=True)},
    })

    train, val, test = stratified_split(df, val_size=0.1, test_size=0.1, seed=1)

    assert len(train) + len(val) + len(test) == n
    assert abs(len(test) - 50) <= 5 and abs(len(val) - 50) <= 5
    texts = [set(part["text"]) for part in (train, val, test)]
    assert texts[0].isdisjoint(texts[1]) and texts[0].isdisjoint(texts[2])
    assert texts[1].isdisjoint(texts[2])
    for label in LABELS:
        assert abs(test[label].mean() - df[label].mean()) < 0.1

    _, _, again = stratified_split(df, val_size=0.1, test_size=0.1, seed=1)
    pd.testing.assert_frame_equal(test, again)
