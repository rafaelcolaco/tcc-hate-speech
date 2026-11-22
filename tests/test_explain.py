import numpy as np

from hatespeech.explain import merge_subwords, normalize_for_display


def test_merge_subwords_groups_by_trailing_space():
    tokens = ["Ele ", "é ", "ridí", "cul", "o ", "!"]
    values = np.array([[1, 0], [2, 0], [1, 1], [1, 1], [1, 1], [5, 5]], dtype=float)
    words, merged = merge_subwords(tokens, values)
    assert words == ["Ele ", "é ", "ridículo ", "!"]
    assert merged.tolist() == [[1, 0], [2, 0], [3, 3], [5, 5]]


def test_merge_subwords_handles_single_vector_of_values():
    words, merged = merge_subwords(["a", "b ", "c"], [1.0, 2.0, 3.0])
    assert words == ["ab ", "c"]
    assert merged.tolist() == [3.0, 3.0]


def test_normalize_for_display_scales_to_unit_range_keeping_sign():
    assert normalize_for_display([2, -4, 1]) == [0.5, -1.0, 0.25]
    assert normalize_for_display([0, 0]) == [0.0, 0.0]
