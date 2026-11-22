import pytest

from hatespeech.config import MODEL_DIR, RUNS_DIR, Config, label_index, label_key, slugify


def test_slugify_matches_report_prefixes():
    assert slugify("TF-IDF + SVM") == "tf-idf_svm"
    assert slugify("TF-IDF + LogReg") == "tf-idf_logreg"
    assert slugify("BiLSTM") == "bilstm"
    assert slugify("bertimbau_multi-label") == "bertimbau_multi-label"


def test_label_lookup_accepts_key_or_portuguese_name():
    assert label_index("racism") == label_index("Racismo") == 3
    assert label_index("lgbtfobia") == 0
    assert label_key("LGBTfobia") == "homophobia"
    with pytest.raises(ValueError):
        label_index("ódio")


def test_from_args_parses_booleans_and_keeps_defaults():
    cfg = Config.from_args(["--soft-labels", "true", "--fp16", "false", "--seed", "7"])
    assert cfg.soft_labels is True
    assert cfg.fp16 is False
    assert cfg.seed == 7
    assert cfg.split_seed == 42
    assert cfg.run_name == Config().run_name


def test_model_dir_isolates_secondary_runs():
    assert Config().model_dir() == MODEL_DIR
    assert Config(run_name="bertimbau_seed7").model_dir() == RUNS_DIR / "bertimbau_seed7"
    assert Config(run_name="ablacao_soft", promote=True).model_dir() == MODEL_DIR


def test_from_dict_round_trips_and_ignores_extra_keys():
    original = Config(seed=3, lr=1e-5)
    restored = Config.from_dict(original.to_dict() | {"test_hash": "abc", "best_epoch": 2})
    assert restored == original
