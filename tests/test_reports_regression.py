"""Os relatórios salvos em artifacts/reports/ devem ser reproduzíveis a partir das
probabilidades e limiares gravados junto deles. Qualquer mudança nas métricas,
na calibração ou no bootstrap faz estes testes falharem."""

import io
import json

import numpy as np
import pytest

from hatespeech.config import REPORT_DIR
from hatespeech.evaluate import aggregate_metrics, bootstrap_ci, per_class_report

MAIN_PARTITION = "bb51364da9b1"


def _saved_runs() -> list[str]:
    if not (REPORT_DIR / "test_true.npy").exists():
        return []
    runs = []
    for path in sorted(REPORT_DIR.glob("thresholds_*.json")):
        run = path.stem[len("thresholds_"):]
        meta = json.loads(path.read_text(encoding="utf-8"))
        complete = all(
            (REPORT_DIR / name).exists()
            for name in (f"test_probs_{run}.npy", f"{run}_agregado.json",
                         f"{run}_por_categoria.csv", f"{run}_ic_bootstrap.csv")
        )
        # Execuções avaliadas em outra partição não podem usar o test_true.npy da principal.
        if complete and meta.get("test_hash") == MAIN_PARTITION:
            runs.append(run)
    return runs


def _as_csv(frame) -> str:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


@pytest.mark.parametrize("run", _saved_runs())
def test_saved_reports_are_reproducible(run):
    y_true = np.load(REPORT_DIR / "test_true.npy")
    probs = np.load(REPORT_DIR / f"test_probs_{run}.npy")
    meta = json.loads((REPORT_DIR / f"thresholds_{run}.json").read_text(encoding="utf-8"))
    thresholds = np.array(meta["thresholds"])

    expected_per_class = (REPORT_DIR / f"{run}_por_categoria.csv").read_text(encoding="utf-8")
    expected_ci = (REPORT_DIR / f"{run}_ic_bootstrap.csv").read_text(encoding="utf-8")
    expected_aggregate = json.loads(
        (REPORT_DIR / f"{run}_agregado.json").read_text(encoding="utf-8")
    )

    assert _as_csv(per_class_report(y_true, probs, thresholds)) == expected_per_class
    assert _as_csv(bootstrap_ci(y_true, probs, thresholds)) == expected_ci
    for key, value in aggregate_metrics(y_true, probs, thresholds).items():
        assert expected_aggregate[key] == value, key
