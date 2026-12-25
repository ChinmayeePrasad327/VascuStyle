from types import SimpleNamespace
import pytest
from scripts.compare_arms import paired_delta


def test_paired_delta():
    rows = [
        SimpleNamespace(image_id=str(i), patient_id=str(i // 3), normalized_label=i % 3)
        for i in range(9)
    ]

    def predictions(shift):
        return [
            {
                "image": r.image_id,
                "prob": [int(x == (r.normalized_label + shift) % 3) for x in range(3)],
            }
            for r in rows
        ]

    assert paired_delta(rows, predictions(1), predictions(0), 200, 1)["ci95"] == [1, 1]
    with pytest.raises(ValueError):
        paired_delta(rows, predictions(0), predictions(1)[::-1], 200, 1)
