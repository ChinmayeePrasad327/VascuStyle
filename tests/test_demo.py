import json
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
from vascustyle import demo  # noqa: E402


def test_demo_smoke_is_explicit_and_has_no_scores(capsys):
    demo.main(["--smoke", "--headless"])
    result = json.loads(capsys.readouterr().out)
    assert result["arm"] == "fixture"
    assert "scores" not in result and "gate" not in result
    assert {"Original", "Vessel estimate", "Grad-CAM · low", "Grad-CAM · high"} <= set(
        result["panels"]
    )
    if result["vascular_branch"] == "fixed gate":
        assert "Grad-CAM · vascular" in result["panels"]


def test_real_image_requires_checkpoint():
    with pytest.raises(SystemExit):
        demo.main(["--smoke", "--image", "private.png"])
    with pytest.raises(SystemExit):
        demo.main(["--headless", "--checkpoint", "model.pt"])
