import csv
import json
import numpy as np
from PIL import Image
import pytest
import yaml
from scripts.review_study import create_review
from vascustyle.study import RGB, read_study, digest, sample


def test_review_and_input_integrity(tmp_path):
    config = yaml.safe_load(open("configs/data.yaml", encoding="utf8"))
    config["data_root"] = "."
    config["datasets"] = {RGB: dict(config["datasets"][RGB], index="index.csv")}
    cfg = {
        key: str(tmp_path / name)
        for key, name in dict(
            data_config="config.yaml",
            manifest="manifest.csv",
            report="report.json",
            approval="review.json",
        ).items()
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    rng = np.random.default_rng(42)
    with (tmp_path / "index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "patient_id", "image_path", "original_label"])
        for i in range(20):
            for j, label in enumerate(["Normal", "Pre-Plus", "Plus"]):
                name = f"{i}_{j}.png"
                Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)).save(
                    tmp_path / name
                )
                w.writerow([name, i, name, label])
    create_review(cfg)
    with pytest.raises(ValueError, match="Review"):
        read_study(cfg, {RGB})
    review = tmp_path / "review.json"
    receipt = json.loads(review.read_text())
    for key in list(receipt):
        if receipt[key] is False:
            receipt[key] = True
    review.write_text(json.dumps(receipt))
    review.write_text(json.dumps(dict(receipt, cloud_authorized=False)))
    with pytest.raises(ValueError, match="Cloud"):
        read_study(dict(cfg, cloud=True), {RGB})
    review.write_text(json.dumps(receipt))
    root, data, rows = read_study(cfg, {RGB})
    assert len(rows) == 60
    if __import__("importlib.util").util.find_spec("torchvision"):
        batch = sample(root, data, rows[0])
        assert batch["high"].shape == (3, 448, 448)
        train = next(r for r in rows if r.split == "train")
        test = next(r for r in rows if r.split == "test")
        assert (sample(root, data, train, 42)["low"] == sample(root, data, train, 42)["low"]).all()
        with pytest.raises(ValueError, match="original classification"):
            sample(root, data, test, 42)
    manifest = tmp_path / "manifest.csv"
    with manifest.open(newline="") as f:
        contents = list(csv.reader(f))
    idx = contents[0].index("split")
    contents[1][idx] = "test" if contents[1][idx] == "train" else "train"
    with manifest.open("w", newline="") as f:
        csv.writer(f).writerows(contents)
    with pytest.raises(ValueError, match="Stale"):
        read_study(cfg, {RGB})
    receipt["manifest"] = digest(manifest)
    review.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Patient leakage"):
        read_study(cfg, {RGB})
