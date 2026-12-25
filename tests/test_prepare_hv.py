"""Exercise the official layout with tiny generated images only."""

import runpy
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

hv = runpy.run_path(str(Path(__file__).parents[1] / "scripts/prepare_hv.py"))


def test_hv_fails_closed_on_changed_archive(tmp_path):
    base = tmp_path / "raw/hvdropdb"
    base.mkdir(parents=True)
    (base / f"{hv['NAME']}.zip").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unverified"):
        hv["prepare"](tmp_path)
    assert not (base / "index.csv").exists()


def test_hv_pairs_by_device_and_preserves_source(tmp_path):
    png = BytesIO()
    Image.new("RGB", (3, 2), "gray").save(png, format="PNG")
    prefix = f"{hv['NAME']}/HVDROPDB-BV/"
    with ZipFile(BytesIO(), "w") as z:
        for device in ("Neo", "RetCam"):
            for kind in ("images", "masks"):
                for i in range(1, 51):
                    z.writestr(f"{prefix}{device}_Vessels_{kind}/{i}.png", png.getvalue())
        z.writestr("../escape", b"unsafe")
        rows, inventory = hv["_collect"](z, tmp_path)
        assert len({row["image_id"] for row in rows}) == 100
        assert all(not row["patient_id"] for row in rows)
        assert not any(r["strict_black_white"] for r in inventory)
        assert (tmp_path / "Neo-1-mask.png").read_bytes() == png.getvalue()
        assert not (tmp_path.parent / "escape").exists()
        z.writestr(prefix + "unrecognized.png", png.getvalue())
        with pytest.raises(ValueError, match="Unexpected"):
            hv["_collect"](z, tmp_path)
