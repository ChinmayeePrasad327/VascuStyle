"""Fixed VascuSynth Group 1 projection check for the phantom U-Net only."""

import argparse
import base64
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from .phantom import KIND, reload_model
from .study import digest
from .vascular import topology_metrics

SHA = "65729de99b63847042065d3db277251c13ad53899c6493d8f9d47305333c1ec6"


def project(archive, i):
    name = f"testVascuSynth{i}_101_101_101_uchar"
    stem = f"Group1/data{i}/{name}"
    fields = dict(
        line.strip().split(" = ", 1)
        for line in archive.read(stem + ".mhd").decode().splitlines()
        if line.strip()
    )
    if (fields.get("ElementType"), fields.get("DimSize"), fields.get("ElementDataFile")) != (
        "MET_UCHAR",
        "101 101 101",
        name + ".raw",
    ):
        raise ValueError("Unexpected MetaImage header")
    volume = np.frombuffer(archive.read(stem + ".raw"), np.uint8).reshape(101, 101, 101)
    projection = np.pad(volume.max(axis=0), (29, 30))
    y, x = np.mgrid[-1:1:160j, -1:1:160j]
    r2 = x * x + y * y
    valid = r2 < 0.96**2
    rng = np.random.default_rng(i)
    shade = 1 - 0.3 * r2 + cv2.resize(rng.normal(0, 0.05, (7, 7)), (160, 160))
    contrast = cv2.GaussianBlur(np.sqrt(projection / 255.0), (5, 5), 0.7)
    rgb = shade[..., None] * [0.8, 0.43, 0.24] - contrast[..., None] * [0.25, 0.25, 0.11]
    rgb += rng.normal(0, 0.02, rgb.shape)
    return (rgb.clip(0, 1) * valid[..., None]).astype("float32"), projection > 20, valid


def panel(rgb, target, pred):
    colors = np.array([[0, 0, 0], [251, 169, 54], [216, 86, 165], [74, 218, 183]], np.uint8)
    overlay = colors[target.astype(int) + 2 * pred]
    images = [
        (rgb * 255).astype(np.uint8),
        *(np.repeat(mask[..., None], 3, axis=2).astype(np.uint8) * 255 for mask in (target, pred)),
        overlay,
    ]
    ok, buf = cv2.imencode(".png", np.concatenate(images, axis=1)[..., ::-1])
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(buf).decode()


@torch.inference_mode()
def check(folder, source):
    summary = json.loads((folder / "summary.json").read_text())
    checkpoint = folder / "best.pt"
    if (
        digest(source) != SHA
        or digest(checkpoint) != summary["checkpoint_sha256"]
        or summary["kind"] != KIND
    ):
        raise ValueError("Source or checkpoint mismatch")
    model, cfg = reload_model(checkpoint)
    if cfg != summary["config"] or cfg["threshold"] != 0.5:
        raise ValueError("Unexpected evaluation settings")
    rows, panels = [], []
    with ZipFile(source) as archive:
        for i in range(1, 13):
            rgb, target, valid = project(archive, i)
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
            pred = (model(x)[0, 0].sigmoid().numpy() >= 0.5) & valid
            row = topology_metrics(pred, target, valid)
            rows.append(row)
            panels.append(
                f'<section hidden><img alt="Volume {i}" src="data:image/png;base64,{panel(rgb, target, pred)}"><p>Dice {row["dice"]:.3f} · clDice {row["cldice"]:.3f}</p></section>'
            )
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result = dict(
        synthetic=True,
        archive_sha256=SHA,
        checkpoint_sha256=digest(checkpoint),
        volumes=rows,
        mean=mean,
    )
    (folder / "vascusynth.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    opts = "".join(f"<option>Volume {i}</option>" for i in range(1, 13))
    html = f"""<!doctype html><meta charset=utf-8><title>Simulated trees</title>
<style>body{{background:#102031;color:#eef5ff;font:18px system-ui;margin:6% auto;width:90%;max-width:1080px}}img{{width:100%}}select{{font:inherit;padding:.3em}}a{{color:turquoise}}div{{display:flex;justify-content:space-around;margin:2em 0 .5em}}</style>
<h1>Simulated tree segmentation</h1>Private engineering check · No patients or diagnostic labels
<p>U-Net on 12 VascuSynth projections · Mean Dice {mean["dice"]:.3f} · Mean clDice {mean["cldice"]:.3f}</p>
<select aria-label="Choose volume">{opts}</select><div><b>Rendering</b><b>Proxy mask</b><b>Prediction</b><b>Overlap</b></div>
{"".join(panels)}
<p>Green = matched · Orange = missed · Pink = extra</p>
<p>Both rendering and proxy derive from the same maximum projection. The proxy threshold of 20 is our choice. Crossings can merge in projection.</p>
<small>Adapted from <a href="https://vascusynth.cs.sfu.ca/Data.html">VascuSynth Group 1</a>, SFU.
Jassi &amp; Hamarneh, VascuSynth: Vascular Tree Synthesis Software (2011).
Hamarneh &amp; Jassi, VascuSynth: Simulating Vascular Trees for Generating Volumetric Image data with Ground Truth Segmentation and Tree Analysis (2010).
<a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</a></small>
<script>const menu=document.querySelector('select');
menu.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==menu.selectedIndex);
menu.onchange()</script>"""
    (folder / "vascusynth.html").write_text(html, encoding="utf8")
    print("Synthetic projection check", mean)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="pilot02")
    args = p.parse_args()
    if not args.run.isalnum():
        p.error("Invalid run name")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check(Path("experiments/phantom") / args.run, Path("data/raw/vascusynth/Group1.zip"))
