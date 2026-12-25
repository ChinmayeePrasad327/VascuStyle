"""Local research viewer. No image upload, predictions ledger or checkpoint export."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from .data.preprocessing import normalize, preprocess
from .experiment import build, estimate
from .rgb import native_cam, spatial_cam

CLASSES = ("Normal", "Pre-Plus", "Plus")
WARNING = "Research only • Uncalibrated model output • No clinical use"
FIXTURE = "Synthetic fixture • Random weights • No predictions"


def fixture():
    """A nonclinical geometry pattern for exercising crop and restoration."""
    im = Image.new("RGB", (180, 130))
    draw = ImageDraw.Draw(im)
    draw.ellipse((18, 7, 162, 123), fill="#bd684d")
    for angle in range(0, 360, 45):
        direction = np.deg2rad(angle)
        endpoint = (90 + int(57 * np.cos(direction)), 65 + int(46 * np.sin(direction)))
        draw.line([(90, 65), endpoint], fill="#913734", width=3)
    return im


def load(checkpoint=None):
    if checkpoint is None:
        return build("fusion", tiny=True).eval(), "fixture"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arm = state["arm"]
    if arm not in {"dual", "fusion"} or state.get("tiny") or state.get("synthetic"):
        raise ValueError("Expected a real dual or fusion checkpoint")
    models = build(arm)
    models.load_state_dict(state["model"], strict=True)
    models.export_preprocessing = state.get("preprocessing")
    return models.eval(), arm


def _view(path, size, settings, kind):
    image, fov, geo = preprocess(path, size, **settings)
    tensor = torch.from_numpy(normalize(image, kind))[None]
    mask = torch.from_numpy(np.asarray(fov) > 0)[None, None].float()
    return tensor, mask, fov, geo


@torch.enable_grad()
def predict(models, arm, path, settings):
    """One CPU case. Attribute the selected fused logit with gate held fixed."""
    smoke = arm == "fixture"
    models.eval()
    size = 64 if smoke else 224
    low, field, low_fov, low_geo = _view(path, size, settings, "classification")
    high, _, high_fov, high_geo = _view(path, 2 * size, settings, "classification")
    with Image.open(path) as image:
        original = image.convert("RGB")
    views = {"Original": original}
    report = {
        "notice": FIXTURE if smoke else WARNING,
        "arm": arm,
        "vascular_branch": "unavailable",
        "constant_maps": [],
    }
    logits, h, features, _ = models["rgb"]._views(
        low.requires_grad_(), high.requires_grad_(), field
    )
    geometry = {"low": (low_fov, low_geo), "high": (high_fov, high_geo)}
    if arm in {"fusion", "fixture"}:
        image, mask, fov, geo = _view(path, 64 if smoke else 512, settings, "segmentation")
        with torch.no_grad():
            prob, q = estimate(models, {"image": image, "image_fov": mask})
            r = models["reliability"](q)
            if prob.isfinite().all():
                views["Vessel estimate"] = native_cam(prob, fov, geo).convert("RGB")

        def capture(module, args, out):
            features["vascular"] = out

        handle = models["fusion"].encoder.register_forward_hook(capture)
        try:
            logits = models["fusion"](logits, h, prob.requires_grad_(), r)
        finally:
            handle.remove()
        used = "vascular" in features
        report["vascular_branch"] = "fixed gate" if used else "RGB fallback"
        if not smoke:
            report["gate"] = r.item() if used else 0.0
        geometry["vascular"] = (fov, geo)
    if not logits.isfinite().all():
        raise ValueError("Non-finite logits")
    target = logits.argmax(1).item()
    if not smoke:
        report["scores"] = dict(zip(CLASSES, logits[0].detach().softmax(0).tolist(), strict=True))
        report["attribution_class"] = CLASSES[target]
    gradients = torch.autograd.grad(logits[0, target], tuple(features.values()))
    for (name, activation), grad in zip(features.items(), gradients, strict=True):
        fov, geo = geometry[name]
        support = torch.from_numpy(np.asarray(fov) > 0)[None, None]
        cam = spatial_cam(activation, grad, support, (geo.size, geo.size))
        if not cam.isfinite().all():
            raise ValueError("Invalid Grad-CAM")
        heat = native_cam(cam, fov, geo)
        if not grad.any() or heat.getextrema()[0] == heat.getextrema()[1]:
            report["constant_maps"].append(name)
        tint = Image.new("RGB", original.size, "#ffdb42")
        views[f"Grad-CAM · {name}"] = Image.composite(
            tint, original, heat.point(lambda v: int(v * 0.75))
        )
    report["panels"] = list(views)
    return report, views


def viewer(models, arm, path, settings):
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk()
    root.title("VascuStyle-ROP  |  Research viewer")
    root.configure(bg="#102236")
    tk.Label(
        root,
        text=FIXTURE if arm == "fixture" else WARNING,
        font=("Segoe UI", 13, "bold"),
        bg="#102236",
        fg="#95efe4",
        pady=12,
    ).pack()
    bar = tk.Frame(root, bg="#102236")
    bar.pack()
    note = tk.StringVar(value="Choose a local image to begin")
    tk.Label(root, textvariable=note, bg="#102236", fg="#ffffff", pady=10, wraplength=820).pack()
    gallery = tk.Frame(root, bg="#102236")
    gallery.pack(padx=12, pady=8)

    def show(filename):
        if not filename:
            return
        for panel in gallery.winfo_children():
            panel.destroy()
        note.set("Processing locally…")
        root.update_idletasks()
        try:
            summary, views = predict(models, arm, Path(filename), settings)
            scores = summary.get("scores", {})
            lines = ["   ".join(f"{k} {v:.1%}" for k, v in scores.items())]
            status = summary["vascular_branch"]
            if scores:
                status += "   •   Grad-CAM target: " + summary["attribution_class"]
            if "gate" in summary:
                status += f"   •   Gate {summary['gate']:.3f}"
            lines.append(status)
            if summary["constant_maps"]:
                lines.append("Uninformative maps: " + ", ".join(summary["constant_maps"]))
            note.set("\n".join(lines))
            for i, (caption, picture) in enumerate(views.items()):
                picture.thumbnail((260, 205), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(picture)
                panel = tk.Label(
                    gallery,
                    text=caption,
                    image=photo,
                    compound="top",
                    bg="#1b344d",
                    fg="#ecf6ff",
                    padx=6,
                    pady=8,
                )
                panel.photo = photo
                panel.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="nsew")
        except (OSError, ValueError, RuntimeError) as exc:
            note.set("Image not processed")
            messagebox.showerror("Inference error", str(exc))

    if arm != "fixture":
        tk.Button(
            bar, text="Open local image", command=lambda: show(filedialog.askopenfilename())
        ).pack()
    if path:
        root.after(50, lambda: show(path))
    root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args(argv)
    if args.smoke and args.image:
        parser.error("Random fixture models must not process user images")
    if args.headless and not args.smoke and not args.image:
        parser.error("Provide --image for headless checkpoint inference")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    settings = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf8"))["preprocessing"]
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    models, arm = load(args.checkpoint)
    if getattr(models, "export_preprocessing", None) is not None:
        settings = models.export_preprocessing
    with TemporaryDirectory() as temp:
        path = args.image
        if args.smoke:
            path = Path(temp) / "fixture.png"
            fixture().save(path)
        if args.headless:
            report, _ = predict(models, arm, path, settings)
            print(json.dumps(report, allow_nan=False))
        else:
            viewer(models, arm, path, settings)


if __name__ == "__main__":
    main()
