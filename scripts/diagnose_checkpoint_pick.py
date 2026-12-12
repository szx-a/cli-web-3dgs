"""诊断：为什么 q5e4 导出的是 iteration_8000，而它在留出集上明显更差？

扫描该作业若干检查点（8k/12k/20k/30k）的：不透明度中位、尺度中位、留出集 LPIPS/PSNR。
若 8k 只是"欠训练"，曲线应单调改善；若 8k 是**保存格式不一致**导致的异常，
会看到"同类模型但渲染崩坏"的特征（例如 op/scale 分布与其他检查点差一个 sigmoid/exp）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\3dgs-and-ai")
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gsflow.gsdata.colmap_io import read_model  # noqa: E402
from gsflow.gsdata.shio import read_gaussians_full, render_view  # noqa: E402
from gsflow.paths import apply_runtime_env  # noqa: E402
from gsflow.trainers.perceptual import get_lpips  # noqa: E402

apply_runtime_env()

JOB = sys.argv[1] if len(sys.argv) > 1 else "img5-q5e4"
STEPS = [8000, 12000, 20000, 30000]
EVAL_DATA = ROOT / "workspace" / "img5-quality4" / "04_train" / "data"
jd = ROOT / "workspace" / JOB

sp = EVAL_DATA / "sparse"
rec = read_model(sp / "0" if (sp / "0" / "cameras.bin").exists() else sp)
imgs = sorted(rec.images, key=lambda im: im.name)
picks = np.linspace(0, len(imgs) - 1, 8).astype(int).tolist()
fn = get_lpips("cuda", input_size=224)

print(f"  {JOB}\uff1a\u626b\u63cf\u68c0\u67e5\u70b9")
print("  | step | n | op p50 | scale p50 | LPIPS | PSNR(m) |")
print("  |---|---|---|---|---|---|")
for step in STEPS:
    ply = jd / "04_train" / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
    if not ply.exists():
        print(f"  | {step} | \u7f3a\u5931 |")
        continue
    g = read_gaussians_full(ply)
    op = np.asarray(g["opacity"], np.float64).reshape(-1)
    if op.max() > 1.5:
        op = 1.0 / (1.0 + np.exp(-op))
    sc = np.asarray(g["scales"], np.float64).reshape(-1, 3)
    vals, psnrs = [], []
    for k in picks:
        im = imgs[k]
        cam = rec.cameras[im.camera_id]
        R, c = im.cam_to_world()
        R = np.asarray(R, float)
        c = np.asarray(c, float)
        w2c = np.eye(4)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ c
        K = np.asarray(cam.intrinsics(), float)
        col, _ = render_view(g, w2c, K, cam.width, cam.height)
        col_t = torch.as_tensor(np.asarray(
            col.detach().cpu() if hasattr(col, "detach") else col)[..., :3],
            dtype=torch.float32, device="cuda").clamp(0, 1)
        with Image.open(EVAL_DATA / "images" / im.name) as gi:
            gt = torch.as_tensor(np.asarray(gi.convert("RGB"), dtype=np.float32) / 255.0,
                                 device="cuda")
        if gt.shape[:2] != col_t.shape[:2]:
            continue
        with torch.no_grad():
            vals.append(float(fn(col_t, gt)))
        mp = EVAL_DATA / "masks" / (im.name.split(".")[0] + ".png")
        if mp.exists():
            m = np.asarray(Image.open(mp).convert("L")) > 127
            if m.shape == gt.shape[:2] and m.any():
                ca = col_t.detach().cpu().numpy().astype(np.float64)
                ga = gt.detach().cpu().numpy().astype(np.float64)
                psnrs.append(10 * np.log10(1.0 / max(float(((ca - ga) ** 2)[m].mean()), 1e-10)))
    print(f"  | {step} | {len(op):,} | {np.median(op):.3f} | {np.median(sc.max(1)):.4f} | "
          f"{np.mean(vals):.4f} | {np.mean(psnrs):.2f} |")
