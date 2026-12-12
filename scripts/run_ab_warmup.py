"""顺序跑三个 A/B 对照（30k 步、官方预设）：

  1) img5-nowarm —— warmup_ratio=0（基线，无预热）
  2) img5-warm   —— warmup_ratio=0.08（用户方案 A1）
  3) img5-q5e4   —— warmup 0.08 + lr_quats=5e-4（用户方案 A2）

写成脚本而不是一长串命令行：PowerShell 里嵌套引号反复把 `$` / `\n` 吃掉，
上一次就是这么坏的。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(r"F:\3dgs-and-ai")
CMD = ROOT / "scripts" / "gsflow.cmd"

COMMON = [
    "--stages", "train,export", "--force", "train,export",
    "--preset", "official",
    "--set", "train.iterations=30000",
    "--set", "train.cap_max=600000",
    "--set", "train.lpips_every=2",
    "--set", "export.formats=splat,viewer_html",
    "--set", "export.mesh_texture=false",
]

ARMS = [
    ("img5-nowarm", ["--set", "train.warmup_ratio=0"]),
    ("img5-warm", ["--set", "train.warmup_ratio=0.08"]),
    ("img5-q5e4", ["--set", "train.warmup_ratio=0.08", "--set", "train.lr_quats=5e-4"]),
]

for job, extra in ARMS:
    args = ["cmd.exe", "/c", str(CMD), "run", "--job-id", job, *COMMON, *extra]
    print(f"\n=== 开始 {job}  {' '.join(extra)}", flush=True)
    r = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = [ln for ln in (r.stdout or "").splitlines() if any(
        k in ln for k in ("训练完成", "PSNR", "failed", "错误", "ERROR"))]
    print(f"  exit={r.returncode}")
    for ln in tail[-4:]:
        print("   ", ln[:160])
    if r.returncode != 0:
        print("  stderr:", (r.stderr or "")[-400:])

print("\n=== 全部完成 ===")
