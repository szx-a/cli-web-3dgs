"""锁定「导出检查点选择」：默认末步，`export.checkpoint=best` 才按训练期 PSNR 挑。

背景（2026-12-12 实测）：训练期 PSNR 判别力很弱，`best_ply` 挑出来的模型在留出集上
可能比末步差 4~10 dB（solid-v3 31.05 vs 35.38；q5e4 24.52 vs 34.88）。
这个测试防止有人把默认改回 `best`，也保证 `best` 分支仍可用（复现历史行为）。
"""
from __future__ import annotations

import json

from gsflow.config import DEFAULTS
from gsflow.stages.export import ExportStage


def _make_job(root, best_step: int = 8000, last_step: int = 30000):
    base = root / "04_train" / "point_cloud"
    for step in (best_step, last_step):
        d = base / f"iteration_{step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "point_cloud.ply").write_bytes(b"ply\n")
    metrics = {
        "best_step": best_step,
        "best_ply": str(base / f"iteration_{best_step}" / "point_cloud.ply"),
        "psnr_curve": [{"step": best_step, "psnr": 20.1}, {"step": last_step, "psnr": 19.7}],
    }
    (root / "04_train" / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    return base


def test_default_policy_is_final(workdir) -> None:
    assert DEFAULTS["export"]["checkpoint"] == "final", "默认必须导出末步"
    base = _make_job(workdir)
    got = ExportStage._find_ply(workdir, policy="final")
    assert got is not None and got.parent.name == "iteration_30000", f"应选末步，实际 {got}"


def test_best_policy_still_available(workdir) -> None:
    _make_job(workdir)
    got = ExportStage._find_ply(workdir, policy="best")
    assert got is not None and got.parent.name == "iteration_8000", f"应选 best，实际 {got}"


def test_policy_defaults_to_final_when_omitted(workdir) -> None:
    _make_job(workdir, best_step=5000, last_step=20000)
    got = ExportStage._find_ply(workdir)      # 不传 policy
    assert got is not None and got.parent.name == "iteration_20000"


def test_final_policy_handles_missing_metrics(workdir) -> None:
    """没有 metrics.json 时也必须能导出（取末步）。"""
    base = workdir / "04_train" / "point_cloud"
    for step in (1000, 20000):
        d = base / f"iteration_{step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "point_cloud.ply").write_bytes(b"ply\n")
    got = ExportStage._find_ply(workdir, policy="final")
    assert got is not None and got.parent.name == "iteration_20000"
