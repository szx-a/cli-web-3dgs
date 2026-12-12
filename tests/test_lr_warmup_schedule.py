"""单测用户方案 A1 的落地：`resolve_warmup` + `lr_at` 端点 + 默认值。

用户要求（RoDyGS 等验证）：**前 5%~10% 步数线性预热，其余余弦退火到峰值 1/10**。
这里钉住三件事：
1. `resolve_warmup` 在"绝对步数 / 比例 / 两者都给"下的取值；
2. `lr_at` 的解析端点（step 0、预热末、余弦中点、末步）—— 公式与用户给的等价；
3. 默认配置确实开启预热（`warmup_ratio=0.08`），且 30k/60k 分别得到 8% 步数。
"""
from __future__ import annotations

import math

import pytest

from gsflow.config import DEFAULTS, load
from gsflow.trainers.gsplat_trainer import lr_at, resolve_warmup


def test_resolve_warmup_prefers_the_larger() -> None:
    assert resolve_warmup(0, 0.0, 30000) == 0
    assert resolve_warmup(1000, 0.0, 30000) == 1000
    assert resolve_warmup(0, 0.08, 30000) == 2400          # 8% of 30k
    assert resolve_warmup(0, 0.08, 60000) == 4800          # 随 iterations 自动缩放
    assert resolve_warmup(500, 0.08, 30000) == 2400        # 比例更大 ⇒ 用比例
    assert resolve_warmup(5000, 0.08, 30000) == 5000       # 绝对值更大 ⇒ 用绝对


def test_resolve_warmup_is_clamped() -> None:
    # 不能把整段训练都当预热
    assert resolve_warmup(0, 2.0, 1000) == 999
    assert resolve_warmup(10 ** 9, 0.0, 1000) == 999


def test_lr_at_matches_the_requested_schedule() -> None:
    P, r, W, T = 1e-3, 0.1, 2400, 30000
    assert lr_at(0, P, r, W, T) == pytest.approx(P / W)          # 预热第一步
    assert lr_at(W - 1, P, r, W, T) == pytest.approx(P)           # 预热末到峰值
    assert lr_at(W, P, r, W, T) == pytest.approx(P)               # 预热结束仍峰值
    mid = lr_at(W + (T - W) // 2, P, r, W, T)
    assert (P * r + P) / 2 * 0.99 <= mid <= (P * r + P) / 2 * 1.01
    assert lr_at(T - 1, P, r, W, T) == pytest.approx(P * r, rel=1e-3)   # 退到 1/10
    # 全程单调不增（预热段单调增）
    vals = [lr_at(s, P, r, W, T) for s in (0, 10, W // 2, W, W + 5000, T - 1)]
    assert all(a <= b * 1.0001 for a, b in zip(vals[:3], vals[1:4]))    # 预热段非降
    assert vals[-1] < vals[3]                                          # 退火段下降


def test_warmup_enabled_by_default() -> None:
    tr = DEFAULTS["train"]
    assert float(tr["warmup_ratio"]) == pytest.approx(0.08)
    assert int(tr["warmup_iters"]) == 0, "绝对步数保持 0，由比例驱动"
    # 通过配置系统读出来的也必须是 0.08（config.toml 不能把它覆盖成 0）
    s = load({})
    assert float(s.get("train.warmup_ratio")) == pytest.approx(0.08)


def test_warmup_can_be_disabled_for_ab() -> None:
    s = load({"train.warmup_ratio": 0})
    assert float(s.get("train.warmup_ratio")) == 0
    assert resolve_warmup(int(s.get("train.warmup_iters")), 0.0, 30000) == 0
