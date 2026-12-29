# -*- coding: utf-8 -*-
"""
第 1 题：自定义灰度图像数据集「光斑位置 6 类」（Spot-6）
=====================================================
4x4 = 16 个像素 -> 16 路电压，喂给模拟电路。

6 个类别（都是"某个位置暗"的灰度分布）：
  0 左上斑      高斯斑中心在 (0.5, 0.5)
  1 左下斑      高斯斑中心在 (0.5, 3.5)
  2 右上斑      高斯斑中心在 (3.5, 0.5)
  3 右下斑      高斯斑中心在 (3.5, 3.5)
  4 中心斑      高斯斑中心在 (2.0, 2.0)，σ 较大（"中间黑、向四周渐白"）
  5 环形      第 4 类的反相（"中间白、四周黑"，环形）

为什么要这样设计：
  - 4 个角类考的是"空间位置分辨"（权重必须按位置分配）
  - 中心 vs 环形考的是"正负对比"（必须能区分亮暗，而不是只看总亮度）
  - 用连续的 σ 抖动 + 噪声，让网络不能靠"死记硬背"某一个模板

输出：
  spot6_data.npz    X_train(4x4) X_test y_train y_test
  figs/spot6_samples.png  各类样张
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_NPZ = os.path.join(HERE, "spot6_data.npz")
FIG = os.path.join(HERE, "figs", "spot6_samples.png")
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)

N = 4                      # 4x4
CLASSES = ["左上斑", "左下斑", "右上斑", "右下斑", "中心斑", "环形"]
CENTERS = [(0.5, 0.5), (0.5, 3.5), (3.5, 0.5), (3.5, 3.5), (2.0, 2.0), (2.0, 2.0)]

rng = np.random.default_rng(20260101)


def gauss_spot(cx, cy, sigma, amp):
    """在 4x4 网格上生成一个二维高斯斑（像素中心在 i+0.5）。"""
    yy, xx = np.mgrid[0:N, 0:N].astype(float) + 0.5
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return amp * np.exp(-d2 / (2.0 * sigma ** 2))


def make_one(cls, rng):
    cx, cy = CENTERS[cls]
    # 角类用较小 σ（斑点集中），中心类用较大 σ（铺开）
    if cls < 4:
        sigma = rng.uniform(0.62, 1.05)
    else:
        sigma = rng.uniform(0.90, 1.45)
    amp = rng.uniform(0.80, 1.00)
    img = gauss_spot(cx, cy, sigma, amp)
    if cls == 5:                       # 环形 = 1 - 高斯
        img = 1.0 - img
    # 每个像素都有轻微位置/强度抖动，避免 16 个值总是同几个数
    img = img * rng.uniform(0.92, 1.08, size=(N, N))
    img = img + rng.uniform(-0.035, 0.035, size=(N, N))
    return np.clip(img, 0.0, 1.0)


def build(n_per_class):
    X, y = [], []
    for c in range(6):
        for _ in range(n_per_class):
            X.append(make_one(c, rng))
            y.append(c)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


if __name__ == "__main__":
    Xtr, ytr = build(600)
    Xte, yte = build(150)
    np.savez_compressed(OUT_NPZ, X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte)
    print(f"train {Xtr.shape}  test {Xte.shape}  -> {OUT_NPZ}")

    # 画 6 类样张
    fig, axes = plt.subplots(2, 6, figsize=(13.6, 5.2), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.10, hspace=0.06)
    for c in range(6):
        for r in range(2):
            ax = axes[r, c]
            img = make_one(c, rng)
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(CLASSES[c], fontsize=11.5, pad=7)
            for i in range(N):
                for j in range(N):
                    v = img[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6,
                            color=("white" if v > 0.62 else "#333333"))
    fig.text(0.5, 0.925,
             "Spot-6 数据集：6 类灰度图像（4×4，格内数字 = 像素灰度；乘 100 mV 就是输入电压）",
             ha="center", fontsize=13.5)
    fig.savefig(FIG, facecolor="white")
    print("fig ->", FIG)

    # 顺便报告一下"总亮度"能不能区分（说明为什么角类之间必须看位置）
    for c in range(6):
        s = Xtr[ytr == c].sum(axis=(1, 2))
        print(f"  类{c} {CLASSES[c]}  总亮度均值 {s.mean():.2f} ± {s.std():.2f}")
