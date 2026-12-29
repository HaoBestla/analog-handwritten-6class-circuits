# 代码生成的 6 类模拟手写体电路（MLP / CNN / 残差）——附自建 Spot-6 数据集

> **数据集说明：本仓库的 `data/spot6_data.npz` 是本项目自己生成的合成数据集 Spot-6，不是 MNIST，也不是公开数据集。生成脚本、随机种子和类别定义见 `data/`。**

这是三个 **4×4 输入、6 类输出** 的模拟电路：

- **MLP**：`16 → 4 (ReLU) → 6`
- **CNN**：`4×4 → 2 个卷积核 → 3×3×2 → ReLU → 2×2 最大池化 → 8 → 全连接 6`
- **残差网络**：`16 → 4 ReLU → 6`，并有一条 **16 → 6 跳过隐藏层** 的跳连  
  即 `z = W_skip·x + W2·ReLU(W1·x + b1) + b2`

输入是 4×4 像素（16 个值），输出是 6 个类别分数，取最大值作为判决。  
6 个类别是：左上、左下、右上、右下、中心、环形。

> **注意**：这是早期 4×4、6 类的实验电路，不是 28×28、10 类的 MNIST 最终版本。

## 文件

| 文件 | 内容 | 元件数 |
|---|---|---:|
| `circuits/mlp_16x4x6.qsch` | MLP，QSPICE 原理图 | 26 V + 42 E + 201 R + 14 D |
| `circuits/mlp_16x4x6.cir` | MLP 配套网表 | — |
| `circuits/cnn_4x4x6.qsch` | CNN，QSPICE 原理图 | 18 V + 88 E + 296 R + 32 D |
| `circuits/cnn_4x4x6.cir` | CNN 配套网表 | — |
| `circuits/residual_16x4x6.qsch` | 残差网络，QSPICE 原理图 | 26 V + 30 E + 392 R + 8 D |
| `circuits/residual_16x4x6.cir` | 残差网络配套网表（ngspice，含 `.control`） | — |
| `circuits/residual_16x4x6_qspice.cir` | 同图的 QSPICE 网表（QUX 自动生成） | — |
| `data/spot6_data.npz` | 6 类 4×4 数据集 | — |
| `data/spot6_gen.py` | Spot-6 数据集的自建生成脚本（随机种子 20260101） | — |
| `VALIDATION.txt` | 元件计数与验证记录 | — |
| `MANIFEST.sha256` | 文件校验值 | — |

### 关于 B 源

**本仓库的三个电路都没有 `B` 源。**

`B` 源是任意表达式的行为级电压源。如果神经网络层之间用 `B` 源“算完再塞给下一层”，那只是把数字计算伪装成电路，不能算真正的模拟连接。

这里用的是真正的电路元件：

- `V`：电源 / 输入电压
- `R`：权重（欧姆定律）
- `E`：受控源，用来做 TIA（电流→电压）、ReLU、比例缩放
- `D`：二极管，用来做精密整流 / 最大值

各层之间通过实际导线和节点连接；`cir` 里按节点名连接，`qsch` 里按几何接触连接。

最早的 `net221` 版本中间用了 `B` 源，**没有包含在本仓库里**。`cnn_full.qsch` 的旧版本也没有选，选的是 `cnn_full_opt.qsch`。

## 已知验证结果

以下都是之前的实验记录，不是同一个测试集上的统一比较：

| 电路 | 验证 |
|---|---|
| MLP | 24/24 个样本，QSPICE 数值验收通过 |
| CNN | 60/60（6 类 × 10 个样本，QSPICE） |
| 残差 | 900/900（ngspice 批量）；QSPICE 的 qsch 连线与单样本数值也验证过 |

## 怎么打开

### QSPICE

1. 用 QSPICE 打开 `circuits/*.qsch`。
2. 直接运行；或命令行：

```bat
D:\QSPICE\QUX.exe -Netlist circuits\mlp_16x4x6.qsch
D:\QSPICE\QSPICE64.exe -b circuits\mlp_16x4x6.cir
```

`cir` 是对应的 SPICE 网表；`qsch` 是 QSPICE 的图形版本。两者来自同一组权重和拓扑，但**不是自动互相转换的**。  
注意：残差的 `residual_16x4x6.cir` 是 ngspice 版（文件末尾有 `.control`）；QSPICE 请用 `residual_16x4x6.qsch`，或 QSPICE 网表 `residual_16x4x6_qspice.cir`。
`residual_16x4x6_qspice.cir` 末行的 `.lib D:\QSPICE\Diode.txt` 是这台电脑的 QSPICE 库路径；换电脑时若找不到文件，请改成本机 QSPICE 的 `Diode.txt` 路径。

### ngspice

MLP / CNN 的 `cir` 是 QSPICE 网表；残差的 `residual_16x4x6.cir` 是 ngspice 版（有 `.control`），`residual_16x4x6_qspice.cir` 才是它的 QSPICE 网表版本。不要让 QSPICE 直接读带 `.control` 的 ngspice 网表；ngspice 运行 QSPICE 网表前也请检查 `.lib` 和模型路径。

### 数据集（自建合成数据集 Spot-6）

`data/spot6_data.npz` 是 **本项目自建的 6 类 4×4 数据集**，不是 MNIST，也不是从公开数据集裁剪或下采样得到的。它由 `data/spot6_gen.py` 用 6 类二维高斯斑（角类、中心类、环形）生成，并加入幅度/方差抖动和噪声；随机种子为 `20260101`。

- 训练集：3600 张，每类 600 张
- 测试集：900 张，每类 150 张
- 形状：`X (N, 4, 4)`，`y` 为 0~5
- 类别：0 左上、1 左下、2 右上、3 右下、4 中心、5 环形
- 详细说明和复现命令见 `data/README.md`

```python
import numpy as np
d = np.load("data/spot6_data.npz")
print(d.files)
# X_train, y_train, X_test, y_test
# X: (N, 4, 4)，y: 0~5
```

电路里的输入电压是某一个样本的值，已经编进网表。换样本需要重新生成对应的 `V` 源数值。

## 来源对应

| 本仓库文件 | 原文件 |
|---|---|
| `circuits/mlp_16x4x6.qsch` | `01_最终电路/spot6_2layer_full.qsch` |
| `circuits/mlp_16x4x6.cir` | `D:\科研\work\pnn\spot6\_2l_ref.cir` |
| `circuits/cnn_4x4x6.qsch` | `01_最终电路/cnn_full_opt.qsch` |
| `circuits/cnn_4x4x6.cir` | `D:\科研\work\pnn\spot6\_cnn2.cir` |
| `circuits/residual_16x4x6.qsch` | `01_最终电路/residual6.qsch` |
| `circuits/residual_16x4x6.cir` | `01_最终电路/residual6.cir` |
| `circuits/residual_16x4x6_qspice.cir` | `03_其他实验电路/pnn/spice/qsch_course/out/residual6_q.cir` |
| `data/spot6_data.npz` | `D:\科研\work\pnn\spot6\spot6_data.npz`（自建合成数据） |
| `data/spot6_gen.py` | `D:\科研\work\pnn\spot6\spot6_gen.py`（自建生成器） |

生成脚本还在原工作区，例如：

- MLP：`D:\科研\work\pnn\spot6\gen_2l_qsch.py`
- CNN：`D:\科研\work\pnn\spot6\gen_cnn_qsch_opt.py`
- 残差：`D:\科研\work\pnn\残差网络\residual6_engine.py`

这些脚本里有本机绝对路径和实验数据依赖。本仓库先只收三个最终电路，避免把 256 个调试文件和 QSPICE 示例一起带进来。

## 上传到 GitHub

在 GitHub 新建空仓库后，在 `GitHub_上传` 目录执行：

```bat
git init
git add .
git commit -m "Add code-generated MLP, CNN and residual analog circuits"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

GitHub 不要求项目“必须复杂”。小项目、教学项目、课程作业都可以公开；只要不包含别人的私密内容、密钥或没有授权的代码即可。建议仓库描述写明：**“Code-generated 4×4 6-class analog circuits (MLP, CNN, residual) with a self-built synthetic Spot-6 dataset; not the 28×28 10-class final result.”**

## License

MIT，见 `LICENSE`。
