# 复现实验

从项目根目录执行，所有附加输出在 review-stage，下载缓存在 data 下。原发布版的代码、权重、论文、统计方案和原始结果不变。只做分数重放时可直接使用已保存的 rgb.npz，跳过下载与推理。补实验的实际运行环境为 Windows，Python 3.10.11、NumPy 2.2.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2、Matplotlib 3.10.9。彩色推理另用 Python 3.9.25、PyTorch 2.8.0+cpu、torchvision 0.23.0、NumPy 2.0.2。

## 分数重放

```powershell
python review-stage/replay.py validation
python review-stage/replay.py test
python review-stage/severity.py
python review-stage/mechanism.py
python review-stage/verify.py
python review-stage/uncertainty.py
python review-stage/plot.py
```

validation 在验证流上等权选择配置并生成 choices.json，test 读取该文件。原灰度视图分配用 0，重分配用 1 至 3。重放用固定抽样种子，重跑会覆盖同名的补充实验结果。绘图用 Microsoft YaHei 字体。verify.py 比较原实现与新实现的阈值、前缀因果性、已有六类策略共 11520 条流的覆盖率、选择性错误与局部偏差，并检查新增表的行数和计数恒等式。uncertainty.py 复算机制表并核对逐列一致。

## 像素审计与彩色推理

```powershell
python review-stage/fetch_idx.py
python review-stage/overlap.py
python review-stage/check_archive.py --split test --cache data/idx --out review-stage/pixels_test.json
python review-stage/check_archive.py --split val --cache data/idx --out review-stage/pixels_val.json
python review-stage/check_archive.py --split tables --out review-stage/audit_tables.json
python review-stage/fetch_rgb.py
python review-stage/rgb.py
```

check_archive.py 为 Python 3.10 补齐原审计使用的 file_digest 接口。灰度审计调用原测试，比较归档分区、像素和抽样前向计算，全量重算掩码。重放时省略 --cache 可跳过像素检查。彩色推理先读两个来源的原始图，分别按 CHW 字节检查重复，保留第一份。公开权重仅加载张量，用 torchvision 的 BasicBlock 构造 3×3 层组。输入除以 255 后以均值 (0.4914,0.4822,0.4465) 和标准差 (0.2023,0.1994,0.2010) 标准化。两来源用不同编号空间，归档 id 的行号 0 对应 CIFAR-10，1 对应 CIFAR-10.1。下载地址在 fetch_rgb.py 中，若 urllib 连接失败可用系统 curl -fL 从相同地址下载至 data/rgb 下同名文件。图像和权重不包含在审稿报告里。

## 数据字段

所有 CSV 取 0 至 1 的比率或有符号差，正文转百分数或百分点。B 是分段，I 是混排。gap 是各块实际接纳比例与目标的平均绝对偏差，cov 是总接纳比例，risk 是接纳中的错误比例，matched 为离线同配额重排后错误率。flip 是同一顺序对中接纳指示改变的比例，abs_volume 是两布局吞吐差的绝对值。wrong 在 reference、scale、ablation、natural 中是 B 减 I 的每次到达错误接纳差。mechanism_raw 的 wrong 是单一布局的错误接纳率，mechanism 的 delta 是相对全流打散的差。realloc 从该差额中减去全体预测错误率乘以接纳率差。BB、II、cross、excess 定义见修订方案，intact 仅用于彩色完整区块重排。空白表示未计算。盲窗长控制使用同组四个顺序中的另一对，不能按部署方法理解。

[探索计划](PROTOCOL.md) · [机制计划](MECHANISM_PLAN.md)

## 第二架构复核

用含 torchvision 的环境执行 `python review-stage/rgb.py --mobile`，再在分析环境依次执行 `python review-stage/transfer.py` 和 `python review-stage/verify_transfer.py`。已提供 mobile.npz 时可跳过推理。MobileNetV2 宽度乘数 0.5，第一层和第二个倒残差单元的深度卷积步幅改为 1，与[公开 CIFAR 实现](https://github.com/chenyaofo/pytorch-cifar-models/blob/master/pytorch_cifar_models/mobilenetv2.py)一致。严格加载全模型参数，使用评估模式。同样本 ID 和标签逐项核对。transfer.py 复用原控制器并对新实现的每个阈值执行一致性检查。


