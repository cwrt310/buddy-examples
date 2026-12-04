# FastDepth 与五处 Resize

此目录提供 FastDepth 单目深度估计的未剪枝 PyTorch 模型和 CPU 数值参考，可供后续 Buckyball 编译与芯片设计使用。输入是一张 224 × 224 RGB 图像，输出为同分辨率的单通道深度张量。

## 运行

在装有配套 PyTorch、torchvision 的 Python 环境中，从本目录运行：

```bash
python check_resize.py
```

脚本用固定种子 0 初始化作者的 `MobileNetSkipAdd` 和合成输入，将模型的普通前向输出与逐节点执行结果比较。五处 Resize 的每一项都必须与两轴逐元素复制相等。配套的 CMake 目标为 `fastdepth-verify`。如有与此未剪枝结构完全匹配的训练参数，可用 `--weights path/to/state_dict.pt` 严格加载。默认随机参数用于检验算子行为。评估深度预测精度需要匹配的训练权重与数据。

| 解码级 | 输入通道 | 输入空间尺寸 → 输出空间尺寸 |
|---|---:|---|
| 1 | 512 | 7 × 7 → 14 × 14 |
| 2 | 256 | 14 × 14 → 28 × 28 |
| 3 | 128 | 28 × 28 → 56 × 56 |
| 4 | 64 | 56 × 56 → 112 × 112 |
| 5 | 32 | 112 × 112 → 224 × 224 |

这五级都采用 FP32 NCHW、两倍最近邻插值。每个输出位置读取 `input[n,c,y//2,x//2]`。实际执行在 CPU 上；当前主线上的 MLIR 映射、硬件正确性和性能需要独立验证。

## 来源

`upstream/` 中的模型定义、MobileNet 实现及 MIT 许可证来自 Diana Wofk 等人的 FastDepth，固定提交 `e68492011609c9bfb7de6d402da5d1d201d95bd9`。作者另提供训练模型与剪枝变体，各变体的参数形状可不同。[固定版源码](https://github.com/dwofk/fast-depth/tree/e68492011609c9bfb7de6d402da5d1d201d95bd9) · [作者训练权重说明](https://github.com/dwofk/fast-depth#trained-models)
