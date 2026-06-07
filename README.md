# 动态模型组件库 (Dynamic Model Components)

将静态 PyTorch 模型中的标准网络层替换为**通道可动态选择**的 DS（Dynamic Selection）系列组件，支持在推理时动态调整网络宽度。

## 文件结构

```
Dynamic_update/
├── Model_to_Dynamic.py   # 转换入口：将静态模型递归替换为动态组件
├── My_dy_op.py           # 动态组件定义：所有 DS 系列层的实现
└── README.md
```

## Model_to_Dynamic.py — 模型转换工具

### 核心流程

```
静态模型 → 递归遍历叶子层 → 解析层配置 → 替换为 DS 组件 → 动态模型
```

### 主要函数

| 函数 | 说明 |
|------|------|
| `model_to_dynamic(root_model, now_model, ...)` | **主入口**，遍历并替换整个模型为动态版本 |
| `replace_model_component(...)` | 递归遍历模型子树，将叶子节点替换为 DS 组件 |
| `change_component(...)` | 通过字符串构造 + `exec()` 将单个层原位替换 |
| `Get_layer_setting(ori_layer, channel_in, channel_gate_num, ...)` | 解析层的字符串表示，生成 DS 版本构造代码 |
| `Get_channel_num(ori_layer, in_x)` | 从层字符串中提取输入通道数 |
| `Get_groups(ori_layer)` | 从层字符串中提取分组数 |
| `make_divisible(v, divisor)` | 通道对齐函数 |
| `set_ins_outs_static(model, ...)` | 将指定模块的输入/输出通道冻结为静态 |

### 基本用法

```python
from torchvision.models import resnet50
from Model_to_Dynamic import model_to_dynamic

model = resnet50(pretrained=False)
model = model_to_dynamic(root_model=model, now_model=model)
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `channel_gate_num` | `8` | 通道选择档位数，将原通道等分成 N 档 |
| `static_component_list` | `[]` | 静态层名列表，匹配的层不替换 |
| `zero_start` | `True` | 是否从 0 开始划分通道档位 |
| `none_skip_list` | `[]` | 跳过 zero_start 重置的模块名 |

### 通道档位计算

例如原卷积 `Conv2d(64, 128, 3)`，`channel_gate_num=4`，`zero_start=True`：
- in_channels 档位：`[0, 16, 32, 48, 64]`
- out_channels 档位：`[0, 32, 64, 96, 128]`

## My_dy_op.py — 动态组件定义

### 组件总览

#### 卷积类

| 组件 | 基类 | 说明 |
|------|------|------|
| `DSConv2d` | `nn.Conv2d` | 动态 2D 卷积 |
| `DSConv1d` | `nn.Conv1d` | 动态 1D 卷积 |
| `DSpwConv2d` | `DSConv2d` | 动态 Point-wise 2D 卷积 (1x1) |
| `DSdwConv2d` | `DSConv2d` | 动态 Depth-wise 2D 卷积 |
| `DSpwConv1d` | `DSConv1d` | 动态 Point-wise 1D 卷积 |
| `DSdwConv1d` | `DSConv1d` | 动态 Depth-wise 1D 卷积 |
| `DSConvTranspose2d` | `nn.ConvTranspose2d` | 动态 2D 反卷积 |
| `DSConvTranspose1d` | `nn.ConvTranspose1d` | 动态 1D 反卷积 |

#### 归一化类

| 组件 | 基类 | 说明 |
|------|------|------|
| `DSBatchNorm2d` | `nn.Module` | 动态 2D BN（用 ModuleList 维护各档位） |
| `DSBatchNorm1d` | `nn.Module` | 动态 1D BN |
| `DSLayerNorm` | `nn.LayerNorm` | 动态 LayerNorm |

#### 线性层

| 组件 | 基类 | 说明 |
|------|------|------|
| `DSLinear` | `nn.Linear` | 动态线性层 |
| `DSNonDynamicallyQuantizableLinear` | `DSLinear` | 非量化动态线性层 |

#### 池化类

| 组件 | 基类 | 说明 |
|------|------|------|
| `DSAdaptiveAvgPool2d` | `nn.AdaptiveAvgPool2d` | 动态 2D 自适应平均池化 |
| `DSAdaptiveAvgPool1d` | `nn.AdaptiveAvgPool1d` | 动态 1D 自适应平均池化 |
| `DSAvgPool2d` | `nn.AvgPool2d` | 动态 2D 平均池化 |
| `DSAvgPool1d` | `nn.AvgPool1d` | 动态 1D 平均池化 |
| `DSMaxPool2d` | `nn.MaxPool2d` | 动态 2D 最大池化 |
| `DSMaxPool1d` | `nn.MaxPool1d` | 动态 1D 最大池化 |
| `DSMaxUnpool2d` | `nn.MaxUnpool2d` | 动态 2D 最大反池化 |
| `DSMaxUnpool1d` | `nn.MaxUnpool1d` | 动态 1D 最大反池化 |

### 公共接口

```python
def apply_differentiable_gate_channel(x, channel_gate, channel_list, layer_type='conv')
```

根据 `channel_gate` 对输出通道做可微裁剪，未选中的通道置零。

### 组件通用属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `channel_choice` | `int` 或 `tuple(tensor, tensor)` | 当前通道选择索引（-1 表示未选择） |
| `in_channels_list` | `list[int]` | 输入通道数的可选列表 |
| `out_channels_list` | `list[int]` | 输出通道数的可选列表 |
| `in_chn_static` | `bool` | 输入通道是否静态（列表长度为 1 时自动设为 True） |
| `out_chn_static` | `bool` | 输出通道是否静态 |
| `running_inc` | `int` | 运行时实际输入通道数 |
| `running_outc` | `int` | 运行时实际输出通道数 |
| `my_mode` | `str` | `'largest'`（默认，取最大通道）或 `'dynamic'`（动态模式） |

### channel_choice 的两种模式

**整数索引模式**（`my_mode='largest'`，默认）：
```python
layer.channel_choice = 0  # 使用 in_channels_list[0], out_channels_list[0]
layer.channel_choice = 2  # 使用 in_channels_list[2], out_channels_list[2]
```

**One-hot 向量模式**（`my_mode='dynamic'`）：
```python
layer.channel_choice = (
    torch.tensor([[1, 0, 0, 0, 0]]).cuda(),  # one-hot 权重
    torch.tensor([[0]]).cuda()                # 索引
)
layer.my_mode = 'dynamic'
output = layer(x)
```

One-hot 模式下，通道数为 one-hot 向量与通道列表的加权和，从而实现**可微的通道选择**。

## 完整示例

```python
import torch
from torchvision.models import resnet50
from Model_to_Dynamic import model_to_dynamic

# 1. 加载模型
model = resnet50(pretrained=False)

# 2. 转换为动态模型
model = model_to_dynamic(root_model=model, now_model=model)

# 3. 正常前向传播（默认使用最大通道数）
x = torch.randn(1, 3, 224, 224)
out = model(x)

# 4. 手动选择通道档位（遍历所有块中的所有层）
for name, module in model.named_modules():
    if hasattr(module, 'channel_choice'):
        module.channel_choice = 2  # 使用第 2 档

out = model(x)
print(out.shape)
```

## 环境要求

- Python 3.6+
- PyTorch 1.0+
- NumPy

## 依赖

```python
from My_dy_op import *  # DS 系列组件定义
```

`My_dy_op.py` 需与 `Model_to_Dynamic.py` 在同一目录下或 Python 路径中。
