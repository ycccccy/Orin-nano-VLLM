# 🦙 llama.cpp 边缘部署指南

> 在 NVIDIA Jetson Orin Nano 上部署大语言模型与视觉模型

***

## 📋 项目简介

本项目演示如何在边缘计算设备（Jetson Orin Nano）上部署 llama.cpp，实现：

- ⚡ **GPU 加速推理** - 利用 CUDA 加速模型推理
- 🌐 **HTTP API 服务** - 提供 OpenAI 兼容的 REST API
- 🖼️ **视觉理解能力** - 支持图片问答和多模态对话
- 📱 **端侧部署** - 不依赖云端，本地运行大模型

### 🧪 测试模型

本指南基于 **Jetson Orin Nano** 进行测试，验证通过的模型如下：

| 模型类型     | 模型名称                          | 量化版本     | 生成速度          | 状态    |
| -------- | ----------------------------- | -------- | ------------- | ----- |
| 🗣️ 文本模型 | DeepSeek-R1-Distill-Qwen-7B   | Q4\_K\_M | \~2.2 token/s | ✅ 已测试 |
| 🗣️ 文本模型 | DeepSeek-R1-Distill-Qwen-1.5B | Q4\_K\_M | \~20 token/s  | ✅ 已测试 |
| 🖼️ 视觉模型 | Qwen3-VL-2B-Instruct          | Q4\_K\_M | \~11 token/s  | ✅ 已测试 |

> **⚠️ 注意**：
>
> - Nano 加载模型速度较慢，首次加载需等待数分钟\~数十分钟

***

## 1. 硬件配置

## 1.1 嵌入式设备

| 项目  | 配置                       |
| --- | ------------------------ |
| 设备  | Jetson Orin Nano         |
| CPU | 6核 Cortex-A78AE @ 1.7GHz |
| 内存  | 共享 8G                    |
| 算力  | 1024核心 40TOPS            |

### 1.2 系统环境

| 项目      | 配置           |
| ------- | ------------ |
| 操作系统    | Ubuntu 20.04 |
| CUDA    | 12.1         |
| JetPack | 5.1          |

***

## 2. 环境准备

### 2.1 下载镜像

从 NVIDIA 官网下载 JetPack 镜像：

🔗 [JetPack SDK 5.1.3](https://developer.nvidia.com/embedded/jetpack-sdk-513)

***

## 3. 任务实施

### 3.1 安装编译工具

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git curl -y
```

<br />

<br />

###### 3.2 克隆代码

```bash
git clone https://github.com/ggml-org/llama.cpp.git
```

### 3.3 🛠️ 构建项目

> 源代码包含了模型架构的核心实现（如 Transformer 层、注意力机制、KV Cache 等）

**构建 C/C++ 项目的标准流程：**

1. 先生成构建文件（如在 build 目录下生成项目所需的编译脚本）
2. 然后根据之前生成的构建文件，才实际编译源代码

```bash
cd llama.cpp

cd ~/llama/llama.cpp
/usr/local/bin/cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CUDA=ON \
  -DCUDA_HOST_COMPILER=/usr/bin/c++ \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

**cmake 参数解释：**

| 参数                           | 说明               |
| ---------------------------- | ---------------- |
| `-B build`                   | 指定构建目录           |
| `-DCMAKE_BUILD_TYPE=Release` | Release 模式（优化编译） |
| `-DBUILD_SHARED_LIBS=OFF`    | 静态库（减少依赖）        |
| `-DGGML_CUDA=ON`             | 启用 CUDA 加速       |

**构建输出示例：**

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7451 MiB):
  Device 0: Orin, compute capability 8.7, VMM: yes, VRAM: 7451 MiB
```

**内存问题处理：**

| 问题         | 原因          | 解决方案              |
| ---------- | ----------- | ----------------- |
| 显存不足       | 模型需求 > 可用显存 | 减少 --ctx-size     |
| context 缩减 | 自动调整        | 从 262144 降到 12288 |

**BUILD\_SHARED\_LIBS 选项说明：**

| 场景      | 推荐设置                          | 原因           |
| ------- | ----------------------------- | ------------ |
| 插件化系统   | ON                            | 动态库支持运行时加载方便 |
| 嵌入式系统   | OFF                           | 静态库减少依赖更高效   |
| 跨平台 SDK | Windows: ON, Linux/macOS: OFF | 平台默认习惯       |

### 3.4 ⚙️ 编译二进制文件

> 可选：先查看可用的编译目标

```bash
cmake --build build --target help
```

本项目需要以下 5 个工具：

| 工具                     | 说明          |
| ---------------------- | ----------- |
| 🔧 llama-quantize      | 模型量化工具      |
| 💻 llama-cli           | 命令行对话工具     |
| 🌐 llama-server        | REST API 服务 |
| ✂️ llama-gguf-split    | 模型拆分/合并工具   |
| 🖼️ llama-minicpmv-cli | 视觉模型对话工具    |

```bash
# 编译指定工具
cmake --build build --config Release --clean-first \
  --target llama-quantize llama-cli llama-server llama-gguf-split llama-minicpmv-cli \
  -j$(nproc)
```

### 3.5 📦 部署二进制文件

将编译好的 bin 目录拷贝到项目根目录：

```bash
cp -r build/bin /home/nvidia/llama/
```

***

## 4. 📥 下载模型

通过 modelscope 下载模型（国内网络友好，无需代理）：

```bash
# 安装工具
pip install modelscope

# 进入模型目录
cd /home/nvidia/llama/llama.cpp/models

# 下载 DeepSeek 模型
modelscope download --model unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF \
  DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf --local_dir ./

modelscope download --model unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF \
  DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf --local_dir ./
```

***

## 5. 🧪 模型推理测试

### 5.1 🖥️ CPU 推理测试

```bash
cd /home/nvidia/llama
./bin/llama-cli \
  --model /home/nvidia/llama/llama.cpp/models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf \
  --ctx-size 4096 \
  --temp 0.7 \
  --n-gpu-layers 0
```

**参数说明：**

| 参数               | 说明                          |
| ---------------- | --------------------------- |
| `--model`        | 模型文件路径                      |
| `--ctx-size`     | 上下文长度（token）                |
| `--temp`         | 随机性：0.1=确定性，0.7=平衡，>1.0=高随机 |
| `--n-gpu-layers` | GPU 加速层数，0=纯 CPU            |

**测试：** 输入 `请介绍一下自己`

**监控资源：**

```bash
sudo systemctl restart jtop.service
jtop
```

### 5.2 🚀 GPU 加速推理

> CPU+GPU 混合推理（7B 模型共 28 层）

```bash
cd /home/nvidia/llama
./bin/llama-cli \
  --model /home/nvidia/llama/llama.cpp/models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf \
  --ctx-size 4096 \
  --temp 0.7 \
  --n-gpu-layers 28 \
  -t 6
```

***

## 6. 🤖 Chatbox 本地部署（可选）

> 基于 llama.cpp + Chatbox 端侧部署人机对话应用

### 6.1 安装 Chatbox

从官网下载对应平台的安装包：

🔗 <https://chatboxai.app/>

### 6.2 配置

1. 启动 llama-server
2. 打开 Chatbox，配置 API 地址为 `http://localhost:8080`

***

## 7. 🖼️ 视觉对话模型

> llama.cpp 支持视觉模型（LLaVA、MiniCPM、Qwen2-VL 等）

### 7.1 下载模型

```bash
cd /home/nvidia/llama/llama.cpp/models

# 下载 Qwen2-VL 视觉模型
modelscope download --model Qwen/Qwen3-VL-2B-Instruct-GGUF \
  Qwen3VL-2B-Instruct-Q4_K_M.gguf --local_dir ./

# 下载 mmproj 视觉投影器
modelscope download --model Qwen/Qwen3-VL-2B-Instruct-GGUF \
  mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf --local_dir ./
```

### 7.2 启动服务

> 先创建图片目录，用于存储推理图像

```bash
mkdir -p /home/nvidia/llama/images
# 将图片放入此目录
```

启动服务：

```bash
/home/nvidia/llama/bin/llama-server \
  -m /home/nvidia/llama/llama.cpp/models/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  --mmproj /home/nvidia/llama/llama.cpp/models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
  --n-gpu-layers 28 \
  --media-path /home/nvidia/llama/images
```

### 7.3 API 测试

**文本对话：**

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "你好，请介绍一下自己"
      ]
    ]
  }'
```

**视觉对话：**

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "file://car.jpg"}},
          {"type": "text", "text": "请描述这张图片的内容"}
        ]
      }
    ]
  }'
```

<br />

{"choices":\[{"finish\_reason":"stop","index":0,"message":{"role":"assistant","content":"这张图片展示了一辆停在灰色展台上的黑色豪华电动SUV，背景墙上的文字标明了车辆名称。以下是对此图片的详细描述：\n\n- **车辆**：这是一辆黑色的上汽智己LS9，属于高端电动SUV车型。从侧面看，它的车身线条流畅，车顶呈平直设计，车轮尺寸较大，车轮外圈为多辐条设计。\n- **设计细节**：车身侧面配有两条银色的装饰条，增加了车体的立体感。车头设计现代，前大灯宽大，配有细长的LED灯带，车尾灯也设计为长条形，与车头相呼应。车门上可以看到车把手和车窗，车窗上部有车窗的防刮擦功能。\n- **背景**：背景墙上的文字是“上汽旗舰 | 智己LS9”，并有上汽智己的logo。整个场景光线明亮，背景简洁，突显了车辆的高端和豪华气质。\n- **其他信息**：图片右下角有“小红书”水印和一个数字“267861663”，这表明图片可能来源于小红书平台。"}}],"created":1776863248,"model":"Qwen3VL-2B-Instruct-Q4\_K\_M.gguf","system\_fingerprint":"b8882-ca7f7b7b9","object":"chat.completion","usage":{"completion\_tokens":258,"prompt\_tokens":2135,"total\_tokens":2393,"prompt\_tokens\_details":{"cached\_tokens":0}},"id":"chatcmpl-GnGmHtn5fHQ1HQR4Y1DJAirK5ovJOpOO","timings":{"cache\_n":0,"prompt\_n":2135,"prompt\_ms":30075.321,"prompt\_per\_token\_ms":14.086801405152224,"prompt\_per\_second":70.98843600040045,"predicted\_n":258,"predicted\_ms":22546.552,"predicted\_per\_token\_ms":87.38973643410853,"predicted\_per\_second":11.442991371807095}}

<br />

**返回结果解读：**

| 字段                             | 示例值                               | 含义                  |
| ------------------------------ | --------------------------------- | ------------------- |
| `model`                        | Qwen3VL-2B-Instruct-Q4\_K\_M.gguf | 使用的模型               |
| `usage.prompt_tokens`          | 2135                              | 输入消耗 token 数（图片+文本） |
| `usage.completion_tokens`      | 258                               | 输出消耗 token 数        |
| `usage.total_tokens`           | 2393                              | 总 token 数           |
| `timings.prompt_ms`            | 30075.321 ms                      | 首帧延迟（约30秒）          |
| `timings.predicted_per_second` | 11.4                              | 生成速度（token/秒）       |

**性能分析：**

| 指标       | 数值           | 说明           |
| -------- | ------------ | ------------ |
| 首帧延迟     | \~30秒        | 图片编码较慢       |
| 生成速度     | \~11 token/s | 受限于 Orin 算力  |
| 输入 token | 2135         | 图片占用大量 token |

### 7.5 性能优化

| 优化项        | 方法                | 效果        |
| ---------- | ----------------- | --------- |
| 减少 context | `--ctx-size 4096` | 减少显存占用    |
| 降低图像分辨率    | 预处理为 512x512      | 减少编码时间    |
| 使用更小模型     | Qwen2-VL-0.5B     | 首帧 30s→5s |
| 调整量化版本     | Q4\_0             | 更快推理      |

***

## 8. 启动 HTTP 服务
