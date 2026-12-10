# jrwkv

[English](README.md)

jrwkv 是支持 NVIDIA CUDA 和 AMD ROCm GPU 的 RWKV-7 推理服务，提供 Python API，以及文本续写和聊天 HTTP 接口，
源于 [irwkv](https://github.com/rwkv-org/irwkv/)。

支持直接加载官方密集 `.pth` 权重、连续批处理、流式输出、前缀缓存和请求取消。
内置 RWKV 词表、聊天模板和生成配置，用户只需准备权重文件。

## 安装

运行环境：

- Python 3.11 或更新版本。
- 支持当前 Python 版本的 GPU 版 PyTorch。
- NVIDIA：PyTorch 2.5 或更新版本、SM80 或以上 GPU，以及匹配的 CUDA Toolkit。
- AMD：ROCm 版 PyTorch，以及匹配的 HIP 开发工具链。
- 足够的 GPU 显存、C++ 编译器和 Ninja。

先安装适合当前环境的 [PyTorch](https://pytorch.org/get-started/locally/)，确认 NVIDIA 的 `nvcc --version` 或 AMD 的 `hipcc --version` 可用，
且 `torch.cuda.is_available()` 返回 `True`。然后在仓库根目录执行：

```sh
python -m pip install 'setuptools>=77' wheel ninja
python -m pip install --no-build-isolation ./rwkv_native/production
python -m pip install --no-build-isolation ./rapid-sampling
python -m pip install '.[serve]'
```

仅通过 Python 做文本生成时，最后一步可用 `python -m pip install .`；
需要 Python 聊天接口时使用 `python -m pip install '.[chat]'`。

原生扩展会在安装或首次使用时编译，因此首次启动耗时较长。不需要 Rust 工具链。

ROCm 同样使用 `cuda:0` 设备名和现有启动参数，后端由安装的 PyTorch 自动选择。
可用 `ROCM_HOME` 指定 HIP 工具链，用 `PYTORCH_ROCM_ARCH=gfx90a` 指定 MI250 编译目标。
AMD 环境中的采样包仍名为 `rapid-sampling-cuda`。

## 准备模型

下载官方密集 RWKV-7 `.pth` 权重，放到 `models/rwkv7/model.pth`，
或将下方示例替换为自己的文件路径。jrwkv 不会自动下载权重。

文本续写和聊天都只需要权重文件。内置模板和生成配置来自 RWKV7-G1m。
如需自定义，可将配置文件放在权重旁，或用 `--tokenizer` 指定配置目录。
详细说明见[模型与聊天配置](docs/models.md)。

## 启动服务

```sh
jrwkv serve models/rwkv7/model.pth --served-model-name rwkv7 --max-num-seqs 4
```

模型需要两张 GPU 时，加上 `--device cuda:0,cuda:1`，按层分成两个流水线阶段。
各卡保留自己的状态，decode 使用分段 CUDA Graph。
微批次设置见[双卡服务说明](docs/serving.md#two-gpu-layer-pipeline)。

需要网页聊天界面时，安装 `python -m pip install '.[serve,ui]'`，保持 API 服务运行，
在另一个终端执行 `jrwkv-chat`，打开 `http://127.0.0.1:7860`。
支持流式回复、浏览器历史记录和生成参数设置，默认最大输出 8192 token、开启复读停止。

关闭服务时，在 API 和 Gradio 各自的终端按 `Ctrl+C`。后台运行的进程可用
`kill -TERM PID` 关闭；两者是独立进程，需要分别停止。API 进程退出后释放模型显存。
查找后台进程的方法见[停止服务](docs/serving.md#stop-the-services)。

服务默认监听 `http://127.0.0.1:8000`。发送文本续写请求：

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rwkv7","prompt":"从前有一座山，","max_tokens":64}'
```

聊天可直接调用 `/v1/chat/completions`：

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rwkv7","messages":[{"role":"user","content":"你好！"}],"max_tokens":128}'
```

在请求中加入 `"stream": true` 即可接收 SSE 流式输出。
前缀缓存默认在 `/tmp/.jrwkv` 保留 8 份磁盘状态快照，按 LRU 淘汰；用 `--prefix-cache-slots` 调整数量（0 关闭），用 `--prefix-cache-dir` 指定目录。
默认使用原生一致性路径（`--consistency strict`）；使用 `--consistency none` 可选择纯推理加速路径，允许不同批次或分块形状产生数值差异。
认证、容量设置和接口支持范围见[服务指南](docs/serving.md)。

## Python 调用

```python
from jrwkv import LLM, SamplingParams

with LLM("models/rwkv7/model.pth", max_num_seqs=4) as model:
    results = model.generate(
        ["从前有一座山，", "春天的早晨，"],
        SamplingParams(max_tokens=64, temperature=0.8),
    )
    for result in results:
        print(result.text)
```

聊天、异步流式输出和权重替换见 [Python API](docs/python.md)。

## 支持范围

运行时使用 BF16 权重和 FP32 循环状态。不支持量化权重或独立 LoRA/NoRA 适配器；
使用适配器训练结果时，应先合并并导出密集权重。单个实例可使用一张 GPU，
或使用两张 GPU 按层流水线运行。

HTTP 接口支持文本 Completions 和 Chat Completions，设置 `"n": 4` 可在单次请求中获取四个回答，也支持流式输出。
暂不支持多模态输入、Responses API、logprobs 和约束解码。
