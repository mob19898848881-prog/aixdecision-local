# aiXdecision-4B · 本地决策基座

> 把 [aiXdecision-4B](https://huggingface.co/aiXcoder/aiXdecision-261115)（Apache-2.0）部署成一台**本地快思考裁决机**：
> 一次前向直出结构化决策与校准概率，**不生成任何文本**，不消耗任何远程 token。

本仓库是**单机工程化落地**的完整实现：在 3 GB 显存、无 Docker、无法运行官方 CUDA 扩展的机器上，
把官方协议跑通并接入了一套真实的决策系统。

---

## 这是什么

决策模型和生成模型不是一回事。

| | 生成模型 | 决策模型（本仓库） |
|---|---|---|
| 输出 | 自然语言段落 | 选项 + 概率分布 |
| 成本 | 与生成长度成正比 | **只与 prompt 长度成正比** |
| 读出 | 解析文本 | `hidden[-1] @ head[候选字母]` |
| 延迟 | 数秒到数十秒 | **约 1.9 秒**（本机实测） |
| 标定 | 无 | 有（概率可用于阈值决策） |

它问的是决策真正的形状：「给定这些证据，下面哪个选项成立，你有多确定？」

---

## 本机实测数据

硬件：GTX 1060 3GB（sm_61 Pascal）/ i5-9400F 6 核 / 15.9 GB RAM / 无 Docker

| 指标 | 实测值 |
|---|---|
| 官方 4 个 examples | **4/4 通过，答案全对** |
| 真我系统真实裁决场景 | **8/8 = 100%** |
| 四分区判定（绿/黄/红） | **4/4 正确** |
| 单次决策延迟（中位） | **1.91 s**（1.39–2.99 s） |
| 输出 token | **0**（模型不生成文本） |
| 置信度校准误差 ECE | **0.088**（官方报告 0.0203） |

官方 examples 中 `04_shared_context` 的 `next_action` 返回 `run_integration`，
与官方文档所期望的答案一致。

---

## 关键陷阱：注意力语义（读这一节再动手）

该模型在 `config.json` 里用**自定义字段**声明注意力语义：

```json
{ "jev_prompt_attention": "bidirectional" }
```

它要求：**full_attention 层双向、linear_attention 层保持因果**（与训练一致）。

通用的 GGUF 转换器只识别 `is_causal` / `use_bidirectional_attention`，因此**直转会静默退化为因果读出，
精度掉 26 分**（DecideBench 实测）。

llama.cpp 的 `qwen35.attention.causal = false` 恰好实现同一语义，所以：

```bash
# 运行时注入，无需改写 GGUF 文件
--override-kv qwen35.attention.causal=bool:false
```

> llama.cpp 的 `llama_model_loader::get_key` 先查 `kv_overrides`，
> `GKV::set` 的 `try_override` 直接赋值而不查文件 —— **新增文件中不存在的键同样生效**。

此外，服务端参数同样影响精度：

```bash
--parallel 1 --ctx-checkpoints 0 -ub 16384
```

第二个 slot 会把别的 prompt 混进本次计算，prompt 被切分则双向注意力断裂。
官方实测：**切分掉 7.7 分，因果读出掉 26 分**。

---

## 为什么不用官方 Docker 路径

官方部署参考 A100 40GB + CUDA 13 + 自研 CUDA 扩展。本机差距是**架构级**的：

- CUDA 13 已移除 Pascal 支持；扩展默认编译目标 `8.0;8.6;8.9;9.0+PTX`（Ampere+）
- `torch_backend.py` 硬校验 `torch.cuda.device_count() != 1`
- Windows 无 triton wheel，`flash-linear-attention` 的 CUDA 内核不可用

纯 PyTorch CPU 路线实测：模型加载 10.6 s，**RAM 15.2/15.9 GB 几乎耗尽**，单次前向 **16.83 s**。

最终选择：`llama.cpp b13171 + Q4_K_M 量化 + 运行时 --override-kv`。
量化后 2.55 GB，一次决策只做 prompt eval（本机 130–175 prompt tokens/s）。

---

## GPU 加速：实测是负优化（默认关闭）

本机有 GTX 1060 3GB，所以 CUDA 构建也装上了并做了对照测试。**结论是 GPU 更慢**：

| | prompt eval | 中位决策延迟 | 准确率 | ECE |
|---|---|---|---|---|
| CPU 构建 | 130–175 tokens/s | **2.17 s** | 100% | 0.088 |
| CUDA 构建（`-ngl 20`） | 52–56 tokens/s | 2.95 s | 100% | 0.088 |

三个原因：

1. **Pascal（sm_61）的 Q4_K_M kernel 效率不佳** —— 1060 没有 Tensor Core，量化矩阵乘走的是通用路径；
2. **混合卸载的传输开销抵消了收益** —— 32 层里有 20 层在卡上、12 层在主机，每层边界都要来回传激活；
3. **CPU 侧已经够快** —— i5-9400F 的 AVX2 GEMM 在 4B 小模型上完全够用，prompt eval 是批量矩阵乘，
   正是 CPU 的强项。

值得注意的是**两条路径给出的答案完全一致**（准确率 100%、ECE 0.088 逐位相同），说明这是纯粹的速度问题，
与数值精度无关。

因此默认使用 CPU 构建。GPU 版保留为可选：

```bash
set AIX_USE_GPU=1
python launcher.py
```

显存只有 3 GB（扣掉其他占用后约 2.4 GB），装不下 2.55 GB 的模型加上下文，所以必须部分卸载；
`-ngl` 的取值需要按实际空闲显存调整（默认 20 层）。

> 更快的下载通道：GitHub release 直连在本机约 70 KB/s，走本地代理（本例 mihomo 的 9674 端口）
> 可达 **10.5 MB/s**，相差 140 倍。装 CUDA 构建时用代理下的，两包合计约 70 秒。

---

## 快速开始

### 1. 下载模型并转成 GGUF

```bash
# 权重（约 9.1 GB，走 hf-mirror）
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download \
    aiXcoder/aiXdecision-261115 --local-dir weights/aiXdecision-261115

# 校验（与官方 MODEL_FILES.json 逐字一致）
sha256sum weights/aiXdecision-261115/model.safetensors
# 0cd47704dab4292ba3e6ec546a010ccab50a25c6fd462f6b944eec40384bc6a3

# 转换 + 量化（需要 llama.cpp b13171 的 convert_hf_to_gguf.py 与 llama-quantize）
bash convert_to_gguf.sh          # 产出 f16 与 Q4_K_M
```

> 转换脚本在本仓库的上游分支中已把 `qwen35.attention.causal=false` 注入 GGUF；
> 若用未打补丁的转换器，请改用运行时的 `--override-kv`（见上）。

### 2. 启动服务

```bat
launcher.py             :: 直接启动（推荐，零窗口）
autostart.bat           :: 开机自启（内部调用 launcher.py）
start_service_stable.bat:: 运维包装：health / restart
```

**为什么用 `launcher.py` 而不是批处理里的 `start`：**

用 `start "title" ...` 启动控制台程序时，Windows 会为它开一个 **Windows Terminal 标签页**。
那个标签页是进程的宿主——**作者误点关闭标签页，等于直接杀掉服务**。

`launcher.py` 改用两个创建标志，彻底消除这个问题：

| 标志 | 作用 |
|---|---|
| `CREATE_NO_WINDOW` | 子进程不分配控制台 → llama-server 这种控制台程序也完全不显示窗口 |
| `DETACHED_PROCESS` | 子进程不依附启动器 → 启动器退出后服务继续运行 |

决策服务另外用 `pythonw.exe`（无窗口解释器）启动。实测：**可见窗口数与启动前完全一致**，
服务进程在窗口枚举中不存在。

```
$ python tools/list_windows.py
visible top-level windows: 6      # 与启动前相同，全部与本项目无关
project processes:
  pid 18728  window=no  pythonw.exe -m aixdecision.server ...
  pid 19732  window=no  llama-server.exe -m ...
```

### 3. 验证

```bash
python verify_service.py   # 官方 4 examples + 确定性 + token 核算
python ab_verify.py        # 真我系统场景 A/B：准确率 / 延迟 / 校准误差
```

### 4. 调用

```bash
curl -X POST http://127.0.0.1:8090/v1/decisions \
  -H "Content-Type: application/json" \
  -d @examples/01_rule_check.json
```

```json
{
  "model": "aiXdecision-261115",
  "answers": [{ "type": "predicate", "name": "has_new_violation", "probability": 0.9918 }],
  "usage": { "input_tokens": 98, "output_tokens": 0, "total_tokens": 98 }
}
```

---

## 仓库结构

```
aixdecision/            决策服务（官方协议原样复用 + 自研 llamacpp 后端）
  decision.py           官方：prompt 渲染 / 分组筛选 / 概率归一化 / 响应格式
  schema.py             官方：请求字段定义
  model.py              官方：Profile（温度、group_size、letter_ids）
  server.py             官方：HTTP 接口（新增 llamacpp 后端分支）
  llamacpp_backend.py   自研：llama.cpp 读出后端
launcher.py             自研：无窗口启动器（CREATE_NO_WINDOW + DETACHED_PROCESS）
verify_service.py       官方 examples 验证
ab_verify.py            真我系统场景 A/B 验证（准确率 / 延迟 / ECE）
mock_llama_server.py    无权重时的联调桩
set_gguf_bool.py        GGUF KV 改写工具（备用，运行时注入更优）
autostart.bat           开机自启（调用 launcher.py）
start_service_stable.bat 运维包装：health / restart
stop_service.bat        停止
convert_to_gguf.sh      safetensors → GGUF → 量化
tools/                  分段下载、区间修复、窗口枚举
examples/               官方 4 个示例请求
docs/report.html        完整落地报告
```

---

## 本仓库与上游的关系

- `aixdecision/decision.py`、`schema.py`、`model.py`、`server.py`：
  来自官方 `aixcoder-plugin/aiXdecision-4b`，**Apache-2.0，原样复用未改逻辑**，
  仅在 `server.py` 增加了一个后端分支。
- `aixdecision/llamacpp_backend.py`、`verify_service.py`、`ab_verify.py`、
  `mock_llama_server.py`、`set_gguf_bool.py`、启动脚本与 `tools/`：本仓库新增。
- 模型权重不在仓库内，见上文下载步骤。

---

## 许可

- 本仓库代码：Apache-2.0
- aiXdecision-261115 模型：Apache-2.0
- llama.cpp：MIT（不在本仓库内，需自行获取）
