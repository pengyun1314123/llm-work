# LLaMA-Factory 微调操作指南（自训开源路线，补充篇）

> 与《百炼微调操作指南》并列的第二条训练路线。百炼 = 托管式（权重在平台、按 Token 付费、零运维）；
> LLaMA-Factory = **自训开源**（权重归你、租卡按小时计费、可离线部署）。本篇讲后者怎么落地。
> 训练数据完全复用 M1/M2 已有管线，不需要任何新的数据工作。

---

## 一、两条路线怎么选

| 维度 | 百炼托管（主路线） | LLaMA-Factory 自训（本篇） |
|---|---|---|
| 权重归属 | 平台侧，**拿不到文件** | **完全归你**（LoRA adapter / 合并后模型） |
| 计费 | 训练按 Token、部署按 Token（不用不收费） | 租 GPU 按小时（4090 约 ¥2/小时；几千条 LoRA 一小时级） |
| 部署 | 平台私有实例/公有池 | **vLLM / Ollama 自部署**，可完全离线 |
| 运维 | 零运维 | 自己管环境/显存/版本 |
| 数据隐私 | 数据上传到阿里云 | 数据不出你的机器/租的卡 |
| 定制自由度 | 只能调平台开放的超参 | **任意超参 + 自定义 loss/模板/量化/多阶段** |
| 适合 | 快速试链路、无 GPU、生产省心 | 要权重落地（本地/私有化）、深度定制、预算敏感的大数据量训练 |

**硬性前提**：LLaMA-Factory 训练需要 **NVIDIA CUDA GPU**（不支持纯 CPU/MPS 训练）。本机 Mac（x86_64 无 NVIDIA 卡）**不能用来训练**——租云 GPU（AutoDL / 阿里云 GPU 实例 / Colab 类）或用已有 Linux GPU 服务器。**本机可以做推理**（见第八节 Ollama）。

---

## 二、环境安装（在云 GPU 机器上，与本机无关）

```bash
# 建议独立 Python 3.10+ 环境（租卡平台的镜像一般自带 CUDA 12.x）
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
# 可选：flash-attn 加速（Ampere+ 显卡），装不上不影响训练
# pip install flash-attn --no-build-isolation

llamafactory-cli version   # 验证安装
llamafactory-cli webui     # 可选：浏览器可视化界面（LLaMA Board）
```

---

## 三、准备训练数据（复用本工程 M2 导出）

在本机 `frontend/dataset.html` → 「导出训练集」导出：

- **SFT**：导出 `zhipu-sft` 格式（`{"messages": [{role, content}, ...]}`）——这正是 LLaMA-Factory 的 **OpenAI 格式**（sharegpt 的特例），**可直接注册，零转换**（注意：导出时含 tool_calls 的样本已自动跳过，纯文本对话，模板简单可靠）
- **DPO**：导出 `trl-dpo` 格式（`{"prompt": [...], "chosen": [...], "rejected": [...]}`），需要一次小转换（见下方脚本）

把导出文件传到 GPU 机器的 `LLaMA-Factory/data/` 目录，然后在 `data/dataset_info.json` 注册（没有该文件就新建）：

**SFT 注册（OpenAI 格式）**：

```json
{
  "llmwork_sft": {
    "file_name": "zhipu-sft_gold_v1.jsonl",
    "formatting": "sharegpt",
    "columns": { "messages": "messages" },
    "tags": {
      "role_tag": "role", "content_tag": "content",
      "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"
    }
  }
}
```

**DPO 转换脚本**（本机跑，trl-dpo → LLaMA-Factory 偏好格式）：

```python
# convert_dpo.py  用法: python3 convert_dpo.py trl-dpo_gold_v1.jsonl llmwork_dpo.jsonl
import json, sys

src, dst = sys.argv[1], sys.argv[2]
with open(dst, "w", encoding="utf-8") as out:
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        out.write(json.dumps({
            "conversations": r["prompt"],                       # [{"role":"user","content":...}, ...]
            "chosen":   {"role": "assistant", "content": r["chosen"]},
            "rejected": {"role": "assistant", "content": r["rejected"]},
        }, ensure_ascii=False) + "\n")
```

```json
{
  "llmwork_dpo": {
    "file_name": "llmwork_dpo.jsonl",
    "formatting": "sharegpt",
    "ranking": true,
    "columns": { "messages": "conversations", "chosen": "chosen", "rejected": "rejected" },
    "tags": {
      "role_tag": "role", "content_tag": "content",
      "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"
    }
  }
}
```

> 注册完先别急着训：`llamafactory-cli webui` 里选数据集点「预览」，确认模板渲染出的样本没有空回复/角色错乱。

---

## 四、SFT 训练（LoRA / QLoRA）

新建 `examples/train_lora/llmwork_sft.yaml`（以 Qwen3-4B 为例，与百炼路线基座一致便于对比）：

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
trust_remote_code: true

stage: sft
do_train: true
finetuning_type: lora          # 显存紧张可改 QLoRA：加 quantization_bit: 4
lora_rank: 64
lora_alpha: 128
lora_dropout: 0.05
lora_target: all

template: qwen3_nothink        # 必须与模型匹配；Qwen2.5 系用 qwen
dataset: llmwork_sft
dataset_dir: data
cutoff_len: 8192               # 与治理数据的实际长度匹配，过长样本会被截断
overwrite_cache: true
preprocessing_num_workers: 16

output_dir: saves/qwen3-4b/llmwork/sft
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train examples/train_lora/llmwork_sft.yaml
# 显存参考：4B + LoRA 约 12-16GB（4090 24G 直接跑）；不够就加 quantization_bit: 4 走 QLoRA（约 8GB）
```

超参直觉（对照百炼篇）：epochs 3~5 起步看 loss 曲线（`plot_loss: true` 会画图）；lr LoRA 用 1e-4 量级、全参用 1e-5 量级；数据几百条时训练十几分钟到一小时级。

**先验证再合并**：

```bash
llamafactory-cli chat examples/train_lora/llmwork_sft.yaml \
  model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  adapter_name_or_path=saves/qwen3-4b/llmwork/sft
```

---

## 五、DPO 训练（偏好对齐，在 SFT 之后）

DPO 需要先有 SFT 产物（DPO 在 SFT 模型上继续训）。`examples/train_lora/llmwork_dpo.yaml`：

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
adapter_name_or_path: saves/qwen3-4b/llmwork/sft   # 从 SFT LoRA 继续
trust_remote_code: true

stage: dpo
do_train: true
finetuning_type: lora
pref_beta: 0.1                    # DPO 温度系数，官方推荐 0.1
lora_rank: 64
lora_alpha: 128
lora_target: all

template: qwen3_nothink
dataset: llmwork_dpo
cutoff_len: 8192
overwrite_cache: true

output_dir: saves/qwen3-4b/llmwork/dpo
logging_steps: 10
save_steps: 500
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6             # DPO 学习率要比 SFT 小一个量级
num_train_epochs: 1.0
lr_scheduler_type: cosine
bf16: true
```

> DPO 数据量注意：金标对通常几十~几百组，DPO 数据少时 1 epoch 即可，`pref_beta` 与 lr 宁小勿大，防止训崩。本工程 judge 分层已保证进 DPO 的都是"人工+judge 双确认"的金标对。

---

## 六、合并导出（拿到真正属于你的权重）

```yaml
# examples/merge_lora/llmwork_merge.yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
adapter_name_or_path: saves/qwen3-4b/llmwork/sft    # 或 dpo 产物
template: qwen3_nothink
export_dir: models/qwen3-4b-llmwork-v1
export_size: 4          # 分片大小 GB
export_device: cpu      # CPU 合并省显存
export_legacy_format: false
```

```bash
llamafactory-cli export examples/merge_lora/llmwork_merge.yaml
# 产物 models/qwen3-4b-llmwork-v1/ 就是完整模型（可拷走、可上传 HuggingFace、可商用按模型协议）
# 注意：不要用量化模型做合并；想量化在合并后再做（llamafactory-cli export + gptq 配置）
```

---

## 七、部署为 OpenAI 兼容 API

**方式 A：vLLM（Linux GPU 机，生产推荐）**

```bash
pip install vllm
vllm serve models/qwen3-4b-llmwork-v1 --port 8000
# OpenAI 兼容端点: http://<gpu机IP>:8000/v1
```

**方式 B：Ollama（本机 Mac 也能跑推理！）**

```bash
# 在 GPU 机或本机：合并后的模型转 GGUF（llamafactory-cli export 支持 ollama 配置导出）
# 简化路径：用 Modelfile 指向 GGUF
ollama create llmwork-qwen3-4b -f Modelfile
ollama serve   # OpenAI 兼容端点: http://127.0.0.1:11434/v1
```

**接入本工程对话链路**（gateway 是 OpenAI 协议直通，加一个 provider 即可）。在 `backend/config.py` 仿照 BAILIAN 加：

```python
LOCAL_FT = ModelProvider(
    name="local-ft",
    base_url="http://127.0.0.1:11434/v1",     # vLLM 则 http://<ip>:8000/v1
    api_key_env="LOCAL_FT_API_KEY",           # Ollama/vLLM 本地不需要真 Key，占位即可
    models=["llmwork-qwen3-4b"],
    default_model="llmwork-qwen3-4b",
)
PROVIDERS = {p.name: p for p in (DEEPSEEK, ZHIPU, BAILIAN, LOCAL_FT)}
```

重启服务后即可在 Agent 后台/对话里选用该模型。注意：自训产物同百炼篇结论——适合**特定场景**（纯对话/固定输出），挂工具的 Agent 仍走原模型；上线用 routing 灰度（M4，未实现）。

---

## 八、完整操作顺序清单

```
□ 1. 租一台 NVIDIA GPU（4090 24G 起步，按小时）
□ 2. 装 LLaMA-Factory（pip install -e ".[torch,metrics]"）
□ 3. 本机 dataset.html 导出 zhipu-sft / trl-dpo（gold 层）→ 传到 GPU 机
□ 4. data/dataset_info.json 注册（DPO 先跑转换脚本）
□ 5. webui 预览确认数据渲染正常
□ 6. llamafactory-cli train 跑 SFT（盯 loss 曲线）
□ 7. llamafactory-cli chat 抽查对话质量
□ 8. （可选，有足够金标对时）继续 DPO
□ 9. llamafactory-cli export 合并导出权重
□ 10. vLLM/Ollama 部署 → config.py 注册 provider → gateway 对话验证
□ 11. 用完记得释放租的卡（按小时计费）
```

---

## 九、常见坑

- **模板必须匹配**：`template` 与模型族一一对应（Qwen3 用 `qwen3_nothink`/`qwen3`，Qwen2.5 用 `qwen`），错了 loss 会正常但回答错乱
- **cutoff_len 截断**：太小的 cutoff_len 会静默截断长对话，治理数据的实际长度先 `wc`/抽样确认
- **合并不能用量化模型**：合并 LoRA 前不要加 `quantization_bit`；要量化在合并后单独做
- **DPO 别训过头**：金标对少、epochs 多、lr 大是训崩三件套；1 epoch + 5e-6 + 盯 reward margin
- **多来源风格混杂**：与百炼篇相同——数据来自 deepseek/glm 均可，但风格分裂时可在治理层按 model 归因过滤
- **本机 Mac 角色边界**：训练必须云 GPU；本机只做导出数据/跑 Ollama 推理/跑 gateway
- **与百炼路线不冲突**：同一份数据可以两边都训（百炼试链路快，LLaMA-Factory 出可带走权重），产物接入方式完全相同（都是 OpenAI 兼容 provider）
