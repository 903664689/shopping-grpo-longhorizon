# Shopping GRPO 代码走读与延伸讨论记录

> 本文件整理自代码走读与深度问答会话（2026-12-12 ~ 2026-12-13），涵盖 `shopping-grpo-longhorizon` 项目的 SFT、LoRA 源码、GRPO、Observation 投影、TRACE 信用分配，以及向闭环自动驾驶 Diffusion RL 的迁移讨论。

## 目录

1. [项目全貌：SFT 与 GRPO 整体走读](#1-项目全貌sft-与-grpo-整体走读)
2. [SFT 细节：`-100` 标签、Chat Template 渲染与双前缀 Token 差](#2-sft-细节-100-标签chat-template-渲染与双前缀-token-差)
3. [SFT 训练集与验证集的分工及触发时机](#3-sft-训练集与验证集的分工及触发时机)
4. [LoRA 核心参数（r / alpha / dropout）与 `get_peft_model` 源码走读](#4-lora-核心参数r--alpha--dropout与-get_peft_model-源码走读)
5. [`epoch`、`iter`、梯度累加与反向传播流程](#5-epochiter梯度累加与反向传播流程)
6. [什么是 Parquet 格式？](#6-什么是-parquet-格式)
7. [`norm_adv_by_std_in_grpo: false` 的含义与动机](#7-norm_adv_by_std_in_grpo-false-的含义与动机)
8. [多轮上限 40 轮与 `qwen3_coder` 工具调用格式](#8-多轮上限-40-轮与-qwen3_coder-工具调用格式)
9. [原始网页 Observation 压缩（`environment/projection.py`）](#9-原始网页-observation-压缩environmentprojectionpy)
10. [Observation 压缩是纯文本规则处理吗？](#10-observation-压缩是纯文本规则处理吗)
11. [TRACE：目标 Token Log-Prob 变化与回合级信用拆解](#11-trace目标-token-log-prob-变化与回合级信用拆解)
12. [GRPO 是 SFT 吗？常规 GRPO 训练哪些参数？](#12-grpo-是-sft-吗常规-grpo-训练哪些参数)
13. [延伸讨论（一）：TRACE 是否适用于自动驾驶 Diffusion 轨迹生成？](#13-延伸讨论一trace-是否适用于自动驾驶-diffusion-轨迹生成)
14. [延伸讨论（二）：0.2s 滚动时域闭环 Diffusion 中 TRACE 的作用与改造](#14-延伸讨论二02s-滚动时域闭环-diffusion-中-trace-的作用与改造)
15. [延伸讨论（三）：势函数首尾相消会允许“偏离再拉回”刷分吗？](#15-延伸讨论三势函数首尾相消会允许偏离再拉回刷分吗)
16. [延伸讨论（四）：如何在 Diffusion 中只对前 0.2s 路点计入 Loss / 衰减权重？](#16-延伸讨论四如何在-diffusion-中只对前-02s-路点计入-loss--衰减权重)
17. [延伸讨论（五）：为何用冻结 `ref` 模型算 `gap`，公式为何是 `1 - V_ref + ε`？](#17-延伸讨论五为何用冻结-ref-模型算-gap公式为何是-1---v_ref--ε)
18. [延伸讨论（六）：撞车轨迹里“不加塞”与“全力避险”在 GRPO 下是否相悖？](#18-延伸讨论六撞车轨迹里不加塞与全力避险在-grpo-下是否相悖)
19. [延伸讨论（七）：滑动窗口 `-0.60 / -0.15` 的计算与四步和为 0 的原因](#19-延伸讨论七滑动窗口--060---015-的计算与四步和为-0-的原因)
20. [延伸讨论（八）：避免穷举长尾事故数据——泛化能力更强的路线](#20-延伸讨论八避免穷举长尾事故数据泛化能力更强的路线)

---

## 1. 项目全貌：SFT 与 GRPO 整体走读

**问**：给我解释一下 `/home/wjx/workspace/shopping-grpo-longhorizon` 这个项目，怎么进行 GRPO 的，怎么进行 SFT 的，带我走读一遍代码。

**答**：

### 0. 项目全貌

任务是训练一个**长程购物 Agent**（基座默认 `Qwen3.5-2B`）。它在 ShopSimulator（中文购物环境，已内嵌在 `environments/ShopSimulator/`）里通过工具完成采购：搜索、打开商品、翻页、选规格、购买或停止。

整条流水线是：

```text
teacher 轨迹采集 → Reward v3 过滤 → LoRA SFT (冷启动) → merge → veRL 在线 GRPO → Final-200 评测
```

关键目录：

| 目录 | 作用 |
|---|---|
| `scripts/` | 入口脚本：`sft.sh`、`grpo.sh`、`train_lora_sft.py`、`train_grpo.py` |
| `configs/` | `grpo.yaml`（veRL 配置）、`agent_loop.yaml`、`tools.json`（工具 schema） |
| `src/shopping_grpo/training/sft/` | SFT 数据处理（loss mask） |
| `src/shopping_grpo/training/grpo/` | GRPO 适配层：agent loop、工具、奖励、动态采样、TRACE |
| `src/shopping_grpo/environment/` | 环境客户端、observation 投影、上下文压缩 |
| `data/sft`、`data/grpo` | SFT 的 jsonl 和 GRPO 的 parquet 任务集 |

### 1. SFT 怎么做

#### 入口：`scripts/sft.sh`
它做两件事：
1. 运行 `train_lora_sft.py`，用 `data/sft/train.jsonl` 和 `validation.jsonl` 训练 LoRA adapter。
2. 运行 `merge_lora_adapter.py`，把 adapter 合并成 `outputs/models/sft-merged`。这个目录就是 GRPO 的初始模型。

#### 数据：`data/sft/train.jsonl`
每行是一条完整轨迹，格式为 OpenAI 的 messages 加 tools：
- `system`：购物 Agent 的规则。
- `user`：购物需求。
- `assistant`：带 `tool_calls`。
- `tool`：环境返回的 observation。

轨迹由 `deepseek-v4-flash` 作为 teacher 采集，经 Reward v3 严格过滤后保留 1000 条，其中 800 条训练、200 条验证。

#### 核心：`src/shopping_grpo/training/sft/dataset.py` 的 `build_supervised_example`（约第 56–125 行）
这是 SFT 最关键的部分，思路是**只对 assistant 回合算 loss**：
1. 先 `normalize_messages_for_chat_template`，把 `arguments` 的 JSON 字符串转成 dict，因为 Qwen3.5 的模板要遍历键值。
2. 用 chat template 渲染完整对话，得到 `input_ids`；超过 `max_length`（24576）的样本直接丢弃，不截断，以免截坏 tool call。
3. `labels` 全部初始化为 `-100`。
4. 对每个 assistant 回合，分别渲染两段文本：
   - `messages[:i]` 加 generation prompt，
   - `messages[:i+1]`。
   两者 token 的差就是该回合的输出，包括 tool call。把这一段 label 打开。
5. 通过公共前缀定位起点，并校验 `input_ids[:end]` 与局部渲染一致，不一致就丢弃。

结果是 system、user 和 tool observation 都只当上下文，模型只学“每一步该调什么工具、传什么参数”。

另外，`load_supervised_examples` 逐行读取并统计 kept/dropped，`split_rows_by_task` 按 `task_id` 切分，防止同一道题同时出现在训练集和验证集。

#### 训练：`scripts/train_lora_sft.py`
`main()` 的流程：
1. **校验**：`guard_blind_final` 确保训练数据不碰盲测 Final-200。可选的课程学习（`--curriculum-*`）按 `task_id` 选数据。
2. **Phase 1**：加载 tokenizer 和 chat template，调用 `load_supervised_examples`。
3. **Phase 2**：加载模型。多模态模型用 `AutoModelForMultimodalLM`，否则用 `AutoModelForCausalLM`。再用 `get_peft_model` 加 LoRA：`r=16`，`alpha=32`，`dropout=0.05`。`DEFAULT_TARGET_MODULES` 不仅包含 q/k/v/o 和 MLP，还包含 `in_proj_qkv`、`in_proj_z` 等，因为 Qwen3.5 大部分层是 Gated DeltaNet 线性注意力，漏掉就训不到。
4. **Phase 3**：使用 HF `Trainer`。
   - 超参：`lr=1e-4`，3 epoch，`batch=1`，梯度累积 8，开启梯度检查点。
   - `_collate` 做右 padding，labels 补 `-100`。
   - `_loss_only_eval_trainer_class` 让验证时只算 loss，避免保存全序列 logits。
   - 每个 epoch 保存并验证一次。
5. 保存 adapter、`train_summary.json` 和 chat template。

其他可选项有 Liger kernel、QLoRA 和 SwanLab 日志。

### 2. GRPO 怎么做

GRPO 没有自己实现，而是基于 **veRL 0.8**。仓库通过配置和适配层，把 ShopSimulator 接到 veRL 的 multi-turn agent loop 上。

#### 入口：`scripts/grpo.sh` → `scripts/train_grpo.py`
`build_command` 做了这些事：
- 校验 SFT 合并模型、parquet 数据路径、输出目录是否为空。
- 通过环境变量传给 Hydra 配置：`GRPO_MODEL_PATH`、`GRPO_TRAIN_FILE`、`SHOPSIM_BASE_URL` 等。
- 先运行 `check_grpo_runtime.py` 做预检，再运行 `python -m verl.trainer.main_ppo --config-name=grpo`。

#### 配置：`configs/grpo.yaml`
- **算法**：`adv_estimator: grpo`，不使用 KL（`use_kl_loss: false`）。`norm_adv_by_std_in_grpo: false`，即只减去组均值，不除以标准差，类似 Dr.GRPO。损失为 `token-mean`，PPO clip `0.2`。
- **模型**：继续用 LoRA（`r=16`），`lr=1e-6`，FSDP 开启 offload，单卡可跑。
- **rollout**：vLLM 异步，`n=4`，即每个任务采样 4 条轨迹构成一个 group。每个 batch 只有 2 个任务，`temperature=0.7`。多轮上限 40 轮，工具调用格式为 `qwen3_coder`。
- **agent**：`default_agent_loop: shopping_tool_agent`，由 `agent_loop.yaml` 指向自定义类。
- 另外还有两个自定义配置段：`shopping_dynamic_sampling` 和 `shopping_trace`。

#### 数据：`data/grpo/train.parquet`
每行只是一个 `task_id` 和初始 prompt。环境、工具和奖励都在 rollout 时才产生。

#### 核心适配层 `src/shopping_grpo/training/grpo/`

- **(a) `adapter/agent_loop.py`：`ShoppingToolAgentLoop`**，继承 veRL 的 `ToolAgentLoop`，在三个位置插入逻辑：
  - `run()`：先建 `ShopSimulatorSession`（`session.py`，用 reset 开启任务，并用 `ContextVar` 绑定当前协程的环境和状态，防止并发轨迹互相串状态）。轨迹结束后在 `finally` 里释放环境租约，并调用 `reward_breakdown` 算出最终奖励，写入 `output.reward_score`。同时把大量诊断信息放进 `extra_fields["shopping"]`。
  - `_handle_generating_state`：生成前检查上下文预算，把单次 `max_tokens` 限制在 512。
  - `_call_tool`：工具返回后用 `project_observation` 把原始网页 observation 压缩成预算内的版本。长程任务的 24k 上下文就靠这一步控制。
- **(b) `adapter/tools.py`：`ShopSimulatorTool.execute`**
  - 已终止或步数超过 35 时直接拒绝。
  - `think` 工具不碰环境。
  - 其余工具先经过动作守卫（`environment/actions.py`，校验按钮是否合法、参数是否严格），再调用环境并把状态写入 `state`。
- **(c) `adapter/runtime.py`：奖励**
  - `reward_breakdown` 读取环境返回的 reward 明细，输出 Reward v3 的值（定义见 `docs/reward-v3.md`）。这是一个确定性的终局奖励，没有 LLM 做评委：

| 结果 | 奖励 |
|---|---:|
| 买到目标商品且全满足 | `1.0` |
| 买到不同商品但全满足 | `0.55` |
| 部分满足 | `min(0.25, -0.30 + 0.55 * S)` |
| 合理放弃 | `-0.15` |
| 过早放弃 | `-0.35` |
| 步数耗尽 | `-0.50` |
| 循环 | `-0.65` |
| 品类错误或超预算 | `-0.85` |
| 无法验证 | `0.0`，且标记为无效 |

  - 可选的长度惩罚由 `apply_reward_length_shaping` 提供，默认关闭。
- **(d) `dynamic_sampling.py`：动态采样（DAPO 风格）**
  - 如果一个 group 的 4 条轨迹奖励完全相同，GRPO 的优势全为 0，没有梯度。`select_reward_varying_groups` 只保留组内奖励有方差的 group，同时排除基础设施无效的轨迹。`max_num_gen_batches: 3` 表示最多补采 3 个 batch。它通过 `scripts/apply_verl_dynamic_sampling_patch.py` 给 veRL 打补丁来接入。
- **(e) `trace.py`：TRACE 回合级信用分配（默认关闭，`shopping_trace.enable: false`）**
  - 普通 GRPO 对一整条轨迹的所有 token 用同一个优势值。
  - TRACE 把优势拆到每个 assistant 回合：`turn_rewards` 用目标 token 的 log-prob 变化算“剩余差距”的对数比，做 K 步折扣回传，末尾回合再加上终局优势。
  - `mixed_token_advantages` 把优势映射回 assistant token，tool 返回的 token 仍保持 mask。
  - 最终优势是 `outcome_weight * A + turn_weight * r_turn`。

#### 一次训练 step 的数据流

```text
取 2 个 task → 每个采样 4 条轨迹（vLLM 异步生成）
  每条轨迹：session.reset → [生成 → 解析 tool_call → ShopSimulatorTool.execute → observation 投影] × ≤35
            → 环境终局 → Reward v3 → reward_score
→ 动态采样过滤掉零方差 group
→ GRPO 组内优势（减均值，不除标准差；TRACE 开启时再叠加回合级信用）
→ PPO-clip 更新 LoRA，每 50 步评测和保存
```

### 3. 建议阅读顺序

1. `docs/sft.md`、`docs/grpo.md`、`docs/reward-v3.md`
2. `src/shopping_grpo/training/sft/dataset.py` → `scripts/train_lora_sft.py`
3. `configs/grpo.yaml` → `scripts/train_grpo.py`
4. `adapter/agent_loop.py` → `session.py` → `tools.py` → `runtime.py`
5. `environment/projection.py`、`context.py`（observation 压缩和上下文管理）
6. `dynamic_sampling.py`、`trace.py`
7. `tests/test_rollout.py`、`tests/test_verl_adapter.py`

---

## 2. SFT 细节：`-100` 标签、Chat Template 渲染与双前缀 Token 差

**问**：
1. “`labels` 全部初始化为 `-100`” 表示什么意思？
2. “对每个 assistant 回合，分别渲染两段文本：`messages[:i]` 加 generation prompt、`messages[:i+1]`，两者 token 的差就是该回合的输出” 为什么是两段文本，表示什么意思？
3. “用 chat template 渲染完整对话” 中的渲染对话是什么意思？

**答**：

### 1. `labels` 全部初始化为 `-100`

SFT 的 loss 是逐 token 的交叉熵，`labels[k]` 表示“第 k 个位置的 token 应该被预测成什么”。PyTorch 的 `CrossEntropyLoss` 约定，标签为 `-100`（`IGNORE_INDEX`）的位置不计入 loss，也不产生梯度。

所以代码先把所有位置设为 `-100`，也就是默认都不训练。之后只把 assistant 回合对应的位置改成真实 token id。这样模型不会去“学着生成” system 提示、用户需求和环境返回的网页内容，只学自己该说的话和该调的工具。

### 2. 渲染对话是什么意思

模型看到的是一串 token，不是 `[{"role":"user",...}]` 这样的 JSON。**chat template** 是模型自带的一段模板，负责把 messages 列表转换成带特殊标记的纯文本。这个转换过程就叫“渲染”。

以 Qwen 风格为例，渲染后大致是：

```text
<|im_start|>system
你是购物 Agent...<|im_end|>
<|im_start|>user
帮我买一个 500 元以内的耳机<|im_end|>
<|im_start|>assistant
<tool_call>{"name":"search_products","arguments":{"query":"耳机"}}</tool_call><|im_end|>
<|im_start|>tool
<tool_response>搜索结果...</tool_response><|im_end|>
<|im_start|>assistant
...
```

代码里的 `apply_chat_template(..., tokenize=False)` 就是只渲染成这样的字符串，再用 tokenizer 转成 `input_ids`。`tools=tools` 会让模板把工具 schema 也写进 system 部分。

这里不手写这些特殊 token 和 tool call 格式，而是完全交给模型自己的模板，保证训练格式和推理格式一致。

### 3. 为什么要渲染两段文本，“token 的差”是什么意思

问题是：整段对话渲染出来后，我们需要知道**哪些 token 属于第 i 个 assistant 回合**。直接在长文本里找边界很容易出错，所以用“做减法”的办法。

对第 i 条 assistant 消息，渲染两个前缀：
- **A** = `messages[:i]` + `add_generation_prompt=True`：即 assistant 之前的所有内容，加上模板末尾的 `<|im_start|>assistant\n`。这是**推理时模型开始生成前看到的 prompt**。
- **B** = `messages[:i+1]`：即包含这条 assistant 回复在内的所有内容。

B 是 A 的延长，多出来的部分就是这个回合模型实际生成的内容，也就是 tool call 加结束符 `<|im_end|>`：

```text
A: ...<|im_start|>assistant\n
B: ...<|im_start|>assistant\n<tool_call>{...}</tool_call><|im_end|>
                              └────────── B 比 A 多出的部分 ──────────┘
```

代码里 `start = 公共前缀长度(A, B)`，`end = len(B)`，然后 `labels[start:end] = input_ids[start:end]`，只打开这一段。这就是“两者 token 的差”。

之所以用公共前缀，而不是直接取 `len(A)`，是因为有些模板的 generation prompt 与真实 assistant 开头有细微差异（比如多一个换行）。取公共前缀更稳。

最后还有一道校验：`input_ids[:end] == B 的 token`。如果完整对话渲染出的前缀与逐段渲染的结果对不上，说明模板边界不一致，这条样本就丢弃，不冒险训练。

对每个 assistant 回合重复这一过程，就得到一份 labels：assistant 的话和工具调用是真实 token，其余全是 `-100`。

---

## 3. SFT 训练集与验证集的分工及触发时机

**问**：训练集和验证集，验证集什么时候起作用？

**答**：

**SFT 里的验证集只在每个 epoch 结束时起作用一次，而且只用来观察，不参与训练。**

### 训练集和验证集的分工

| | 训练集 `train.jsonl`（800 条） | 验证集 `validation.jsonl`（200 条） |
|---|---|---|
| 是否反向传播、更新 LoRA 参数 | 是 | 否 |
| 用途 | 学习 | 观察模型在没见过的轨迹上的 loss |

### 什么时候起作用

在 `train_lora_sft.py` 的 `TrainingArguments` 里：

```python
save_strategy="epoch",
eval_strategy="epoch" if validation_examples else "no",
```

- 每训练完一个 epoch（默认 3 个 epoch，所以共 3 次），`Trainer` 会暂停训练。
- 它在验证集上只做前向计算，得到 `eval_loss`。这个 loss 的算法和训练时相同，也只统计 assistant token。
- 然后继续下一个 epoch；如果没有传 `--validation`，就不会做验证。
- 验证时用的是 `_loss_only_eval_trainer_class`，只返回 loss，不保存整段 logits，以节省显存。

### 它有什么用 & 注意事项

- **用途**：判断过拟合（`train_loss` 降而 `eval_loss` 升）、对比超参设置。结果写入 `train_summary.json` 的 `log_history`。
- **不会自动挑最佳 checkpoint**：代码未设 `load_best_model_at_end` 和早停，最终保存的是最后一个 epoch 的模型。
- **按 `task_id` 划分**：同题轨迹不会同时出现在训练和验证中。
- **`eval_loss` 不等于购物成功率**：它衡量模仿 teacher 的 token 准确度；真实购物能力要靠 Final-200 在线评测。
- **GRPO 阶段另有验证集**：`data/grpo/validation.parquet` 在训练前（`val_before_train: true`）和每 50 步（`test_freq: 50`）做贪心解码（`temperature=0`）在线统计真实奖励。

---

## 4. LoRA 核心参数（r / alpha / dropout）与 `get_peft_model` 源码走读

**问**：`r=16，alpha=32，dropout=0.05` 这三个参数表明什么作用，带我走读一遍 `get_peft_model` 的源码，怎么做 LoRA 的，怎么加 LoRA 的权重？

**答**：

（源码基于 `peft 0.20.0`）

### 1. 三个参数的作用

LoRA 冻结原权重 $W$，只训练低秩增量：

$$h = Wx + \frac{\alpha}{r}\, B\,A\,\mathrm{dropout}(x)$$

其中 $W \in \mathbb{R}^{\text{out} \times \text{in}}$，$A \in \mathbb{R}^{r \times \text{in}}$，$B \in \mathbb{R}^{\text{out} \times r}$。

| 参数 | 值 | 作用 |
|---|---|---|
| `r` | `16` | 秩（A、B 中间瓶颈维度），决定可训练参数量 $r(\text{in}+\text{out})$ 与表达能力。 |
| `lora_alpha` | `32` | 缩放分子，实际缩放系数 $\text{scaling} = \alpha / r = 2$，控制 LoRA 增量输出幅度。调 `r` 时保持 $\alpha / r$ 不变，学习率无需大改。 |
| `lora_dropout` | `0.05` | 只作用在 LoRA 分支输入 $x$ 上（5% 概率置零做正则），底座分支 $Wx$ 不受影响。 |

### 2. `get_peft_model` 源码走读

1. **第一层：`peft/mapping_func.py` (`get_peft_model`)**
   分发入口。`task_type=CAUSAL_LM` 时返回 `PeftModelForCausalLM(model, peft_config, adapter_name="default", ...)`。其 `__init__` 实例化 `LoraModel`（继承自 `BaseTuner`），触发注入。
2. **第二层：`peft/tuners/tuners_utils.py` (`BaseTuner.inject_adapter`)**
   - 预检查配置。
   - 遍历 `model.named_modules()`，通过 `_check_target_module_exists` 检查模块名是否命中 `target_modules`（如 `model.layers.3.self_attn.q_proj` 命中 `q_proj`）。
   - 命中后取出 `(parent, target, target_name)`，调用 `self._create_and_replace(...)`。
   - 全部注入完后调用 `_mark_only_adapters_as_trainable(model)`。
3. **第三层：`peft/tuners/lora/model.py` (`LoraModel._create_and_replace`)**
   - 若该层尚非 `LoraLayer`：调用 `_create_new_module` 创建 `lora.Linear`（按层类型派发），再通过 `_replace_module` 执行 `setattr(parent, target_name, new_module)`。**原来的 `nn.Linear` 被包装进 `new_module.base_layer`，不拷贝权重。**
   - 若已是 `LoraLayer`（添加新 adapter）：直接 `target.update_layer(...)`。
4. **第四层：`peft/tuners/lora/layer.py` (`LoraLayer.update_layer`)**
   创建真实参数并初始化：
   ```python
   self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)
   self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=lora_bias)
   self.scaling[adapter_name] = lora_alpha / r  # 32 / 16 = 2.0
   ```
   `reset_lora_parameters` 初始化：**A 用 Kaiming 均匀初始化，B 初始化为全 0**。因此训练开始时 $BA = 0$，模型行为与底座完全一致。
5. **第五层：冻结底座（`_mark_only_adapters_as_trainable`）**
   所有不含 `lora_` 前缀的参数设 `requires_grad=False`，仅每层的 A 和 B 参与训练。

最终模块树结构：

```text
q_proj: lora.Linear
 ├─ base_layer: nn.Linear(W)        ← 冻结
 ├─ lora_A["default"]: Linear(in→16)  ← 可训练
 ├─ lora_B["default"]: Linear(16→out) ← 可训练
 ├─ lora_dropout["default"]: Dropout(0.05)
 └─ scaling["default"] = 2.0
```

### 3. LoRA 权重如何“加”进去

- **训练/推理（旁路相加，不改 W）**（`lora.Linear.forward`）：
  ```python
  result = self.base_layer(x)
  for active_adapter in self.active_adapters:
      result = result + lora_B(lora_A(dropout(x))) * scaling
  ```
- **合并（直接加进 W）**（`lora.Linear.merge` & `get_delta_weight`）：
  ```python
  delta = (weight_B @ weight_A) * self.scaling[adapter]
  base_layer.weight.data += delta
  ```

### 4. 回到本项目

SFT 结束后，`scripts/merge_lora_adapter.py` 调用 `PeftModel.from_pretrained(base, adapter).merge_and_unload()`，把 $\Delta_{\text{SFT}}$ 合并进底座并卸载 LoRA 层，产出普通完整模型 `sft-merged`。之后 GRPO 以 `sft-merged` 为基座，再挂一个**全新的 LoRA**，最终权重等价于 $W_0 + \Delta_{\text{SFT}} + \Delta_{\text{GRPO}}$。

另外，本项目 `target_modules` 额外加入了 `in_proj_qkv`、`in_proj_z`、`in_proj_b`、`in_proj_a`、`out_proj`，是因为 Qwen3.5 大多数层是 Gated DeltaNet 线性注意力，不含 `q_proj` 这类命名，不加就无法命中。

---

## 5. `epoch`、`iter`、梯度累加与反向传播流程

**问**：`3 epoch，batch=1，梯度累积 8` 中，`epoch` 和 `iter` 的区别是什么？`batch=1`、累计梯度等于 8，说明训练 8 个 `iter` 做一次梯度累加？为什么可以做梯度累加？梯度累加和反传的流程是什么？

**答**：

### 1. `epoch`、`iter` 与 `optimizer step`

- **epoch**：把整个训练集完整过一遍。
- **iter（micro-step）**：处理一个 micro-batch，做一次前向 + 一次反向。
- **optimizer step**：一次 `optimizer.step()` 参数更新（HF Trainer 日志里的 `step`）。

| 概念 | 含义 | 本项目数值（800 条训练数据） |
|---|---|---|
| micro-batch iter | 一次前向 + 反向（梯度累加进 `.grad`） | 每 epoch 800 次 |
| optimizer step | 一次参数更新 | 每 epoch $800 / 8 = 100$ 次 |
| 总更新次数 | 3 个 epoch | 约 300 次 |

准确说法是：**连续跑 8 个 iter，每个 iter 都做前向和反向，每次反向都把梯度累加到 `.grad` 上；第 8 个 iter 之后才执行一次 `optimizer.step()` 更新参数并清零梯度**。等效有效 batch size = $1 \times 8 = 8$。

### 2. 为什么可以做梯度累加

数学依据是**梯度求导的线性性**：

$$\nabla_\theta \left(\frac{1}{8}\sum_{i=1}^{8} L_i\right) = \frac{1}{8}\sum_{i=1}^{8}\nabla_\theta L_i$$

PyTorch 的 `loss.backward()` 默认将新梯度**累加**到 `param.grad` 而不是覆盖。动机是**用时间换显存**：24k 长序列下 `batch=1` 已近显存极限，反向传播完计算图立即释放，显存只维持 `batch=1` 的峰值。

### 3. 流程伪代码

```python
optimizer.zero_grad()
for i, batch in enumerate(dataloader):          # 每个 batch 1 条样本
    loss = model(**batch).loss                  # 前向（计算图占显存）
    (loss / 8).backward()                       # 反向：梯度加到 .grad，随后释放计算图
    if (i + 1) % 8 == 0:
        clip_grad_norm_(params, max_norm)       # 梯度裁剪（默认 1.0）
        optimizer.step()                        # AdamW 更新参数
        lr_scheduler.step()                     # 学习率调度（含 3% warmup）
        optimizer.zero_grad()                   # 清零，进入下一轮累积
```

注：对于变长序列（每条轨迹 assistant token 数不同），新版 HF Trainer 会通过 `num_items_in_batch` 按累积窗口内总 token 数归一化，避免短轨迹 token 权重偏大。

对照 GRPO（`configs/grpo.yaml`）：`ppo_mini_batch_size: 2`、`ppo_micro_batch_size_per_gpu: 1`，同样表示每 2 个 micro-batch 做一次参数更新。

---

## 6. 什么是 Parquet 格式？

**问**：`parquet` 是什么？

**答**：

**Parquet（Apache Parquet，`.parquet`）是一种列式存储的二进制数据文件格式**，常用于机器学习和大数据处理。

| 特性 | JSONL | Parquet |
|---|---|---|
| 存储方式 | 文本，按行存 | 二进制，按列存 |
| Schema | 无，每行重复带字段名 | 内置列名和类型 |
| 体积与速度 | 大，逐行解析较慢 | 小（自带压缩），读取快、支持只读指定列 |
| 可读性 | 文本编辑器直接看 | 需用代码/工具读取 |

在本项目中：
- SFT 用 `data/sft/train.jsonl`（每条轨迹是对话 messages，文本直观）；
- GRPO 用 `data/grpo/train.parquet` 和 `validation.parquet`，因为 **veRL 框架要求输入为 parquet**。仓库里同时保留了内容相同的 `.jsonl` 方便人工查看。

可用 `pandas.read_parquet("data/grpo/train.parquet")` 查看列与内容。

---

## 7. `norm_adv_by_std_in_grpo: false` 的含义与动机

**问**：`norm_adv_by_std_in_grpo: false` 是什么？

**答**：

表示 **GRPO 计算优势时，只减去组内均值，不再除以组内标准差**（类似 Dr.GRPO）。

对同任务采样的 $n=4$ 条轨迹奖励 $r_1, \dots, r_4$：
- 标准 GRPO（`true`）：
  $$A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r) + \epsilon}$$
- 本项目（`false`）：
  $$A_i = r_i - \mathrm{mean}(r)$$

关掉除以标准差的原因：
1. **避免放大微小噪声**：组内奖励差异很小时（如 0.55 vs 0.56），除以极小的 `std` 会把微小差异放大成巨大优势，训练不稳。
2. **消除难度偏置**：Dr.GRPO 论文指出除以 `std` 会让方差很小的题目（太简单或太难）获得过大权重。
3. **保留 Reward v3 的绝对尺度**：`1.0`、`0.55`、`-0.15` 等数值差距本身有明确的语义设计，减均值保留原始差值即可。

当组内奖励全相同时优势全为 0，没有梯度，这正是 `shopping_dynamic_sampling` 过滤零方差 group 的原因。

---

## 8. 多轮上限 40 轮与 `qwen3_coder` 工具调用格式

**问**：“多轮上限 40 轮，工具调用格式为 `qwen3_coder`” 是什么？

**答**：

对应 `configs/grpo.yaml` 的 `rollout.multi_turn`：

```yaml
multi_turn:
  enable: true
  format: qwen3_coder
  max_user_turns: 40
  max_assistant_turns: 40
  max_parallel_calls: 1
```

1. **多轮上限 40 轮**：`max_assistant_turns: 40` / `max_user_turns: 40` 是 veRL 框架层的对话轮数兜底上限；`agent_loop.yaml` 里的 `max_steps: 35` 是环境层的有效工具步数上限（超 35 步终止并给 Reward `-0.50`）。40 比 35 多留的 5 轮余量供 `think` 等回合使用。
2. **工具调用格式 `qwen3_coder`**：决定 veRL 如何解析模型生成的工具调用文本（Qwen3-Coder / Qwen3.5 的 XML 风格）：
   ```xml
   <tool_call>
   <function=search_products>
   <parameter=query>
   无线耳机 500元以内
   </parameter>
   </function>
   </tool_call>
   ```
   它必须与 SFT 时使用的 Qwen3.5 chat template 格式严格一致，否则 GRPO 阶段无法正确解析模型输出的工具调用。

---

## 9. 原始网页 Observation 压缩（`environment/projection.py`）

**问**：“把原始网页 observation 压缩成预算内的版本” 是什么？

**答**：

对应 `ShoppingToolAgentLoop._call_tool` 调用的 `environment/projection.py` 中的 `project_observation`。

因为网页搜索结果和详情页动辄数千 token，而整条轨迹上下文窗口只有 `24576` token，不压缩几步就会超限。

压缩机制：
1. **按页面类型分配不同 token 预算**（`configs/agent_loop.yaml`）：
   - `search_results`（搜索结果页）：`1536` token
   - `product_detail`（商品详情页）：`4096` token
   - 其他页面：`768` token
2. **未超预算原样保留**，超预算才触发压缩。
3. **压缩后强制校验契约**：
   - token 数不能超预算；
   - 末尾 footer（`搜索功能是否可用:`、`可点击的按钮:`）必须完整保留；
   - 非搜索页可点击按钮集合与原页面一致；
   - 搜索页保留的 ASIN 集合与原页面一致。
   - 若校验失败抛出 `ObservationProjectionError`，直接终止该样本，避免喂给模型损坏的页面。

---

## 10. Observation 压缩是纯文本规则处理吗？

**问**：只是通过文本的处理来压缩的吗？

**答**：

**是的，完全是纯文本确定性规则处理，没有任何模型参与**（不做摘要、不用 embedding、也不用 LLM 改写），仅用 tokenizer 统计 token 数判断是否超预算。

源码 `src/shopping_grpo/environment/projection.py` 细节（并修正一处细节：`search_top_k=20` 是容量上限校验，超过 20 个商品直接抛错，压缩时**当前页所有商品 ASIN 全部保留**）：

1. **搜索结果页（`_project_search_results` / `_project_structured_search_results`）**：
   - 解析每个商品的 `(ASIN, 标题, 价格)`，重排成紧凑行 `01|B0XXXX|价格|标题`。
   - 用 `_compact_title(title, limit)` 截断标题（保留前 2/3 + `…` + 后 1/3）。
   - **二分搜索**找出 token 预算内允许的最大 `limit`，尽量多保留标题信息；连空标题都放不下则抛错。
2. **其他页面（`_project_generic_page`，详情页/子页等）**：
   - 先完整保留末尾动作 footer（可点击按钮列表）。
   - 正文保留**头 80% + `[TRUNCATED_BY_SHOPPING_PROJECTOR]` + 尾 20%**（头部通常有标题与关键属性，尾部通常有已选规格与导航信息），同样通过二分搜索找到预算内最长保留字符数。

**为何用纯文本规则**：保证确定性（可复现）、不丢失/篡改动作目标（ASIN 与按钮）、零额外模型开销。代价是中间部分正文可能被机械截断。此外 `environment/context.py` 还提供了 `compact_token_trajectory` 做整条对话历史压缩，当前配置中 `context_compaction_enable: false` 默认关闭。

---

## 11. TRACE：目标 Token Log-Prob 变化与回合级信用拆解

**问**：“`turn_rewards` 用目标 token 的 log-prob 变化算‘剩余差距’的对数比，做 K 步折扣回传，末尾回合再加上终局优势。” 怎么计算目标 token 的 log-prob 变化？怎么拆解到每个 assistant 回合？

**答**：

代码在 `src/shopping_grpo/training/grpo/trace.py`（默认关闭，`shopping_trace.enable: false`）。

### 一、怎么拆到每个 assistant 回合（`trace_turn_layout`）

veRL 的 `response_mask` 标出 assistant 生成的 token 为 `1`，tool 返回为 `0`：

```text
response_mask:  1 1 1 1 | 0 0 0 0 0 0 | 1 1 1 | 0 0 0 0 | 1 1 1 1 1
                └ 回合1 ┘ └ tool 返回 ┘ └回合2┘ └tool返回┘ └ 回合3 ┘
```

`trace_turn_layout` 扫描出每个“连续 1（`[assistant_start, assistant_end)`）+ 紧随其后的连续 0（结束于 `prefix_end`）”。`prefix_end` 就是该回合执行完且环境已返回之后的历史截点，得到边界列表 `boundaries = [0, prefix_end_1, prefix_end_2, ...]`（边界数 = 回合数 + 1）。

### 二、怎么算目标 token 的 log-prob（`build_trace_score_batch`）

环境在 `reset` 时提供私有目标商品，`canonical_purchase_target` 将其格式化为固定文本，例如：

```text
最终应购买商品：{"asin":"B0XXXX","options":[...]}
```

为每个边界拼出一条打分样本：

```text
输入 = [任务 prompt] + [response[:boundary]] + [目标文本 token]
```

用**冻结的参考模型**做一次前向，对目标文本 token 求平均对数概率，得到该边界分数 $s_k \le 0$：

$$s_k = \frac{1}{|T|}\sum_{t\in T}\log p_{\text{ref}}(t \mid \text{prefix}_k, t_{<})$$

$s_k$ 越接近 0，说明参考模型在看到前 $k$ 个回合后越确信应该买该目标商品。$N$ 个回合产生 $N+1$ 个分数 $s_0, \dots, s_N$。

### 三、怎么变成每个回合的奖励（`turn_rewards`）

1. **剩余差距**：$\text{gap}_k = -s_k + \epsilon$（$\epsilon = 0.1$，保证大于 0）。
2. **相邻边界的对数比（单回合进展）**：
   $$\delta_k = \ln\!\left(\frac{\text{gap}_k}{\text{gap}_{k+1}}\right)$$
   差距缩小则 $\delta_k > 0$，走偏则 $\delta_k < 0$；全轨迹求和首尾相消为 $\ln(\text{gap}_0 / \text{gap}_N)$。
3. **$K$ 步折扣回传**（`horizon=3`，`discount=0.8`）：
   $$\text{credit}_t = \frac{\sum_{j=0}^{K-1}\gamma^{j}\,\delta_{t+j}}{\sum_{j=0}^{K-1}\gamma^{j}}$$
4. **末尾回合加终局优势**：当窗口到达末尾（`stop == turn_count`）时，叠加：
   $$\text{credit}_t \mathrel{+}= w_{\text{term}} \cdot \gamma^{N - t} \cdot A_{\text{outcome}} \qquad (w_{\text{term}} = 2.0)$$

### 四、映射回 Token（`mixed_token_advantages`）

对第 $k$ 个 assistant 回合的区间 `[start, end)` 内所有 token：

$$A_{\text{token}} = w_{\text{out}} \cdot A_{\text{outcome}} + w_{\text{turn}} \cdot \text{credit}_k = 1.0 \cdot A_{\text{outcome}} + 0.2 \cdot \text{credit}_k$$

tool 返回的 token 优势保持 0（被 mask 屏蔽）。最后 `apply_trace_advantages` 写回 `batch["advantages"]`。

---

## 12. GRPO 是 SFT 吗？常规 GRPO 训练哪些参数？

**问**：GRPO 也是一种 SFT 吗？常规的 GRPO 也是只训练 SFT 部分吗？

**答**：

**GRPO 不是 SFT，常规 GRPO 也不是只训练“SFT 部分”。**

| 对比项 | SFT | GRPO |
|---|---|---|
| 数据来源 | 现成的 teacher 轨迹 | 模型在线与环境交互采样的轨迹 |
| 学习信号 | 模仿学习（token 交叉熵） | 强化学习（组内相对优势 + PPO-clip） |
| 是否需要环境 | 不需要 | 需要环境与奖励 |

- **常规 GRPO**：通常以 SFT 模型为起点，对**全参数**（或 LoRA）做强化学习更新，不存在“只训 SFT 部分”的概念。
- **本项目为何“SFT LoRA → merge → 再建新 LoRA 做 GRPO”**：纯属单卡显存工程取舍。SFT 合并后的 `sft-merged` 是普通完整权重 $W_0 + \Delta_{\text{SFT}}$，GRPO 冻结它并新建一个初始为 0 的全新 LoRA（$\Delta_{\text{GRPO}}$），最终权重等价于 $W_0 + \Delta_{\text{SFT}} + \Delta_{\text{GRPO}}$。
- **先 SFT 再 GRPO 的原因**：GRPO 需要策略本身有一定成功概率才能产生有方差的奖励；先用 SFT 教会工具格式与基础流程，再用 GRPO 优化长程决策。

---

## 13. 延伸讨论（一）：TRACE 是否适用于自动驾驶 Diffusion 轨迹生成？

**问**：这种映射到每个 token 的奖励是不是只适用于有明确目标的过程（比如明确要购买的产品），对于自动驾驶一次生成一条轨迹的 Diffusion 方式是不是不适用？

**答**：

**完全正确，原版 TRACE 直接搬到“Diffusion 一次生成一条轨迹”的自动驾驶规划上确实不适用。**

原因在于原版 TRACE 依赖的两个前提被打破：
1. **没有唯一信息搜集 GT 答案**：自动驾驶是多模态连续控制（左绕、右绕、减速可能都是满分），强行用日志里人类专家那条 GT 算概率会把 RL 退化成模仿学习；而且一次出 6 秒轨迹中间没有“执行→拿环境新信息”的揭露过程。
2. **不是自回归因果前缀**：Diffusion 在 `(N_waypoints, D)` 整张轨迹张量上联合去噪，且难以一次前向直接算出干净轨迹的精确边缘 $\log p_\theta(\tau_0)$。

**自动驾驶 Diffusion + GRPO 里真正的信用分配拆解维度**：
- **维度 A（去噪步轴 $k = K \to 0$）**：将反向去噪看作 $K$ 步 MDP，每步高斯转移 $\log p_\theta(\tau_{k-1} \mid \tau_k)$ 有解析解；可用每步预测干净轨迹 $\hat{\tau}_{0|k}$ 直接送入物理/规则评分器（PDMS），算 $\text{Score}(\hat{\tau}_{0|k-1}) - \text{Score}(\hat{\tau}_{0|k})$。
- **维度 B（物理路点轴 $t = 1 \dots T$）**：单步去噪的对角高斯对数似然天然可拆成各路点之和，能将碰撞/越线惩罚精准归因到事故发生路点及其前面若干路点。

---

## 14. 延伸讨论（二）：0.2s 滚动时域闭环 Diffusion 中 TRACE 的作用与改造

**问**：闭环训练场景下，生成一条轨迹后只拿前 `0.2s` 与环境交互，拿到交互后的新场景再输入模型产生下一条轨迹，这就有了切分。这种闭环训练方式下，TRACE token 的思想有什么帮助？

**答**：

一旦变成**每 0.2s 滚动时域闭环（MPC / Receding-Horizon）**，结构上就和 Multi-turn 购物 Agent **完全同构**：1 个回合 = Diffusion 生成一次轨迹（执行前 0.2s）+ 环境推演 0.2s 返回新场景（10s Episode = 50 个回合）。

此时将 TRACE 拆成两半：

### 1. 可以直接复用且很有帮助的“骨架”
- 10s 闭环有 50 个回合，原始 GRPO 只给整段 Episode 一个总分，会把前 6s 正常驾驶、第 6.2s 激进加塞的罪魁祸首、第 7.4s 必撞前的避险动作混为一谈。
- TRACE 的**免 Critic 信用分配骨架**（势函数差分 $\delta_m$ + $K$ 步折扣前瞻解决驾驶后果延迟 + 混合终局优势）可以直接沿用。
- 映射回 Diffusion：将第 $m$ 个 0.2s 回合的优势 $A_m$ 赋给该回合去噪链的对数转移概率（并可只对实际执行的前 0.2s 路点计入 loss 或按权重衰减，避免对未执行的 5.8s 尾巴错误归因）。

### 2. 需要替换的“打分信号”
闭环中静态 GT 轨迹会因交互漂移而失效，应用自动驾驶天然具备的物理/模型信号替换 `mean_target_log_probs`：
- **方案 1（物理/规则势函数）**：用导航剩余进度 + 安全风险裕度（TTC、中心线偏差），或直接用规则评分器给当前生成的完整未来轨迹评分 $S_m \in [0,1]$。
- **方案 2（等价于 TRACE 的“冻结参考模型局面评估”）**：在每个 0.2s 新状态 $s_m$，用冻结的 SFT Diffusion 参考模型快速确定性推演（1~2 步 DDIM）一条参考轨迹，交给规则评分器得到 $V_{\text{ref}}(s_m)$，令 $\text{gap}_m = 1 - V_{\text{ref}}(s_m) + \epsilon$。局面在第 31 步恶化时 $V_{\text{ref}}$ 断崖下跌，$\delta_{31} \ll 0$ 当场定责。

---

## 15. 延伸讨论（三）：势函数首尾相消会允许“偏离再拉回”刷分吗？

**问**：`∑δ_k = log(g_0 / g_N)` 首尾相消之后，只能看出最开始和结尾的 gaps，模型不就可以“先故意偏离车道再修正回来”反复骗取正的过程奖励吗？

**答**：

恰好相反：**首尾相消恰恰说明它骗不到正的净奖励**——修正回来赚到的正分，已经在故意偏离时提前扣掉了。

### 1. 总账守恒
假设正常行驶 $g = 1$，故意偏离 $g = 10$，再拉回 $g = 1$：
- 偏离：$\delta_t = \ln(1 / 10) \approx -2.30$
- 拉回：$\delta_{t+1} = \ln(10 / 1) \approx +2.30$
- 净和：$-2.30 + 2.30 = 0$（对比只奖励靠近的 $\max(0, \delta_k)$ 才会净赚 $+2.30$ 导致刷分）。

### 2. 单步账（`horizon=3, discount=0.8`）
- **第 $t$ 步（在车道中央选择偏离）**：
  $$\text{credit}_t = \frac{1.0\times(-2.30) + 0.8\times(+2.30) + 0}{2.44} \approx -0.19 < 0$$
  因为 $\gamma = 0.8 < 1$，偏离当步永远拿到负优势，策略梯度会抑制 $\pi(\text{偏离} \mid \text{在中央})$。
- **第 $t+1$ 步（已偏离选择拉回）**：
  $$\text{credit}_{t+1} = \frac{1.0\times(+2.30)}{2.44} \approx +0.94 > 0$$
  强化 $\pi(\text{拉回} \mid \text{已偏离})$——这正是期望行为（别乱偏，真偏了赶紧拉回）。

### 3. 真实的工程注意事项
单靠位置势函数差分，对“画龙”的惩罚偏轻（且未包含时间、横向加速度、加加速度 jerk 等**不可逆物理代价**）。工程上应拆分：
- **进度/位置类** $\to$ 用势函数差分（首尾相消防刷分）；
- **不可逆代价**（耗时、舒适度/jerk、擦碰）$\to$ **不做差分**，直接累加进每步代价或终局奖励。这样“先偏再回”势函数净值 0 + 舒适度扣分 = 实打实净亏。

---

## 16. 延伸讨论（四）：如何在 Diffusion 中只对前 0.2s 路点计入 Loss / 衰减权重？

**问**：怎么做到“只对被执行的前 0.2s 路点对应的噪声维度计入 loss，或者按执行权重衰减”？

**答**：

因为反向去噪单步是**对角高斯** $\mathcal{N}(\tau_{k-1}; \mu_\theta(\tau_k, k, c), \sigma_k^2 I)$，联合对数概率天然按路点 $t$ 拆解：

$$\log p_\theta(\tau_{k-1} \mid \tau_k, c) = \sum_{t=1}^{T}\left(-\frac{\|\tau_{k-1, t} - \mu_{\theta, t}(\tau_k, k, c)\|^2}{2\sigma_k^2} - \frac{D}{2}\log(2\pi\sigma_k^2)\right)$$

只对坐标维度 $D$ 求和、保留路点维度 $T$，得到形状 `[B, K, T]` 的 `log_prob`（与 LLM 的 `[B, seq_len]` 完全对应）。

构造路点权重 `w`（如 10Hz 下前 0.2s 为前 2 个点：硬 Mask `[1, 1, 0, ..., 0]` 或指数衰减权重），做逐路点 PPO-clip：

```python
# log_prob_new, log_prob_old: [B, K, T]
# adv: [B, 1, 1],  w: [1, 1, T]
ratio = torch.exp(log_prob_new - log_prob_old)
clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
surr = -torch.minimum(ratio * adv, clipped_ratio * adv)
ppo_loss = ((surr * w).sum(dim=-1) / (w.sum() + 1e-8)).mean()
```

- **前向不变**：去噪网络仍输入/输出完整 6.0s 轨迹，`w` 仅控制反向梯度；闭环里每一段 0.2s 都在它作为头部被执行的那一拍获得监督。
- **防尾部漂移（Tail Drift）**：由于 DiT/UNet 路点间共享权重且互相 Attention，若 5.8s 尾巴长期完全无约束可能变形并反噬前 0.2s。实战常用：**PPO Loss 按 `w` 算前 0.2s（或衰减权重），同时对全 6.0s 路点加到冻结 SFT 参考模型的解析高斯 KL 惩罚**，保住长时域规划连贯性。

---

## 17. 延伸讨论（五）：为何用冻结 `ref` 模型算 `gap`，公式为何是 `1 - V_ref + ε`？

**问**：为什么用 `ref` 模型来计算 `gap`？`gap` 的计算公式为什么是 `1 - V_ref(s_m) + ε`？

**答**：

### 1. 为什么必须用冻结的 `ref` 模型
1. **防止尺子漂移与 Reward Hacking**：正在训练的 $\pi_\theta$ 自己当裁判会标准漂移，甚至故意压低当前步、拉高下一步来刷分。冻结 `ref` 是一把固定刻度的尺子。
2. **解耦“状态价值”与“采样探索噪声”**：$\pi_\theta$ 在 rollout 时带随机噪声，不能把采样抖动误判成状态危险。冻结 `ref` 用 1~2 步确定性 DDIM 推演，把每个物理状态 $s_m$ 映射到唯一确定值 $V^{\pi_{\text{ref}}}(s_m)$（“此刻交给稳健 SFT 老司机接管还有多稳”）。
3. **免训练 Critic**：直接复用 GRPO 已有的冻结 `ref` 模型 + 规则评分器，零额外价值网络训练成本。（后期 $\pi_\theta$ 超越 `ref` 时，因 `outcome_weight=1.0` 主导、`turn_weight=0.2` 辅助，不会锁死上限。）

### 2. 为什么公式是 `1 - V_ref(s_m) + ε`
为对接 $\delta_m = \ln(\text{gap}_m / \text{gap}_{m+1})$：
1. **`1 - V_ref`**：将 $[0, 1]$ 得分（满分 1）翻转为“离满分的剩余风险/差距”（理想值 0），对应原版购物 TRACE 里的 `-s_k`。
2. **`+ ε`（如 0.1）**：防 $V_{\text{ref}}=1$ 时除零 / $\ln 0$，同时抑制高分区微小抖动（如 `0.99 -> 0.999`）被比值无限放大。
3. **外层对数比**：衡量“剩余风险按比例消除了多少”——从良好精修到极稳（剩余风险砍半）奖励高，而从安全突然制造隐患惩罚极重。若评分刻度本就线性，也可直接替换为线性差分 $V_{\text{ref}}(s_{m+1}) - V_{\text{ref}}(s_m)$。

---

## 18. 延伸讨论（六）：撞车轨迹里“不加塞”与“全力避险”在 GRPO 下是否相悖？

**问**：这样可能确实能学到不应该加塞和全力避险，但如果用 GRPO，这两种优势其实是相悖的，模型真能同时学到吗？

**答**：

**单靠一条撞车轨迹 + 原版 `GRPO + trace.py`，两者确实打架！**

在撞车轨迹上，终局优势 $A_{\text{outcome}}$ 是强负值（如 `-1.5`）：
- **第 31 步（激进加塞）**：$A_{\text{outcome}} < 0$ 且 $\delta_{31} \ll 0 \implies$ 双重负优势，**“不加塞”能学到**。
- **第 37 步（撞前全力刹车）**：尽管 $\delta_{37} \approx 0$，但 $A_{37} = 1.0 \cdot A_{\text{outcome}} + 0.2 \cdot \text{credit}_{37}$ 依然顶着全局负分；若照搬 `trace.py` 针对购物设计的 `terminal_weight = 2.0` 重罚末尾，第 37 步反而会挨比第 31 步更重的负优势，**被冤枉抑制**。

从策略函数 $\pi(a \mid s)$ 看，两种能力本身不矛盾（触发状态不同：$s_{31}$ 正常路况 vs $s_{37}$ 濒危路况）；矛盾的是**试图用一条从头跑到尾的失败轨迹同时教两件事**。

**同时学会两者的三个工程解法**：
1. **分组分工**：正常起点分组学“不加塞”；高危边界场景或从濒危状态 $s_{35}$ 做**树状分叉采样**，让“全力刹车”在危局组内因未撞/轻擦拿**正优势**，专门学“全力避险”。
2. **连续碰撞烈度惩罚**：把“撞 = -1”细化为按撞击速度/动能连续扣分，即便全组必撞，拼命刹到轻擦的轨迹减均值后仍拿正优势。
3. **适配物理惯性改造 `trace.py`**：去掉重罚末尾的 `terminal_weight`；当 $V_{\text{ref}}(s_m)$ 跌穿不可逆阈值时，降低历史遗留撞车 `A_outcome` 的权重，只保留降速减损的局部信号。

---

## 19. 延伸讨论（七）：滑动窗口 `-0.60 / -0.15` 的计算与四步和为 0 的原因

**问**：“它前面的 $t-1, t-2$ 步也会因为窗口扫到 `-2.30` 分别拿到 `-0.15` 和 `-0.60`” 是怎么计算的？“这 4 步的 credit 加起来 `−0.60 − 0.15 − 0.19 + 0.94 = 0.00`” 是为什么？

**答**：

### 1. 逐项计算

窗口公式（`horizon=3, discount=0.8`，分母 $1 + 0.8 + 0.64 = 2.44$）：

$$\text{credit}_k = \frac{1.0\,\delta_k + 0.8\,\delta_{k+1} + 0.64\,\delta_{k+2}}{2.44}$$

序列 $\delta$ 为 `[..., 0, 0, -2.30 (第t步), +2.30 (第t+1步), 0, 0, ...]`：
- **第 $t-2$ 步**，窗口 `[0, 0, -2.30]`：$(0.64 \times (-2.30)) / 2.44 = -1.472 / 2.44 \approx -0.60$
- **第 $t-1$ 步**，窗口 `[0, -2.30, +2.30]`：$(0.8 \times (-2.30) + 0.64 \times 2.30) / 2.44 = -0.368 / 2.44 \approx -0.15$
- **第 $t$ 步**，窗口 `[-2.30, +2.30, 0]`：$(1.0 \times (-2.30) + 0.8 \times 2.30) / 2.44 = -0.460 / 2.44 \approx -0.19$
- **第 $t+1$ 步**，窗口 `[+2.30, 0, 0]`：$(1.0 \times 2.30) / 2.44 = +2.300 / 2.44 \approx +0.94$

### 2. 为什么和严格为 0

对轨迹中间（不碰头尾边界）的任意 $\delta_m$，它恰好被长度为 3 的窗口扫到 3 次，系数分别是 $\frac{0.64}{2.44}$、$\frac{0.80}{2.44}$、$\frac{1.00}{2.44}$，三者之和为：

$$\frac{0.64 + 0.80 + 1.00}{2.44} = 1$$

滑动窗口只是把每个 $\delta_m$ 按 `0.64 : 0.8 : 1.0` 拆成三份分给自己和前两步，总量守恒。因此 4 步之和等于 $\delta_t + \delta_{t+1} = -2.30 + 2.30 = 0$。（仅在紧贴轨迹首尾边界处，因窗口截断会略微偏离 0，但符号性质不变。）

---

## 20. 延伸讨论（八）：避免穷举长尾事故数据——泛化能力更强的路线

**问**：如果靠高危场景分组训练，是不是就需要各种场景的数据？总有各种场景是没有数据的，有没有泛化能力更强的方式？

**答**：

靠人工穷举长尾事故数据确实走不通。真正强泛化靠以下四个层次的组合：

1. **训练期自产危局（不靠人工收集）**：
   - **在线树状分叉（Tree-GRPO）**：平时在日常地图里跑闭环，策略只要探索中踩坑进了险境 $s_{35}$，仿真器立刻回滚快照到 $s_{35}$ 原地分叉对比，自己踩的坑当场变避险教材。
   - **对抗式交通流 / 域随机化**：扰动 NPC 的速度、切入时机，或训练对抗 NPC 专门沿着当前策略的薄弱点自动制造无限新危局。
2. **表征层泛化（学物理避障，不背语义模板）**：
   - 将感知统一抽象到 **BEV Occupancy / Occupancy Flow + 相对速度 + 可行驶边界**。无论出现的是从未见过的异形车还是路边散落物，在物理时空里都统一为“占据体素快速逼近”，学到的是通用的时空避障法则。
3. **Diffusion 独有杀手锏——推理期计算（Test-Time Search & Guidance）**：
   - **Best-of-N 物理重排**：Diffusion 并行采 $N$ 条多样化候选轨迹（急刹、左绕、右绕等），用轻量物理碰撞检测器或 World Model 现场打分选最安全的一条，不依赖训练记忆。
   - **去噪期梯度引导（Classifier / Cost Guidance）**：每步去噪直接把物理防碰撞势能的负梯度 $-\nabla_{\tau_k} J(\hat{\tau}_{0|k})$ 叠加到均值上，由物理公式直接把轨迹从未知障碍物中“推”出来。
4. **系统级底线兜底（Safety Shield / CBF）**：
   - SFT + 闭环 GRPO 负责 99% 的常规博弈与类人交互；底层用控制障碍函数（CBF）/ 碰撞包络滤波器 / 规则 AEB 做物理安全底线投影，兜住极端 OOD 死局。
