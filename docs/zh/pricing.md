# 价格与费用显示

markitai 按模型用掉的 token 数和随包附带的公开价格表报告每次转换的费用——**并非账单发票**（计价不发起任何网络请求）。**没有审核过价格**的模型，其请求会被计数，但费用是**未知**，而不是 `$0`：显示的费用只是已知的那部分（有价格的请求），总额会标明不完整（`! Cost is incomplete: …`）。

| 模型 | 价格 |
|-------|-------|
| 价格表里的 OpenAI、Anthropic、Gemini 和 DeepSeek 模型，使用服务商官方默认地址 | 按下方价格表 |
| OpenRouter（非 BYOK 模型） | OpenRouter 上报的 `usage.cost`（BYOK 保持未知） |
| 你自己的服务器（`ollama/`、`ollama_chat/`、`lm_studio/`、`hosted_vllm/`、`llamafile/`、`docker_model_runner/`、`lemonade/`、`xinference/`、`oobabooga/`） | `$0`，地址不限 |
| 网关或代理（带 `api_base` 的 `openai/`、`openai_like/`、`litellm_proxy/`）、Bedrock、Vertex AI、区域数据驻留地址（`us.`/`eu.` OpenAI、仅限美国的 Anthropic）、其他服务商 | 未知 |
| 订阅（`claude-agent/`、`copilot/`、`chatgpt/`、`cursor-agent/`、`agy/`） | 未知：按你的套餐计费 |

要得到费用：

- **使用价格表里的模型**，例如[默认模型](./configuration.md#defaults-markitai-picks-for-you)。
- **去掉自定义的 `api_base`**（代理或中转）：它的价格不是服务商的价格。
- **服务商返回的模型与请求的不同时**，在 `litellm_params.model` 中写明确切的模型名。
- **升级 markitai**，新版本可能已收录该模型。

markitai 没有设置自己价格的选项。费用显示在汇总、`--json`、`-f json`、批量报告、网页工作台和 MCP 结果中，并附带 `pricing`（`priced_requests`、`unpriced_requests`、`cost_status: "complete" | "partial" | "unknown"`、`pricing_snapshots`）。Cloudflare 外部费用不计入 LLM 费用小计。

## 费用上限

`llm.max_cost_per_document_usd`（`0`：不限）在一个文档的已知费用超过上限后，停止它后续的请求。设了上限时，价格未知的模型（包括订阅）在发送任何内容之前就会被拒绝。已经在进行的请求仍会完成，所以一个文档最终可能略超上限。Provider Batch 提交（`--llm-batch`）拒绝启用费用上限，`--llm-batch-collect` 则允许。`llm.max_requests_per_document`（`50`）对所有模型都有效。

## 审核价格表

源自经审校的服务商公开定价（`licenses/pricing/provenance.json`、`source-rows.json`、`LiteLLM-LICENSE`）。以下费率单位均为 **美元 / 百万 token**（标准档；OpenAI 与 Anthropic 的 Batch API 按 **50%** 计价），且仅适用于官方默认端点（`api.openai.com`、`api.anthropic.com`、`generativelanguage.googleapis.com`、`api.deepseek.com`、`openrouter.ai`）：

<details>
<summary>价格明细表与服务商计费口径</summary>

| 模型系列 | 输入 | 缓存读取 | 输出 | 缓存写入 | 说明 |
|---|---:|---:|---:|---:|---|
| OpenAI `gpt-6-astra` | 10 / 20 | 1 / 2 | 50 / 75 | 12.50 / 25 | 提示词 `> 272K` 时用第二档 |
| OpenAI `gpt-6.1-sol` | 2 / 4 | 0.10 / 0.20 | 10 / 15 | 2.50 / 5 | `> 272K` |
| OpenAI `gpt-6-sol` | 2 / 4 | 0.20 / 0.40 | 10 / 15 | 2.50 / 5 | `> 272K` |
| OpenAI `gpt-6-luna` | 0.10 / 0.20 | 0.01 / 0.02 | 0.50 / 0.75 | 0.125 / 0.25 | `> 272K` |
| OpenAI `gpt-5.6-sol`、`gpt-5.6` | 4 / 8 | 0.40 / 0.80 | 20 / 30 | 5 / 10 | `> 272K` |
| OpenAI `gpt-5.6-terra` / `-luna` | 2/4 · 0.20/0.40 | 0.20/0.40 · 0.02/0.04 | 12/18 · 1.20/1.80 | 2.50/5 · 0.25/0.50 | `> 272K` |
| OpenAI `gpt-4.1` / `-mini` / `-nano` | 2 · 0.40 · 0.10 | 0.50 · 0.10 · 0.025 | 8 · 1.60 · 0.40 | 同输入 | 含 `-2025-04-14` 快照 |
| Anthropic `claude-fable-5-1` / `-5` | 10 | 0.25 / 1 | 50 | 12.50 / 20 (5m/1h) | 1M 上下文 |
| Anthropic `claude-opus-5-5` | 4 | 0.20 | 20 | 5 / 8 | 1M 上下文 |
| Anthropic `claude-opus-5`、`-4-8`、`-4-7`、`-4-6`、`-4-5` | 5 | 0.50 | 25 | 6.25 / 10 | 4.5 上限 200K |
| Anthropic `claude-sonnet-5-5`、`-5` | 2 | 0.10 / 0.20 | 10 | 2.50 / 4 | 1M 上下文 |
| Anthropic `claude-sonnet-4-6`、`-4-5` | 3 | 0.30 | 15 | 3.75 / 6 | 4.5 上限 200K |
| Anthropic `claude-haiku-5-5` | 0.10 / 0.50 | 0.01 / 0.05 | 0.50 / 2.50 | 0.125/0.20 · 0.625/1 | 提示词 `> 100K` 时用第二档 |
| Anthropic `claude-haiku-4-5` | 1 | 0.10 | 5 | 1.25 / 2 | 上限 200K |
| Gemini `3.5-flash-lite` / `3.1-flash-lite` | 0.30 / 0.25 | 0.03 / 0.025 | 2.50 / 1.50 | — | 付费标准档 |
| Gemini `3.8-flash`、`3.6-flash`、`flash-latest` | 0.75 | 0.075 | 3.75 | — | 有效至 2026-12-31 |
| DeepSeek `deepseek-flash` / `v4-pro` | 0.30/0.15 · 1.32/0.66 | 0.006/0.003 · 0.044/0.022 | 1.20/0.60 · 3.96/1.98 | — | 峰时（北京时间周一至五 09–12、14–18）/ 谷时 |
| OpenRouter（任意非 BYOK 模型） | 上报的 `usage.cost` | — | — | — | BYOK（`is_byok: true`）不计价 |

- **OpenAI：** 从 prompt tokens 中扣除缓存读取和缓存写入（GPT-5.6+ 按 `1.25×`）；推理 token 已含在输出 token 中。
- **Anthropic：** 基础输入不含缓存读写；缓存写入需匹配 5 分钟 / 1 小时 TTL 分项；思考 token 计入输出；服务端工具请求不计价。
- **Gemini：** 思考 token（`total_tokens - prompt - completion`）按输出计价。
- **DeepSeek：** 区分缓存命中与未命中输入 token；峰谷计价要求请求起止位于同一时段且命中已知节假日日历。

</details>
