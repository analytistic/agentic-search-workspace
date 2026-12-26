# ISP · 检索器训练和评测

ISP 从搜索 Agent 的多轮轨迹构建训练数据，在固定文档索引上适配查询编码器。**[研究记录](RESEARCH.md)** 汇总了对照实验、文档级信用分配、POMDP 建模与下一组实验。

| 任务 | 入口 |
| --- | --- |
| 运行搜索和浏览、保存轨迹 | [eval.py](src/isp/eval.py) · [agentworker.py](src/isp/agentworker.py) · [harness.py](src/isp/harness.py) |
| 加载语料、向量索引、检索服务 | [retriever.py](src/isp/retriever.py) · [server.py](src/isp/server.py) |
| 观察任务、并发和重试 | [dashboard.py](src/isp/dashboard.py) |
| 构建训练集、划分五折 | [lrat_data.py](src/isp/lrat_data.py) · [cv5.py](src/isp/cv5.py) |
| 训练与离线评测 | [finetune.py](src/isp/finetune.py) · [adapter.py](src/isp/adapter.py) · [retriever_bench.py](src/isp/retriever_bench.py) |
| 实验脚本 | [experiments/](experiments/) |

**主实验计划**　使用 InfoSeekQA 和 Wiki 语料采集轨迹并训练检索器，在 InfoSeek-Eval 上做同域评测，再将锁定的查询编码器迁移至 BrowseComp-Plus 做跨域评测。详见[研究记录第 5 节](RESEARCH.md#5-下一组实验)。下列命令复现已有的 BrowseComp-Plus 同域实验。

## 1. 安装与检查

以下命令都在仓库根目录执行。新环境按 [pyproject.toml](pyproject.toml) 使用 Python 3.13 或更高版本。建议为推理服务单独准备环境。

```bash
uv sync --project isp --frozen
source isp/.venv/bin/activate
python -m unittest discover -s isp/tests -v
python -m isp.eval --help
```

依赖锁文件见 [uv.lock](uv.lock)。测试无需模型和外部推理服务。Git 只跟踪源码、脚本和说明，`data/` 下的实际数据、`runs/`、模型权重和 `.env` 留在实验机器上。

## 2. BrowseComp-Plus 数据

默认布局如下。若已有数据，可直接检查路径，避免重复下载。

```text
data/
├── browsecomp_plus/
│   ├── raw/corpus/                  # Parquet 分片，含 docid 和 text
│   └── processed/
│       ├── queries.jsonl             # 每行含 query_id、query、answer
│       ├── qrels_evidence.txt
│       ├── qrels_gold.txt
│       └── qrels_negative.txt
└── isp/
    ├── models/
    │   ├── Qwen3-Embedding-0.6B/
    │   └── LRAT-Qwen3-Embedding-0.6B/  # 可选，仅用于额外对照
    └── indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/
        └── corpus.*.pkl
```

- [原始数据下载脚本](../data/browsecomp_plus/download.sh) 固定了题集和语料的版本，只负责下载。题目和标注的读取方式见 [BrowseComp-Plus 官方说明](https://github.com/texttron/BrowseComp-Plus)。可用 `git submodule update --init third_party/BrowseComp-Plus` 获取配套脚本。
- `queries.jsonl` 使用可读的题目和答案。三份 qrels 分别从 `evidence_docs`、`gold_docs`、`negative_docs` 的文档 ID 生成，每行四列 `query_id 0 docid 1`。负例文件里的 1 表示属于该负例集合。缺少任何一份时请勿报告对应指标。
- 用 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) 搭配 [Tevatron 预建索引](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes) 中同型号的 4 个分片。仅加载可信来源的索引和模型文件。

先做 4 题纯检索检查，此步骤不调用 LLM。

```bash
export ISP_MODEL_PATH=data/isp/models/Qwen3-Embedding-0.6B
export ISP_INDEX_GLOB='data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl'
export ISP_CORPUS_PATH=data/browsecomp_plus/raw/corpus
python -m isp.retriever_bench --models base="$ISP_MODEL_PATH" --limit 4
```

## 3. 接入推理服务

以下示例假定已有一个可用的 [OpenAI 兼容服务](https://docs.sglang.io/docs/basic_usage/openai_api_completions)。地址和模型名应与服务端一致。`local-30b` 是示例别名。若已有 `.env`，请先检查通用和供应商专用的 URL 与凭据配置，避免运行时重新路由至其他服务。密钥仅保存在本机。

```bash
export ISP_LLM_BASE_URL=http://127.0.0.1:30000/v1
export ISP_LLM_MODEL=local-30b
export ISP_LLM_API_KEY=EMPTY  # 仅适用于无需鉴权的本机服务
export ISP_HARNESS=auto
export ISP_LLM_RPM=120
python -m isp.eval --llm-kind openai --limit 4 --workers 1 \
  --batch-size 2 --max-concurrency 2 --max-turns 50 \
  --max-tokens 16384 --out runs/smoke_local_30b
```

检查 `runs/smoke_local_30b/trajectories.jsonl` 中的 `search`、`browse`、推理记录和最终答案。当前工具解析支持文本 JSON、HY XML 和 DeepSeek DSML。新模型需要验证其输出模板。若推理服务占用全部 GPU，可先设 `ISP_DEVICE=cpu` 运行检索，训练前再切换设备。

`--max-concurrency` 是每个 worker 的并发上限，`--rpm` 是全局请求速率上限。先跑通低并发，再比较不同并发下的完成率和吞吐。换 LLM、数据切分或检索器时使用独立的实验目录，避免 `--resume` 复用其他配置的轨迹。

## 4. 复现 BrowseComp-Plus 同域实验

以下流程沿用研究记录中的固定路径。开始新一组实验前请保留旧的 `runs/`，使用单独的工作目录。Base 和在线评测会调用推理服务，数据构造也会请求裁判。离线检索评测无需调用 LLM。

```bash
# 采集 Base 轨迹，默认只运行 Base
bash isp/experiments/run_baselines_830.sh base

# 生成折划分、裁判结果与折内权重
python -m isp.lrat_data --n-folds 5 --seed 2025 \
  --subq-embs-path runs/cv5_830/base_subq_embs.pt

# 统计跨轮文档重叠，随后进行查询塔全参训练和离线评测
python isp/experiments/audit_credit.py
python isp/experiments/run_compare.py
python isp/experiments/run_pareto_qa616.py

# 用两个 3e-6 检查点在 fold0 的留出题上重新运行 Agent
bash isp/experiments/eval_fold0.sh val
```

| 产物 | 默认位置 |
| --- | --- |
| Base 轨迹和评测 | `runs/bc_base_830/{trajectories.jsonl,summary.json}` |
| 题目划分和样本 | `runs/cv5_830/folds.json`、`runs/cv5_830/data/fold*/lrat_filtered_valid.jsonl` |
| 裁判缓存 | `runs/cv5_830/data/lrat_judge_cache.jsonl` |
| 离线四组、网格对照 | `runs/fold0_valid_fullft/{comparison_report.json,pareto_qa616_report.json}` |
| 在线配对统计 | `runs/fold0_valid_fullft/online_eval_summary.json`，各模型检索指标见对应的 `eval_*/summary.json` |

[run_compare.py](experiments/run_compare.py) 会重新训练四个检查点。[run_pareto_qa616.py](experiments/run_pareto_qa616.py) 可独立运行，会复用已存在的检查点及评测报告。`eval_fold0.sh all` 可在相同配置下补跑全量题目，其中包含训练题，必须分区统计。`run_baselines_830.sh all` 是另一条可选流程，依赖官方 LRAT 模型并包含多轮微调，不能用它替代上述留出折评测。

研究记录中的具体样本数来自当时采集的 Base 轨迹、裁判缓存和划分。重新采集或更换 LLM 会改变数量。脚本中的 `616`、`166` 等名称沿用该次实验，引用结果前应核对报告内的实际 `n`。这些脚本生成的模型仅用于同域分析，不作为跨域主实验的起点。
