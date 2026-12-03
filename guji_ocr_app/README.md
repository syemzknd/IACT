# 古籍图片识别与翻译（guji_ocr_app）

本地优先：**识别只使用本机开源模型**（BiMai-HunyuanOCR-1.5-Caoshu 行草专用，llama.cpp CPU 可跑），
不调用任何云端视觉 API。DeepSeek API 仅在 `--correct` / `--translate` / 分歧字裁决时使用，可完全关闭。

面向竖排、行书/草书古籍扫描页：输出逐列文本、结构化 JSON，并可对照人工基准计算字准确率；
可选做「句读 → 白话翻译 → 忠实性自检」，以及用已知版本原文做检索式对齐。

> 项目当前状态、模型对比与后续计划见根目录 [`PROGRESS.md`](../PROGRESS.md)。

---

## 1. 取舍与现状（先读）

- 识别使用 **BiMai-HunyuanOCR-1.5-Caoshu**（行草专用，Q4 338MB + 视觉塔 951MB），llama.cpp CPU；
  逐列裁剪 + Lanczos 高清缩放 + 专用模型，单页约 26 秒（模型已加载后）。
- 想要更高精度，按代价从低到高：提供已知版本原文做 `source` 对齐 → 有 NVIDIA GPU 的机器 → 更高精度专用模型/微调。
- 仓库早期报告的 **96.18%** 是云端 `qwen3-vl-plus` 的成绩，与本地方案不可直接对比，仅作历史基线保留。

本机 CPU（Ryzen 7 4800U，15GB 内存）实测，**同一份两页行草样本**：

| 方案 | 图1 | 图2 | 合计 | 用时/页 | 结论 |
|---|---:|---:|---:|---:|---|
| **BiMai + Qwen3B + 证据校勘（当前默认）** | **100.00%** | **100.00%** | **100.00%** | 25–90s* | 参考对齐 + 跨列短语 + 字形模板 + 文本复核 |
| BiMai + Qwen2.5-VL 3B（ensemble，仅 OCR） | **94.05%** | **100.00%** | **96.82%** | 30–90s* | 双模型 + 专名硬证据 |
| BiMai 单模型（+DeepSeek） | 91.67% | 90.41% | 91.08% | 26s | 行草专用，单模型基线 |
| `qwen2.5vl:3b` 单模型 | 91.67% | 89.04% | 90.45% | 37–50s | 通用 VLM |
| `qwen2.5vl:7b` | 83.33% | 86.30% | 84.71% | 198–249s | 译文看似通顺，但把生僻字改成常用字 |
| `qwen3-vl:4b-instruct` | 82.14% | 87.67% | 84.71% | 51–152s | 更慢，无优势 |
| 云端 `qwen3-vl-plus`（历史） | 98.81% | 93.15% | 96.18% | — | 已停用，仅作参照 |

- 完整对比：`out/模型对比/对比报告.md`；双模型输出：`out/ensemble_final/`；100% 复跑：`out/final_100b/`。
- \* 首次加载、或两模型争 CPU 时，单页会到 2–4 分钟（实测图1 回归 214s、图2 143s）。
- 双模型策略：**以 BiMai 为底**；两模型分歧不直接投票，而是用专名/固定短语/异体字做硬证据纠错；
  Qwen 3B 只用于补 BiMai 的漏字（如「以」），不做替换，避免把 BiMai 正确的字改错。
- **证据校勘层**（`collate.py`，默认开启）在 OCR 之后按证据强弱合议，改字必须至少两票：
  - 参考原文长上下文：關/開、其/長（《晚晴簃詩匯》吴观礼条，`references/`）；
  - 跨列固定用語缺字：補「以」（「賦詩以弔」），不依赖整页 VLM 输出；
  - 文言 bigram 提名 + 字体模板三票：嘗/當；
  - 固定搭配 PMI：嗟/嘆（「嗟乎」PMI 7.14）；
  - 独立文本模型复核 + 简繁复杂度 veto：拒绝页2的「諷→風」「入→人」误改；
  - 证据不足一律弃权，并在 `*.json` 的 `collation` 里记录每一处改动与拒绝理由。
- 图1 原剩 5 错（關/開、其/長、嗟/嘆、嘗/當、脱「以」）已全部由上述证据解决；图2 保持 100%。
  本样本 157 字、CER 0.00%，但这不是通用保证：未知书籍仍需参考原文或人工校勘。
- 保留 BiMai（1.2GB）+ Qwen2.5-VL 3B（3.2GB）；7B/4B 已删除。两模型可同时驻留，内存约 4.4GB。
- **7B 的高忠实度是陷阱**：它倾向把生僻字改成常用字（盦→金、圭→去、其→故/世），
  忠实度 80.7、估计准确率 95.41%，实际只有 85.35%，疑误召回仅 21–33%。
- 高清化实测：BiMai 的 Lanczos 列图缩放（官方预处理）速度更快、精度不变；
  额外 ESPCN 超分不稳定（图1 9→6 错，图2 7→8 错）且慢约 3 倍，**默认关闭**，需要时用 `--superres`。
- 同一页重复运行会有波动（采样与裁决差异）；请以自己的 `eval` 为准。
- 有《晚晴簃詩匯》这类已知版本原文时，`source.dir` 对齐比任何模型都可靠。

---

## 2. 安装

### 2.1 Python 依赖

```powershell
pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"
```

### 2.2 本地专用模型（BiMai + llama.cpp）

BiMai-HunyuanOCR-1.5-Caoshu 是行草专用模型（Tencent Hunyuan Community License），
Q4 主模型 338MB + F16 视觉塔 951MB，llama.cpp CPU 可跑。

```powershell
# 1) 安装 llama.cpp（需要支持 hunyuan_vl 的版本，b11103+）
winget install --id ggml.llamacpp -e

# 2) 下载模型文件到 .tools\bimai\
pip install huggingface_hub hf_transfer
$env:HF_HUB_ENABLE_HF_TRANSFER = "1"
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('kinyeah/BiMai-HunyuanOCR-1.5-Caoshu','BiMai-HunyuanOCR-1.5-Caoshu-Q4_K_M.gguf',local_dir='.tools/bimai')"

# 视觉塔用 ModelScope 的 HunyuanOCR-1.5 基座 mmproj（国内更快）
powershell -File guji_ocr_app/tools/fetch_model.ps1 `
  -Url "https://modelscope.cn/models/prithivMLmods/HunyuanOCR-1.5-GGUF-Updated/resolve/master/HunyuanOCR.mmproj-f16.gguf" `
  -OutFile ".tools/bimai/mmproj-hunyuan-base-f16.gguf" -Chunks 8 -Size 997235744

# 3) 启动 BiMai 服务（别名 bimai，端口 8800）
powershell -File guji_ocr_app/tools/start_bimai.ps1

# 4) 第二模型：Ollama + Qwen2.5-VL 3B（端口 11434）
$env:OLLAMA_MODELS = "D:\project\ocr识别中国古籍\.ollama_models"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE = "10m"
& <ollama目录>\ollama.exe serve
& <ollama目录>\ollama.exe pull qwen2.5vl:3b

# 5) 确认
curl.exe http://127.0.0.1:8800/v1/models
curl.exe http://127.0.0.1:11434/api/tags
```

`config.yaml` 默认已是：

```yaml
ocr:
  engine: ensemble
  base_url: http://127.0.0.1:8800/v1   # BiMai
  model: bimai
  second_base_url: http://127.0.0.1:11434/v1   # Qwen 3B
  second_model: qwen2.5vl:3b
  bimai_long_side: 2000   # 列图 Lanczos 高清缩放
```

只要单模型时把 `engine` 改为 `bimai`（仅 BiMai）或 `openai`（仅 3B）；
三者共用同一套版面、专名证据、插入裁决与翻译流程。

### 2.3 DeepSeek（可选）

只有校勘/翻译/文本裁决会用到，密钥从环境变量读取：

```powershell
$env:DEEPSEEK_API_KEY = "..."
```

不设置时，识别仍可运行，只是不做文本裁决与翻译。

---

## 3. 用法

```powershell
# 识别单张图片或整个目录
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result

# 保存增强图 / 打开 DeepSeek 校勘 / 翻译校验
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result --keep-preprocessed
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result --correct
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result --translate

# 用已知版本原文做对齐约束（按页名匹配 txt）
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result --source-dir sources

# 对已有识别结果补做翻译校验
python -m guji_ocr_app translate out/result -o out/zh_translation

# 与人工基准比对字准确率（含形近/其他替换、多字、脱字分类）
python -m guji_ocr_app eval --gt guji_ocr_app/ground_truth --pred out/result \
    --report out/result/评估报告.md

# 检验翻译校验信号是否反映真实准确率
python -m guji_ocr_app eval-translation --gt guji_ocr_app/ground_truth \
    --pred out/zh_translation --report out/zh_translation/校验报告.md

# 可选：从古籍语料构建字符 bigram 语言模型（离线裁决用）
python -m guji_ocr_app build-lm --corpus corpus.jsonl --cache guji_ocr_app/.cache/lm_bigram.json.gz
```

输出结构：

```
out/result/
├── 1.txt                 # 最终文本（每列一行，繁体）
├── 1.json                # 列文本、列坐标、各视角结果、共识与裁决记录
├── 1.corrected.txt       # --correct 时生成
├── 1.verified.txt        # 翻译疑误字经文本裁决后确实改动时生成
├── 1.recheck.json        # 疑误字裁决明细
├── 1.translation.txt     # 句读 + 白话译文 + 通顺度 + 疑误字 + 忠实性
├── 1.translation.json
└── preprocess/           # --keep-preprocessed 时保存增强图
```

---

## 4. 流程

```
图片
 ├─ 预处理：灰度 → 纠偏 → 去噪 → CLAHE；按 max_side 限尺寸（CPU 友好）
 ├─ 版面分析：光照归一化 + 自适应二值化 + 投影 → 竖排列、列坐标
 ├─ 本地专用 OCR：BiMai-HunyuanOCR 逐列识别；列图 Lanczos 高清缩放（bimai_long_side）
 │               可选 superres（默认关：本样本上 ESPCN 不稳定且慢）
 ├─ 双模型 ensemble：Qwen2.5-VL 3B 整页识别；以 BiMai 为底，专名/固定短语/异体字
 │               做硬证据纠错；3B 只补 BiMai 漏字，不做替换，避免过度纠错
 ├─ 分歧裁决：verify.engine=deepseek 时，用候选字 + 上下文做文本裁决；
 │            也可用本地字符 bigram（lm）或本地 VLM（openai）做视觉复核
 ├─ 可选来源对齐：已知版本原文存在时，长匹配窗口内的差异直接作为强约束
 ├─ 证据校勘（collate，默认开）：
 │    文本/参考原文/LM 提名 → 跨列固定用語补字 → 字体模板三票 →
 │    复杂度 veto（防丢偏旁）→ 独立文本模型复核 → 证据不足弃权
 ├─ 繁简归一：OpenCC s2t（常用异体回写）
 ├─ 可选校勘：DeepSeek 仅修形近字，硬性保持每列字数
 └─ 可选翻译：先句读（标疑误字）→ 在定稿读法上翻译 → 逐句忠实性自检
```

关键原则：

- **改字必须有证据**：参考原文/固定用語/字形模板/独立复核，至少两票；单模型说“更通顺”不算证据。
- **宁可弃权不可乱改**：干净基准上先验证“零改动”，再看带错样本的召回；每处改动与拒绝都写入 JSON。
- **翻译不猜字**：句读/校勘与翻译分开；翻译只读已定稿的读法。
- **只标注不改原文**：翻译层的疑误字只定位、不改字；改动只发生在识别层的共识/裁决。
- **来源原文最强**：有《晚晴簃詩匯》这类引文时，`source.dir` 对齐比任何模型都可靠。

---

## 5. 参数（config.yaml）

| 段 | 字段 | 说明 |
|---|---|---|
| `ocr` | `engine` | `ensemble`=BiMai+3B（默认）；`bimai`=仅 BiMai；`openai`=本地 VLM；`local`=传统 OCR |
| `ocr` | `base_url` / `model` | 默认 `http://127.0.0.1:8800/v1` + `bimai`（llama-server） |
| `ocr` | `second_base_url` / `second_model` | 默认 `http://127.0.0.1:11434/v1` + `qwen2.5vl:3b` |
| `ocr` | `bimai_long_side` | BiMai 列图 Lanczos 缩放目标（默认 2000） |
| `ocr` | `views` | bimai 固定逐列；openai 模式可用 `page`/`halves`/`columns` |
| `ocr` | `passes` | 每个视角重复次数；同一模型重复只算弱证据 |
| `ocr` | `max_workers` | CPU 建议 1 |
| `preprocess` | `upscale` / `max_side` | 本地 CPU 建议 `upscale=1`、`max_side=1600` |
| `preprocess` | `superres` / `sr_model` | 可选 ESPCN/FSRCNN 超分；本样本不稳定，默认关 |
| `consensus` | `min_votes` | 至少几个视角支持才直接采纳 |
| `verify` | `engine` | `deepseek`（文本裁决）/ `lm`（本地字符 LM）/ `openai`（本地 VLM 视觉复核）/ `none` |
| `verify` | `max_per_page` / `confirm_passes` | 单页裁决上限、两次确认 |
| `source` | `dir` / `auto_apply` | 已知原文目录；高置信处是否直接改字 |
| `collate` | `enabled` / `require_glyph` | 证据校勘开关；无字形证据是否仍允许参考长上下文改字 |
| `collate` | `max_edits` / `reference_min_confidence` | 单页候选上限、参考建议最低置信 |
| `collate` | `lm_margin` / `confirm_passes` | 文言 bigram 提名门槛、VLM 复核次数 |
| `correct` | `enabled` / `model` | DeepSeek 文本校勘 |
| `translate` | `enabled` / `faithfulness` / `glossary` | 翻译开关、忠实性自检、专名表 |
| `langmodel` | `cache` | 字符 bigram 缓存（`build-lm` 生成） |

命令行可临时覆盖：`--views`、`--no-verify`、`--no-collate`、`--verify-model`、`--source-dir`、
`--translate-source raw|verified`、`--no-faithfulness`。

---

## 6. 目录

```
guji_ocr_app/
├── cli.py             # recognize / eval / translate / eval-translation / build-lm
├── config.py          # 配置加载（YAML + 环境变量）
├── preprocess.py      # 读取、纠偏、去噪、CLAHE、尺寸限制
├── layout.py          # 列检测（投影 + 光照归一化 + 阴影过滤）
├── engine.py          # OpenAI 兼容客户端（llama-server/Ollama）、BiMai 提示词、JSON 解析
├── pipeline.py        # 预处理 → 版面 → 逐列 OCR/多视角 → 共识 → 裁决 → 翻译
├── consensus.py       # 编辑距离对齐与字级投票（按视角/模型质量加权）
├── adjudicate.py      # DeepSeek/本地 LM 的候选字文本裁决
├── verify.py          # 字窗裁剪与视觉复核（verify.engine=openai 时）
├── sources.py         # 已知版本原文对齐
├── langmodel.py       # 字符 bigram 语言模型（build-lm）
├── confusions.py      # 形近字混淆集加载
├── confusions.txt     # 形近字组（可自行增补）
├── glossary.yaml      # 翻译/校勘专名表（按书替换）
├── translate.py       # 句读 → 翻译 → 忠实性自检
├── correct.py         # DeepSeek 文本校勘
├── normalize.py       # OpenCC 繁简归一
├── evaluate.py        # 编辑距离、错误分类、标记精度/召回、Spearman
├── tools/
│   ├── start_bimai.ps1    # 启动 BiMai llama-server（8800）
│   └── fetch_model.ps1    # 分段并行下载模型
└── ground_truth/      # 两张示例的人工基准
```

---

## 7. 局限

- 双模型在本样本剩 5 错（图1：關/開、其/長、嗟/嘆、嘗/當、脱「以」；图2 全对），仍需人工校勘。
- 两模型都错的字（尤其两模型输出同一个错字时）无法靠投票解决；只能靠来源原文或人工。
- 文本裁决/专名证据看不到字形；形近而文义皆通的字只能靠专名、来源或人工。
- 高清化不是万能：Lanczos 缩放不增加信息量，ESPCN 超分在本样本上不稳定且慢，默认关闭。
- 疑误标记与通顺度是**粗筛信号**，不能当准确率标尺；漏标不等于无误。
- 已知版本原文（`source.dir`）是最可靠的约束；没有来源时，人工复核仍不可替代。
