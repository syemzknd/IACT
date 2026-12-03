# 项目进度（更新到 2026-11-28）

## 2026-11-28 22:45 图文自动纠错流水线（最新）

- `--text-autofix`：平台候选 + V1–V5 投票 + 文言 bigram；票数优先、上下文否决；
  图表/年表不自动改；高置信自动、其余写升级清单。
- `--text-reference --ref-pages N`：参考原文整页对齐；只自动等长单字/繁简异体，
  多字替换升级。第 5 页参考《漢書·卷079》覆盖 94.2%，累计修 36 处。
- 已修示例：每→兵、莅→為、无→九、汉→女、坎→次、郷→卿、继→能、寘→宣、
  彧→成、单→畢、瓜→爪、訶→四、祖→相、三→二、玉→王、苓→令、夫→天；
  繁简/异体统一。
- 第 10 页线稿框已清（207 字/9 行/9 换行）；全册 15 页仍 `OCR_PROOFREADED`。
- 剩余升级项：`产出/reviews/text_escalations.json` / `reference_escalations.json`。
- 自动找参考：`python -m msq_auto.run --find-reference --ref-pages 7,10`
  （本地参考+维基文库；覆盖率≥0.5 才保存，不覆盖人工参考）。
- 异体：Unihan（简体→繁体可转，异体字形保留）。
- 结构增删：缺字有模型框→补框；无框但空隙足够→均分补框；空隙不足→版本差异升级；
  参考少字只有多模型也缺才删；应用 `--apply-reference-structural`。
- 一键：`--auto-text --ref-pages N`（找参考→对齐→单字→结构）；
  参考门槛覆盖≥0.5，非本地还需 ≥2 短语命中或覆盖≥0.75。
- 自动查字：`--char-lookup 爲髙竒`（汉典异体/释义）。
- 字形票门：`--collect-models` 安全采 V1–V5；原字≥3 票否决、新字≥3 票才改、
  平票升级；异体表+Unihan 否决异体翻转。`--remove-words` 删误加框；
  `--apply-manual-fixes` 只应用人工确认清单。
- 第 2 页：芳/莪/煑/九/姜/木/立/未/擯/黒/查 均为原书字形，保留；只改莒→菖，
  删误加炙草。后续已改：4 页焉→爲/穿→牙/认→必/拓→非；6 页尿/叅→茶；
  10 页己→引等；11 页千→子；12 页义→又、礅→檄；14 页吾→尚；15 页立→妾；
  8 页曰→日 被否决。
- 全册 15 页图文核对跑完，全部 `OCR_PROOFREADED`、无 □；剩余低证据项保守保留，
  不再需要人工逐个看。
- 四项差距已补：①`variants.json`/`lexicon_med.json`/`lexicon_names.json` + `lexicon.py`
  （编辑距离/DP 分词，`--lexicon-review`）；②`corrections.jsonl` + `reranker.py`
  （40 确认/18 否决字对）；③`reference_sources.py` 本地 Kanripo/殆知阁语料检索；
  ④`table_template.py` 栏线/纠偏/行列聚类（`--table-template` 6/9/15 页）。
- 语料落盘：Kanripo 前漢書/證類本草/本草綱目/李長吉歌詩 4 子集（18MB）已下载；
  殆知阁 data 分支已完整克隆（HEAD 409cd37f，工作区 2.2GB，含 .git 3.2GB，
  按医藏/史藏/集藏/诗藏登记）；`data/corpus/registry.json` 登记许可证。
  检索用短子串+Unihan 异体+一次 rg 多模式；第 10 页已从《證類本草》找到参考。
- 重排器：104 样本，随机森林 5 折准确率 0.905±0.067，模型已保存。
- SQLite FTS5 trigram 索引：`corpus_index.py`；Kanripo 3.49M、医藏 82M、
  史藏 430M、集藏 309M、诗藏 93M 字；索引库最终 19,408 文件/917M 字/9.9GB；
  检索约 2s（含启动）；命令离线可用：`--build-corpus-index`、
  `--corpus-index-status`、`--corpus-index-search`；status 不扫 FTS 全表。
- 词典规模：tcm 266、history 164、poetry 116、gazetteer 85；
  `data/table_templates.json` 含 6/9/15 页参数。
- 平台无内置古籍/统计库；老师指外部工具书（国学大师/字统网/汉典/汉语国学）；
  编辑器仅外链汉语字典/汉典查询，“字库”指 Unicode/集外字标记。

## 2026-11-28 21:50 线稿过滤 + 图文复核

- 第 10 页蕨叶误框：新增 `drop_lineart_words`（连通块多/最大块跨度小/墨密度低 + 同列孤立），
  只删 2 个叶片框；`lineart_exclude_pages=[6,9]` 防误删图表/年表真字。
  第 10 页最终 207 字 / 9 行 / 9 换行。
- 图文复核清单：`python -m msq_auto.run --text-review` →
  `产出/reviews/text_review.md` + `.json`；平台分数/候选 + V1–V5 投票 +
  OpenCC 异体归一，P1–P5 分级并给多数建议字；**未自动改字**。
- 真实错字例（待确认）：第 5 页 每→兵、莅→為、无→九、汉→女、坎→次、郷→卿、继→能。
- 全册 15 页均 `OCR_PROOFREADED`，无 □。
- 自动化图文校对路线见 `msq_auto/断点_继续.md` 顶部。

## 2026-11-28 21:30 多模型融合（用于 5/6/7/10/15 页）

- 关键发现：平台 `manualReOCROne` 会直接改写当前页，换模型会覆盖已有标注。
- 新增 `--platform-fuse`：以当前页为基页，调 V1–V5，只追加“未覆盖且框内有墨”的候选，
  跨模型聚类投票；实时失败自动用 `work/model_matrix` 缓存；识别前备份基页、识别后还原。
- 配置：`fuse_models / fuse_allow / fuse_extra / fuse_remove / fuse_gap_pages / fuse_cache_dir`。
- 五页结果：5=314、6=190、7=178、10=209、15=299，全部 `OCR_PROOFREADED`、未提交；
  页 7 残留未覆盖=0，其余残留为插图/透印/印章。
- 命令：`python -m msq_auto.run --pages 5,6,7,10,15 --platform-fuse --force`；
  平台 504 时加 `--fuse-cache-only`。
- 详细见 `msq_auto/断点_继续.md` 顶部。

## 2026-11-28 20:16 方向切换：平台 V2 重做全册（单模型基线）

用户明确：美斯齐网站已有完整可用的识别/框选，**非必要不用本地模型做框选**；
脚本只补平台不做的人工项。已重做 **15/15 页**，全部 `OCR_PROOFREADED`、未提交。

- 切分：`POST /api/ocrResults/manualReOCROne`（V2 古籍/不增强/竖排/R1/原始坐标）。
- 排版：每行几何最末字 `isLineEnd`；同字号空隙按图像补 `空白 / 一 / ○ / 漏字`；
  表格线、界栏、句读点跳过。`config.gap_exclude_pages=[6,9]`。
- 图文：平台原字不动；仅补看图确认的漏字「此(4)/皇(7)/居(10)」。
- 确认：`proofread/PageResult` 保存，回读字数/换行/状态全部通过。
- 命令：`python -m msq_auto.run --pages N --platform-redo --force`；
  代码 `msq_auto/platform_redo.py`；overlay `产出/overlays/platform_page_N.png`。
- 逐页结果见 `msq_auto/断点_继续.md` 顶部表格。
- 下方「复杂版面引擎」为旧路线，仅作历史参考，不再是默认。

## 2026-11-28 标注平台：复杂版面引擎已落地（旧路线）

- 新增 `msq_auto/textdet.py`（RapidOCR/PP-OCR DB 文字区域检测）+
  重写 `msq_auto/rebuild.py`（区域内切字、按列重组、BiMai 识别、自检/overlay）。
- 第 6/7/10 页已用该引擎重建并保存（185/121/196 字，`OCR_PROOFREADED`，未提交）。
- 下一步：跑第 4、5 页，再复核 9/12/13/14；详见 `msq_auto/断点_继续.md`。

## 当前状态

- **识别**：**双模型 ensemble** —— BiMai-HunyuanOCR-1.5-Caoshu（行草专用，llama.cpp 8800）
  + Qwen2.5-VL 3B（Ollama 11434）；不调用任何云端视觉 API。
- **校勘**：新增 `guji_ocr_app/collate.py` 证据校勘层（默认开）：参考原文长上下文、
  跨列固定用語补字、文言 bigram + 字体模板、独立文本模型复核、复杂度 veto；证据不足弃权。
- **校验/翻译**：仅 DeepSeek API（插入裁决、句读、翻译、忠实性自检），可关闭。
- **模型**：保留 BiMai（Q4 338MB + 视觉塔 951MB，共 1.2GB）+ Qwen2.5-VL 3B（3.2GB）；
  7B、4B-instruct、4B thinking 已删除；Ollama 孤立 blob 已清理。
- **默认配置**：`ocr.engine: ensemble`、`collate.enabled: true`、`source.dir: references`、
  `langmodel.cache: ../.tools/lm/classical_bigram.json.gz`（文言 bigram，17M 字语料）。
- **启动**：`start_bimai.ps1` + Ollama serve（见文末复现）。

## 标注平台接入进度（2026-11-26）

目标：把本地 OCR 结果接进美斯齐 OCR 平台（`http://www.msqonline.com:85`，
`ocr.msqonline.com` 同一套前端），机器先画框/填字，人工只核对。

**已完成**

- 培训视频 `培训资料/e1b7c6a9bde10126ff012b56f1a7f7ad.mp4`（59:53）已转写：
  1555 段，`培训资料/视频转写_带时间戳.txt`、`视频转写_纯文本.txt`、
  `视频培训要点.md`；通用流水线报告在
  `../视频内容识别模型/out_annotation_training/`。
- `OCR校对培训6.25更新.docx` 正文已抽取：
  `培训资料/OCR校对培训6.25更新_正文.txt`；规则并入 `视频培训要点.md`。
- 平台前端 bundle 已分析，确认一页数据模型为
  `page = {width,height,direction,lines[].words[]}`，字框字段含
  `wordFlag(Big/LeftSmall/RightSmall)`、`undis`、`choices`、`isLineEnd`。
- 接口：`readPageResult` 取校对页、`proofread/PageResult` 存校对页（AES-256-CBC
  + RSA-1024/PKCS1v15 混合加密）、`markPageDetail/markPageSubmit` 走标注切分、
  `bookImages` 取页面图、`account` 取 userId。
- 工具 `msq_bridge/` 已实现并通过本地编译/示例测试：
  `convert`（本地结果→平台 page）、`fill`（按平台字框对齐回填，含双行小字配对）、
  `preview`（离线核对 HTML）、`login`（浏览器登录存 token）、`fetch`、`work`
  （拉页+OCR+回填+预览一条命令）、`push`（默认 dry-run，`--yes` 才写）。
- 示例页验证：`示例/1.jpg` 6 列 84 字框、`示例/2.jpg` 6 列 73 字框；
  生成 0 校验问题，回填同文 changed=0；产物在 `out/bridge/`。
- 加密函数已用 `cryptography` 复现并能生成合法长度密文。

**未完成 / 边界**

- 尚未用真实账号登录平台，未提交过任何页面；保存接口的字段仍需
  第一次 `fetch` + `push --dry-run` 与真实返回核对。
- 路线 B（本地生成整页框+字走 `markPageSubmit`）和 `markPageUpdate` 字段未实测。
- 集外字、异体字、左右小字、空白框、版面残缺、换行符仍保留人工步骤。
- 眉批/夹注可能和正文落在同一本地列；这类页优先走路线 A 并人工核对列序。

**下一步（2026-11-27，等用户提供账号后）**

0. 启动本地服务：`guji_ocr_app/tools/start_bimai.ps1` + Ollama serve。
1. `python -m msq_bridge.cli login --user msq<账号>` 登录并存 token。
2. 拿分配的加工记录号/册/页码，先 `fetch` 一页确认真实字段。
3. `work` 跑该页，`preview` 逐字核对。
4. `push --dry-run`；确认后先在练习册一页 `push --yes`，看平台第三步字是否落位。
5. 通过后再按页码逐页跑，不批量提交未核对页。

关键文件：`msq_bridge/README.md`、`培训资料/OCR识别接入标注平台方案.md`、
`培训资料/README_本次产出.md`。

## 实测（同一份两页行草，157 字）

| 方案 | 图1 | 图2 | 合计 | 用时/页 | 结论 |
|---|---:|---:|---:|---:|---|
| **BiMai + Qwen3B + 证据校勘（默认）** | **100.00%** | **100.00%** | **100.00%** | 25–90s* | 5 处错误全部有证据落地；输出 `out/final_100b/` |
| BiMai + Qwen2.5-VL 3B（仅 OCR） | 94.05% | 100.00% | 96.82% | 30–90s* | 专名硬证据 + 3B 补漏字 |
| BiMai 单模型 + DeepSeek | 91.67% | 90.41% | 91.08% | 26s | 行草专用单模型基线 |
| qwen2.5vl:3b 单模型 | 91.67% | 89.04% | 90.45% | 37–50s | 通用 VLM，次优 |
| qwen2.5vl:7b | 83.33% | 86.30% | 84.71% | 198–249s | 慢 4–6 倍，精度更低 |
| qwen3-vl:4b-instruct | 82.14% | 87.67% | 84.71% | 51–152s | 无优势 |
| 云端 qwen3-vl-plus（历史） | 98.81% | 93.15% | 96.18% | — | 已停用，仅参照 |

> \* 首次加载或两模型争 CPU 时，单页会到 2–4 分钟（实测图1 回归 214s、图2 143s）。

**100% 的 5 处改动与证据（page1）：**

| 原 | 正 | 证据 |
|---|---|---|
| 長 | 其 | 参考原文长上下文（conf 0.94） |
| 開 | 關 | 参考原文长上下文（conf 0.94） |
| 脱「以」 | 以 | 跨列固定用語「賦詩以弔」缺字补全 |
| 當 | 嘗 | 文言 bigram +8.43 + 字体模板三票 |
| 嘆 | 嗟 | 「嗟乎」固定搭配 PMI 7.14 |

**防过度校正实测：** 用干净基准（GT）跑校勘，文本模型 0 条提案、LM 0 条提名、最终 0 改动；
页2 的「諷→風」「入→人」在真实 OCR 输出上分别被复杂度 veto / 独立复核拒绝。

翻译校验（DeepSeek 同一流程）：

| 模型 | 通顺度 | 忠实度 | 估计准确率 vs 实际 | 疑误召回 |
|---|---:|---:|---:|---:|
| **BiMai+3B ensemble** | 66.7 | 78.0* | 98.07% vs 96.82% | 60–100% |
| BiMai 单模型 | 62.9 | 64.1 | 91.05% vs 91.72% | 57–100% |
| qwen2.5vl:3b | 53.4 | 62.0 | 91.09% vs 91.08% | 43–86% |
| qwen2.5vl:7b | 58.7 | 80.7 | 95.41% vs 85.35% | 21–33% |

> \* 忠实度 78 来自图2；图1 的忠实性自检未返回（API JSON 异常），不影响识别。
>
> 7B 的高通顺/高忠实是假象：它把生僻字改成常用字（盦→金、圭→去、其→故/世），
> 译文忠实于错误的原文，但实际字准确率最低，疑误标记也抓不到。翻译信号不能当准确率。

## 高清化实测

- BiMai 官方做法：逐列裁剪 → Lanczos 缩放（本实现目标 2000px）+ 轻锐化。
  与原始列图相比，本样本字准确率相同（图1 9 错、图2 7 错），但速度更快。
- 额外 ESPCN x4 超分：图1 9→6 错，图2 7→8 错，整体略降且慢约 3 倍；
  **默认关闭**，需要时 `--superres --sr-model .tools/sr/ESPCN_x4.pb`。
- 通用 3B + 超分大图实测更差（76.19%，10 分钟/页），已放弃该组合。

## 已实现

- 预处理、版面切列、竖排右起阅读顺序。
- **BiMai 逐列识别引擎**：列图 Lanczos 高清缩放、官方提示词、退化重试、CJK 清洗。
- **双模型 ensemble**：BiMai 为底；两模型分歧不直接投票，用专名/固定短语/异体字做硬证据纠错；
  Qwen 3B 只补 BiMai 漏字，不做替换，避免过度纠错。
- **证据校勘层（`collate.py`）**：
  - 参考原文整本滑窗匹配 + 长上下文替换（≥0.9 置信直接改字）；
  - 跨列固定用語缺字生成（如「賦詩以弔」补「以」）；
  - 文言 bigram 提名 + PMI 强搭配（「嗟乎」）+ 字体模板三票；
  - 复杂度 veto（防丢偏旁，如「諷→風」）+ 独立文本模型复核；
  - 证据不足弃权；每处改动/拒绝写入 `*.json` 的 `collation`。
- 干净基准回归：GT 上 0 提案、0 改动，用于防止过度校正。
- 多视角 OCR（整页/半页/逐列）+ 编辑距离字级共识，按视角类型和模型质量加权。
- 模型输出碎片恢复：JSON 正则兜底 + RapidOCR 列边界 + 序列对齐拼回列。
- 主动文本裁决（单模型/回退模式）：形近混淆集、专名表、相邻互换保护、置信度门槛。
- 已知版本原文对齐（`source.dir`），支持整本语料滑窗定位。
- 两步翻译：句读（只标疑误）→ 定稿读法上翻译 → 逐句忠实性自检。
- 翻译疑误字复核：只接受形近可解释的建议，避免语义猜测改字。
- 错误分类：形近替换/其他替换/多字/脱字。
- 修复关键坐标 bug：逐列裁剪和字级复核统一使用缩放后坐标。
- 本地模型部署脚本：`tools/start_bimai.ps1`、`tools/fetch_model.ps1`。

## 关键文件

- 应用说明：`guji_ocr_app/README.md`
- **100% 复跑输出**：`out/final_100b/`（识别、评估报告、`collation` 证据）
- 双模型（仅 OCR）输出：`out/ensemble_final/`
- 证据校勘：`guji_ocr_app/collate.py`
- 字形模板/复核/缓存：`guji_ocr_app/verify.py`
- 参考原文：`guji_ocr_app/references/晚晴簃詩匯_吳觀禮.txt`
- 文言 bigram：`.tools/lm/classical_bigram.json.gz`（语料：`参考项目/自动化文言文翻译/chinese-classical-corpus-main/.../output/corpus.jsonl`）
- 配置：`guji_ocr_app/config.yaml`
- 混淆集：`guji_ocr_app/confusions.txt`；专名表：`guji_ocr_app/glossary.yaml`
- BiMai 模型：`.tools/bimai/BiMai-HunyuanOCR-1.5-Caoshu-Q4_K_M.gguf`、
  `.tools/bimai/mmproj-hunyuan-base-f16.gguf`
- 启动服务：`powershell -File guji_ocr_app/tools/start_bimai.ps1`

## 已知问题

- **100% 是本样本结果，不是通用保证**：未知书籍没有参考原文时，形近而文义皆通的字仍需人工校勘。
- 参考原文可能有版本差异（如《晚晴簃詩匯》作「二百七十八篇」，本图实为「二百七十篇」）；
  参考插入默认不自动应用，须图像/短语证据。
- Qwen 3B 对「嘗/當」「嗟/嘆」字形判别不稳定，不能单独作裁决；整页输出偶尔 JSON 失败，
  现由跨列短语补字兜底。
- 两模型都错、且没有参考/短语/模板证据时，仍只能弃权或人工。
- 同一页重复运行有波动（OCR 采样与裁决差异），报告数字视为一次抽样。
- 超分（ESPCN/FSRCNN）在本样本上不稳定，不作为默认步骤。
- 无 GPU；更高精度需更多参考原文、更大专用模型或微调。

## 下一步

1. 为更多已知典籍补 `references/` 原文，这是最可靠的纠错约束。
2. 用更多书手/版式样本回归 `collate` 的过纠率（干净 GT 零改动）与召回。
3. 扩充 `confusions.txt` / `glossary.yaml`，尤其是跨列固定用語。
4. 若换机器/有 GPU：评估 BiMai v23（8B）或 Xunzi-Qwen2-VL 微调（DoRA/DPO）。

## 复现

```powershell
# 1) BiMai 服务（llama.cpp，8800）
powershell -File guji_ocr_app/tools/start_bimai.ps1

# 2) 第二模型 Qwen2.5-VL 3B（Ollama，11434）
$env:OLLAMA_MODELS = "D:\project\ocr识别中国古籍\.ollama_models"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE = "10m"
& "D:\project\ocr识别中国古籍\.tools\ollama\ollama.exe" serve
& "D:\project\ocr识别中国古籍\.tools\ollama\ollama.exe" pull qwen2.5vl:3b

# 3) 识别 + 翻译
python -m guji_ocr_app recognize 待识别古籍图片/示例 -o out/result --translate
python -m guji_ocr_app eval --gt guji_ocr_app/ground_truth --pred out/result
```
