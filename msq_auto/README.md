# msq_auto —— 美斯齐古籍标注自动化引擎

参考 `D:\project\自动化生成商业化图片` 的「持久化浏览器 + 状态/日志 + 遇错即停」思路，
但标注数据走**平台真实 API**（比 canvas 点击稳），字体识别只做本地、不做云端。

## 当前能力

| 能力 | 状态 |
|---|---|
| 一次性登录（持久化 profile，验证码只补一次） | ✅ |
| 真实接口读页 `readPageResultDetail` | ✅ |
| 真实接口保存 `proofread/PageResult`（AES+RSA 加密） | ✅（需放行 Bash 写入） |
| 逐页循环 / 断点续跑 / 日志 / 遇错即停 | ✅ |
| 字框体检（左右切字 / 上下粘连 / 空白框 / 低分字） | ✅ |
| 自动扩左右被切的字框（`--fix-boxes`，保守） | ✅ |
| 复杂版面整页重建（检测层 + 区域内切字 + BiMai + 自检） | ✅ `--rebuild` |
| 自动补漏框 / 换行符 / 文本改字 | ⚠️ 未自动做（见下） |

## 多模型融合 `--platform-fuse`（2026-11-28，补漏框）

平台 `manualReOCROne` **会直接改写服务端当前页**，换模型会覆盖已有标注。融合模式：

```
读当前页为基页（保留已有框/字）
  → 依次调 V1–V5（失败回退 work/model_matrix 缓存）
  → 只取“基页未覆盖 + 框内有墨 + 像字”的候选
  → 跨模型聚类投票
  → 只追加缺框，按行/字序插入
  → 保留已有换行，补缺失行末
  → 可选补空白/○（不再自动补 □）
  → 保存回读
```

```powershell
python -m msq_auto.run --pages 5,6,7,10,15 --platform-fuse --force
python -m msq_auto.run --pages 15 --platform-fuse --fuse-cache-only --force
```

- 图表/插图页用 `fuse_allow` 只加看图确认的候选；页级补漏用 `fuse_extra`；
  误加框用 `fuse_remove` 删除。
- 2026-11-28 五页结果：5=314、6=190、7=178、10=209、15=299，全部 `OCR_PROOFREADED`。
- overlay：`产出/overlays/fuse_page_N.png`，绿=融合新增。

## 线稿过滤 + 图文复核（2026-11-28）

- `drop_lineart_words`：删插图线稿上的假字框。判据：连通块多、最大块跨度小、墨密度低，
  且同列无邻近字；`lineart_exclude_pages=[6,9]` 避开图表/年表真字。
- 第 10 页蕨叶误框已删 2 个，最终 207 字 / 9 行 / 9 换行。
- `python -m msq_auto.run --text-review` 生成
  `产出/reviews/text_review.md` / `.json`：平台分数+候选、V1–V5 同位置投票、
  OpenCC 异体归一、P1–P5 分级和多数建议字。只做复核清单，不自动改字。

## 图文自动纠错（2026-11-28）

```powershell
python -m msq_auto.run --text-autofix           # 自动决策 + 升级清单
python -m msq_auto.run --apply-text-decisions   # 应用高置信修改
python -m msq_auto.run --text-reference --ref-pages 5  # 参考原文对齐
python -m msq_auto.run --apply-reference-decisions
```

- `text_autofix.py`：平台候选 + V1–V5 投票 + 文言 bigram；票数优先，上下文否决；
  图表/年表页不自动改。
- `text_reference.py`：`references/page_NN.txt` 与页主文字列 difflib 对齐；
  只自动等长单字/繁简异体，多字替换只升级。
- 第 5 页参考《漢書·卷079》覆盖 94.2%，已修 36 处（每→兵、莅→為、无→九、
  汉→女、坎→次、郷→卿、继→能、寘→宣、彧→成、单→畢、瓜→爪、訶→四、
  祖→相、三→二、玉→王、苓→令、夫→天等）。
- 升级清单：`产出/reviews/text_escalations.json` / `reference_escalations.json`。
- 自动找参考：`python -m msq_auto.run --find-reference --ref-pages 7,10`
  （本地参考+维基文库；覆盖率≥0.5 才保存，不覆盖人工参考）。
- 异体：`variants.py` 读 Unihan，简体→繁体可转，异体字形保留原书。
- 结构增删：`--text-reference` 生成 `reference_structural.json`；
  缺字有模型框→补框，无框但空隙足够→均分补框，空隙不足→版本差异升级；
  参考少字只有多模型也缺才删。应用：`--apply-reference-structural`。
- 一键：`python -m msq_auto.run --auto-text --ref-pages 2,4,8`
  （找参考→对齐→单字→结构；无参考/低置信自动跳过）。
- 参考门槛：覆盖≥0.5；非本地参考还需 ≥2 短语命中或覆盖≥0.75。
- 自动查字：`python -m msq_auto.run --char-lookup 爲髙竒`（汉典异体/释义；
  字统网/国学大师需浏览器，暂未接）。
- 字形票门：`--collect-models` 安全采 V1–V5（采完还原基页）；原字≥3 票否决改字、
  新字≥3 票才改、平票升级；`glyph_variants`+Unihan 否决异体翻转。
- `--remove-words` 删误加框；`--apply-manual-fixes` 只应用人工确认清单。
- 第 2 页核对：原书芳/莪/煑/九/姜/木/立/未/擯/黒/查 均是原字形，保留；
  只改「莒→菖」，删误加「炙草」。
- 领域能力：
  - `data/variants.json` + `lexicon_med.json` + `lexicon_names.json`；`lexicon.py`
    支持编辑距离和 DP 方剂分词；`--lexicon-review` 输出药名/人名候选。
  - `data/corrections.jsonl` + `reranker.py`：按历史改字对接受/否决重排。
  - `reference_sources.py`：本地 Kanripo/殆知阁语料 ripgrep 检索（含许可证）。
  - `table_template.py`：表格栏线检测/纠偏/行列聚类；`--table-template` 输出单元格报告。
- 语料/模型现状：Kanripo 4 个子集已落盘（前漢書/證類本草/本草綱目/李長吉歌詩）；
  殆知阁 data 分支已完整克隆（2.2GB，含 .git 3.2GB），按医藏/史藏/集藏/诗藏登记；
  `data/corpus/registry.json` 登记许可证。检索用短子串+Unihan 异体+一次 rg 多模式。
- SQLite FTS5 trigram 索引：`--build-corpus-index --index-sources kanripo`；
  `--corpus-index-status` / `--corpus-index-search 大為發兵`。
  Kanripo 3.49M、医藏 82M、史藏 430M、集藏 309M、诗藏 93M 字；
  索引库最终 **19,408 文件 / 917M 字 / 9.9GB**，检索约 2s；
  索引命令离线可用，`reference_sources` 优先走索引。
- 重排器：104 样本，5 折准确率 0.905；模型 `data/reranker_model.joblib`。
- 词典：tcm 266 / history 164 / poetry 116 / gazetteer 85；表格模板参数在
  `data/table_templates.json`。
- 2026-11-29 全册图文核对完成：15 页全部跑过；已改（4 页认→必等、
  6 页尿/叅→茶、10 页己→引等、11 页千→子、12 页义/礅、14 页吾→尚、
  15 页立→妾）；原书异体保留；剩余低证据项保守保留。
- 注：平台没有内置古籍/统计库；老师指的是外部工具书；编辑器只外链
  汉语字典/汉典查询，代码“字库”指 Unicode/集外字标记。

## 平台 V2 重做 + 脚本补人工项（2026-11-28，单模型基线）

网站自带识别已足够画框/识字，不再用本地模型做框选。每页：

```
POST manualReOCROne（V2 古籍 / 不增强 / 竖排 / R1 / 原始坐标）
  → 每行几何最末字写 isLineEnd
  → 同字号字间空隙按图像分类：空白 / 一 / ○ / 漏字（□ 或证据补字）
  → proofread/PageResult 加密保存 → 回读校验
```

```powershell
python -m msq_auto.run --pages 2 --platform-redo --force
python -m msq_auto.run --pages 9 --platform-redo --no-blank-boxes --force   # 年表页
```

- 代码：`platform_redo.py`；配置：`gap_exclude_pages`（图表/年表页）、
  `gap_text_overrides`（有证据的漏字）。
- overlay：`产出/overlays/platform_page_N.png`，黄=空白、青=○、洋红=一、橙=漏字、灰=行末。
- 2026-11-28 已按此重做 15/15 页，全部 `OCR_PROOFREADED`、未提交。

## 复杂版面整页重建（2026-11-27，旧路线，仅参考）

图表/表格混排页、小字标签、插图线条干扰，不再逐页调阈值：

```
书影 → RapidOCR（PP-OCR DB）文字区域检测 → 区域内逐字切分
     → 区域 NMS → 按列重组阅读顺序 → BiMai 整列识别
     → 识别字数反推等分（小字标签兜底）→ 自检门 → overlay / 保存
```

- 检测不把插图线条、台阶、钤印当文字；图表里的文字照常检测。
- 自检：漏框（墨迹覆盖<80%）、一框多字、框重叠、空字、字数不符；不通过默认不保存。
- 用法：`python -m msq_auto.probe_rebuild --page 6`（试跑）
  / `python -m msq_auto.run --pages 6 --rebuild --force`（重建并保存）。

## 重要结论：文本不要“按正字硬改”

实测原书大量使用俗写/异体（如「芳」「擯」「木」「九」「立」），机器 OCR 多数**忠于原书**。
按“川芎/檳榔/白朮/爲丸”这类医学正字做词典替换，会把对的改错。
因此程序默认 **零文本改动**，只把低分字（score<60）列出来供人工复核；
改字必须有图像证据（后续可按字裁图做人工/模型复核再启用）。

## 真实接口（2026-11 实测）

- 读页：`GET /api/ocrResults/readPageResultDetail?bookId=3892&pageNum=2&proofreadId=1491`
  - `proofreadId` 是本任务校对员 userId（1491）。
  - 返回 `data.ocrResultDTO.content`，是 JSON 字符串：
    `{correctAngle,direction,name,order,page:{width:"1500",height:"2988",lines:[...]},zoom,...}`
- 保存：`POST /api/ocrResults/proofread/PageResult`
  - 明文：`{userId, bookId:3892, pageNum, content: JSON.stringify(result), isDeleteInDoubt, formatText}`
  - AES-256-CBC(PKCS7) + RSA-1024 混合加密，复用 `msq_bridge.api.hybrid_encrypt`。
- 页面图：`GET /api/bookImages/3892/{pageNum}`（实测无需鉴权）。
- 账号：`GET /api/account`（token 来自持久化 profile 的 localStorage，登录时已存到 `.msq_token.json`）。

### 坐标换算
页面模型 `page.width/height` 与原始书影等比：`image_px = position × (image_width / page_width)`。
本任务：page 1500×2988，原图 1872×3730 → **×1.248**。

## 用法

```powershell
# 1) 首次登录：截图验证码 -> 把答案写入 状态/captcha.txt -> 自动提交
python -m msq_auto.login

# 2) 探针：确认登录态与接口
python -m msq_auto.probe_api --page 2

# 3) 只体检、不保存
python -m msq_auto.run --pages 2 --dry
python -m msq_auto.probe_boxes --page 2

# 4) 正式逐页保存（未完成页），可自动扩左右切字框
python -m msq_auto.run --fix-boxes

# 5) 指定页 / 限流
python -m msq_auto.run --pages 2,3,4 --max 2

# 6) 检查登录态
python -m msq_auto.login --check
```

## 安全边界

- **逐页保存，不最终提交审核**：`run.py` 只调用 `proofread/PageResult` 保存校对草稿，
  不调用确认/提交审核类接口。
- 默认不改文本；扩框仅在 `--fix-boxes` 时、且只处理“左右越界”的强证据候选。
- 任何一页读/存/校验失败 → 记录 `状态/pages.json`、写日志、截图（若走 UI），**停止**。
- `.msq_token.json`、`config.json` 含账号敏感信息，不要外传。

## 目录

```
msq_auto/
  config.json        账号/书号/页范围/保存方式
  api.py             真实接口（读页/保存/加密）
  boxfix.py          字框体检（原图连通块）
  annotate.py        （旧 UI 路线，保留参考）
  login.py           持久化登录
  run.py             批量主程序（API 路线）
  probe_api.py       接口探针
  probe_boxes.py     字框体检探针
  inspect.py         按字框截原字（核对字形）
  lib/               config / log / state / browser
  状态/               token、验证码、逐页进度
  日志/              运行日志
  产出/              api 原始页、boxcheck 报告、images 缓存、reports
```
