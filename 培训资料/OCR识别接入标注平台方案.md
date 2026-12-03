# 本地 OCR 接入古籍标注平台：主动标注与填字方案

## 0. 当前进度（2026-11-26）

- 已完成：视频转写/要点、培训文档抽取、平台数据模型与接口分析、
  `msq_bridge` 工具、两页示例的生成/回填/预览。
- 已验证：本地 page 生成 0 校验问题；配平台字框回填同文 changed=0；
  AES+RSA 混合加密能生成合法密文。
- 未验证：真实账号登录、`readPageResult` 真实返回、`proofread/PageResult`
  提交、`markPageSubmit` 标注提交。平台上没有写入过任何数据。
- 下一步（2026-11-27）：用户提供账号后，先登录 → `fetch` 一页核对字段 →
  `work` + `preview` → `push --dry-run` → 练习册一页 `--yes` 验证。

## 1. 目标

把本仓库 `guji_ocr_app` 的本地识别结果（BiMai 行草模型 + Qwen2.5-VL 3B + 证据校勘）
送进美斯齐 OCR 平台（`http://www.msqonline.com:85`，`ocr.msqonline.com` 同一套前端），
做到：

1. **主动标注**：机器先给出列框、字框和阅读顺序，人只核对/微调；
2. **主动填字**：把本地 OCR 的整列文字按平台字框回填，人只改异议字；
3. 不改变平台现有流程：仍然是「切分 → 排序 → 校对 → 确认结果」，只是前三步由机器先做一遍。

## 2. 平台实际数据模型

从前端 bundle 还原，平台一页的保存内容是一个 `page` 对象：

```json
{
  "width": 689, "height": 1280, "direction": "V",
  "lines": [
    {
      "left": 504, "top": 15, "width": 74, "height": 1265,
      "indexSort": 0, "sortIndex": 1,
      "words": [
        {"text": "盦", "left": 504, "top": 379, "width": 74, "height": 54,
         "orderNumber": 0, "score": 100, "choices": ["盦"], "undis": false,
         "wordFlag": "Big"}
      ]
    }
  ]
}
```

字段对应关系：

| 本地 OCR | 平台 page |
|---|---|
| `column_boxes`（x0/x1/y0/y1） | `lines[].left/top/width/height` |
| `column_texts` 的每个字 | `lines[].words[].text` |
| 列顺序（右到左） | `indexSort` / `sortIndex` |
| 列内字序（上到下） | `orderNumber` |
| 小字类型 | `words[].wordFlag`：`Big` / `LeftSmall` / `RightSmall` |
| 存疑 | `words[].undis` |
| 机器候选 | `words[].choices` |
| 段落换行 | `words[].isLineEnd`（需人工确认） |

- `lines` = 列，按 `indexSort` 排序；竖排古籍是**从右到左**。
- `words` = 字框，按 `orderNumber` 排序；列内**从上到下**。
- 坐标是**原图像素**；保存前平台会把显示缩放还原成原图尺寸。
- 小字通过 `words[].wordFlag` 区分：`Big` / `LeftSmall` / `RightSmall`
  （平台 UI 上对应红/黄/蓝）。回填时会识别同一条 line 里的左右小字并合并处理；
  本地新生成的 page 默认全部 `Big`，小字页仍需人工在平台里改类型。

## 3. 两条接入路线

### 路线 A：保留平台字框，只回填文字（推荐）

平台服务器已经跑过 V2 切分，字框通常比本地均分准。做法：

1. `readPageResult` 取平台的 `page`（含每个字框的坐标和机器识别文字）；
2. 本地 OCR 输出每一列的整列文字；
3. 用平台原字框文字作锚点，做**字符序列对齐**（`difflib`），逐框换字；
4. 保存回平台。

优点：不动坐标，字框精度等于平台；风险最小。适合日常校对页。

### 路线 B：本地生成框 + 文字，整页写入

平台没识别、字框大面积错乱时，用本地版面分析直接生成 `page`：

- 列框来自 `guji_ocr_app` 的 `column_boxes`；
- 逐字框按列内**墨迹边缘范围**均分（避开天头空白）；
- 文字来自 `column_texts`；
- 通过标注/切分接口写入，人工再微调。

优点：完全不依赖平台切分；缺点：逐字框是均分，不如服务器检测精准。
建议先试「重新识别 V2 不增强」，仍不行再用路线 B。

## 4. 已实现的工具

目录：`msq_bridge/`

| 文件 | 作用 |
|---|---|
| `page_model.py` | page 结构、本地结果转 page、按平台字框对齐回填、校验 |
| `api.py` | 登录 token、取页、保存、AES+RSA 混合加密、下载页图 |
| `preview.py` | 离线核对 HTML（框+字+坐标表） |
| `cli.py` | `convert / fill / preview / login / fetch / work / push` |

### 4.1 一键跑一页

```powershell
# 先启动本地模型服务（两个窗口）
powershell -File guji_ocr_app/tools/start_bimai.ps1
$env:OLLAMA_MODELS = "D:\project\ocr识别中国古籍\.ollama_models"
& "D:\project\ocr识别中国古籍\.tools\ollama\ollama.exe" serve

# 登录（浏览器里输密码和验证码）
python -m msq_bridge.cli login --user msq你的账号
# 浏览器里输入密码和验证码，token 存到 .msq_token.json

python -m msq_bridge.cli work --book-id <加工记录号> --page-num 53 --dir work/p53
```

`work` 会：

1. 拉平台该页 `page` 和页面图；
2. 调 `guji_ocr_app recognize` 识别本地图；
3. 把整列文字对齐回填到平台字框；
4. 生成 `page_filled.html` 供逐字核对；
5. 打印 `push` 命令（默认 dry-run）。

确认无误后再提交：

```powershell
python -m msq_bridge.cli push --book-id <ID> --page-num 53 `
  --page work/p53/page_filled.json --dry-run
python -m msq_bridge.cli push --book-id <ID> --page-num 53 `
  --page work/p53/page_filled.json --yes
```

### 4.2 按分配页码批量生成（只生成，不提交）

```powershell
$book = "<加工记录号>"
53..100 | ForEach-Object {
  python -m msq_bridge.cli work --book-id $book --page-num $_ --dir "work/p$_"
}
```

每页都会生成 `work/p<页>/page_filled.html`；逐页核对后再逐页 `push`。
不要写一个循环直接全部 `--yes`，保存会覆盖平台该页现有结果。

### 4.3 只回填文字（已有平台页和本地结果）

```powershell
python -m msq_bridge.cli fill --page page.json `
  --result out/final_100b/1.json --out page_filled.json --image 1.jpg
python -m msq_bridge.cli preview --page page_filled.json --image 1.jpg --out preview.html
```

### 4.4 从本地结果整页生成

```powershell
python -m msq_bridge.cli convert --result out/final_100b/1.json `
  --image 待识别古籍图片/示例/1.jpg --out out/bridge/1_page.json
```

## 5. 平台接口与加密

| 用途 | 接口 | 说明 |
|---|---|---|
| 取校对页 | `POST /api/ocrResults/readPageResult` | `{bookId, pageNum}` |
| 存校对页 | `POST /api/ocrResults/proofread/PageResult` | 加密 body |
| 取标注页 | `POST /api/ocrResults/markPageDetail` | 切分/标注流程 |
| 存标注页 | `POST /api/ocrResults/markPageSubmit` | 切分/标注流程 |
| 页面图 | `GET /api/bookImages/{bookId}/{pageNum}` | 需 Bearer token |
| 当前用户 | `GET /api/account` | 取 userId |

保存校对页的明文：

```json
{"userId": 123, "bookId": "...", "pageNum": 53,
 "content": "{\"page\":{...}}", "isDeleteInDoubt": 0, "formatText": ""}
```

前端加密（`$hybridEncrypt`）：

1. 随机 32 字节 AES key、16 字节 IV；
2. AES-256-CBC + PKCS7 加密明文；
3. 把 base64 后的 AES key 用 RSA-1024/PKCS1v15 公钥加密；
4. body 为 `{encryptedData, iv, encryptedAESKey}`。

`api.py` 已用 Python `cryptography` 复现，不需要在浏览器里跑。

> 注意：保存接口已实测加密格式正确（能生成合法长度密文），但**尚未用真实账号提交过**；
> 第一次上真实页面时先用 `--dry-run`，再用一页练习册 `--yes` 验证返回 `code=200`。

## 6. 文字回填算法

对每一列：

1. 平台字框原文字拼成序列 `T`，本地 OCR 整列文字为 `S`；
2. `difflib.SequenceMatcher` 做字符级对齐；
3. `equal/replace` 段逐框换字；
4. 平台框多出的（本地少字）：留空并计入 `blank`，人工补空白字/存疑字；
5. 本地多出的（平台少框）：在该列补框并重编号（`added`）；
6. 一个框被塞多字时自动拆框，保证「一字一框」；
7. 双行小字：平台把右小字列和左小字列放在同一条 `line` 里（`wordFlag` 为
   `RightSmall` / `LeftSmall`），本地版面会拆成两列；回填时按「右列 + 左列」
   把两列文字拼回去，再整体对齐（`paired_small` 计数）。

这一步只改 `text`/`choices`，**不动任何坐标**。

## 7. 示例页实测

用仓库里两页行草样本（GT 157 字，本地默认流程 100%）：

| 页 | 列 | 字框 | 生成后校验 | 回填（同文） |
|---|---:|---:|---|---|
| `示例/1.jpg` | 6 | 84 | 0 问题 | changed=0, blank=0 |
| `示例/2.jpg` | 6 | 73 | 0 问题 | changed=0, blank=0 |

产物：

- `out/bridge/1_page.json` / `1_page.html`（含框预览）
- `out/bridge/2_page.json` / `2_page.html`
- `out/bridge/1_filled.json`（`{"page": ...}` 平台保存格式）

预览效果：字框覆盖每列墨迹范围，列序右到左，字序上到下；逐字框为均分，
真实作业应优先用路线 A 的平台字框。

## 8. 与培训要求的对应关系

| 培训要求 | 本方案 |
|---|---|
| 字框完整覆盖、不漏框 | 路线 A 用平台框；路线 B 按墨迹范围生成，仍需人工看预览 |
| 列框按界格、双行小字合列 | 路线 A 保留平台已有的左右小字标记并合并回填；路线 B 生成的框默认大字，小字需人工改 |
| 阅读顺序右到左、上到下 | `column_boxes` 已按竖排顺序输出；写入 `indexSort/orderNumber` |
| 第二步重新排序 | 写入的顺序即机器排序，仍需在平台点一次「重新排序」核对 |
| 校字照原书字形 | 本地 OCR 输出原字形；异体字/集外字仍需人工查字确认 |
| 集外字、空白框、残缺、换行符 | 不自动处理，保留人工步骤（平台有专门标记） |
| 错误率 ≤1‰ | 本地样本可达，但未知书籍没有参考原文时不能保证；必须人工复核 |

## 9. 边界与风险

- **不能替代人工审核**：本地模型对未知书手/版式会错；集外字、异体字、左右小字、
  空白框、版面残缺、换行符都必须人工确认。
- **眉批/夹注要特别看**：本地版面按整列切分，天头的眉批和下方正文可能落在同一列文本里；
  这类页优先用路线 A（平台已把眉批、正文分成不同 line），并人工核对列序。
- **逐字框是均分**：路线 B 的逐字框按墨迹范围和字数均分，遇到大小字混排、行距不均时
  不如平台 V2 检测精准；正式作业优先保留平台字框。
- **不要批量提交未核对页**：保存会覆盖该页现有校对结果。
- **token 会过期**：过期重跑 `login`；`.msq_token.json` 不要外传/提交。
- **服务器字段可能调整**：平台前端更新过（2025-09 加接口加密），
  `markPageSubmit` 的字段若变化，先用 `fetch --mark` 拉一页真实数据对照。
- **不要绕过平台风控**：本工具只用于本人账号的正常作业，不抓取他人数据、不批量刷页。

## 10. 落地顺序与状态

| 步骤 | 状态 |
|---|---|
| 本地 OCR 生成 page、回填、预览 | 已完成（示例两页） |
| 真实账号登录、`fetch` 核对字段 | 待账号（2026-11-27） |
| 练习册一页 `work` + `preview` | 待账号 |
| `push --dry-run` | 待账号 |
| 练习册一页 `--yes`，平台第三步看落位 | 待账号、待用户确认 |
| 按分配页码逐页跑 | 待前面验证通过 |
| 小批 3–5 页检查审核反馈 | 待前面验证通过 |

原则：每页都过 `preview`；不批量提交未核对页；先练习册后正式项目。
