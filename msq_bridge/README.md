# 本地 OCR → 美斯齐标注平台 桥接

把本仓库 `guji_ocr_app` 的识别结果（BiMai + Qwen3B + 证据校勘）带到
`http://www.msqonline.com:85`（`ocr.msqonline.com` 同一套前端）的作业流程里，
让机器先画框、先填字，人工只做核对。

## 当前状态（2026-11-26）

- 已实现并在示例页跑通：`convert / fill / preview / login / fetch / work / push`。
- 已复现保存接口的 AES+RSA 混合加密。
- **尚未用真实账号登录，也未向平台提交过任何页面。**
- 下一步（2026-11-27）：拿到账号后先 `login` → `fetch` 一页核对真实字段 →
  `work` + `preview` → `push --dry-run` → 练习册一页 `--yes` 验证。

平台前端把一页数据存成 `page` JSON（从前端 bundle 还原）：

```text
page = {
  width, height, direction: "V",
  lines: [                      # 一列 = 一条 line，竖排从右到左
    { left, top, width, height, indexSort, sortIndex,
      words: [                  # 一个字框 = 一个 word，列内从上到下
        { text, left, top, width, height, orderNumber,
          score, choices, undis }
      ] }
  ]
}
```

平台作业分四步：**画框（切分/标注）→ 排序 → 校对文字 → TXT 确认**。
本工具覆盖第 1、2 步（自动生成框和顺序）和第 3 步（回填文字）。

## 两种接入方式

### A. 保留平台字框，只回填文字（推荐）

平台已经跑过机器切分，字框通常比自己均分的准。用本地 OCR 的整列文字
按字符序列对齐到平台每个字框，只改 `text`，不动坐标。

```powershell
# 一条命令：拉平台页 + 下载图 + 本地 OCR + 回填 + 预览
python -m msq_bridge.cli work --book-id 260020260310000042 --page-num 53 --dir work/page53

# 也可以分步
python -m msq_bridge.cli fetch --book-id 260020260310000042 --page-num 53 --out work/page53/page.json
python -m msq_bridge.cli fill  --page work/page53/page.json --result work/page53/ocr/page53.json --out work/page53/filled.json --image work/page53/page53.jpg
python -m msq_bridge.cli preview --page work/page53/filled.json --image work/page53/page53.jpg --out work/page53/preview.html
python -m msq_bridge.cli push  --book-id 260020260310000042 --page-num 53 --page work/page53/filled.json --dry-run
```

`work` 依赖本地两个模型服务（BiMai:8800、Ollama:11434）已启动。
同一目录重复运行会自动复用 `ocr/` 里的结果；要重跑识别加 `--refresh-ocr`。

### B. 本地生成框 + 文字，整页写入（平台没识别或字框很差）

```powershell
python -m msq_bridge.cli convert --result out/final_100b/1.json --image 待识别古籍图片/示例/1.jpg --out out/bridge/1_page.json
python -m msq_bridge.cli push --book-id <ID> --page-num <页> --page out/bridge/1_page.json --mark --dry-run
```

`convert` 会按列内**墨迹边缘范围**均分逐字框，避开天头空白；但它仍是均分，
字框精度不如平台自带切分。只建议在平台字框缺失/错乱时使用。

## 登录

平台登录带图形验证码，用浏览器登录一次，把 token 存到本地：

```powershell
python -m msq_bridge.cli login --user msq你的名字
# 在弹出的浏览器里输入密码和验证码，登录成功后自动保存 .msq_token.json
```

token 会过期；接口返回未授权时重跑一次 `login`。
`.msq_token.json` 不要提交到任何仓库。

## 接口与加密

| 用途 | 接口 |
|---|---|
| 取校对页结果 | `POST /api/ocrResults/readPageResult` `{bookId,pageNum}` |
| 保存校对结果 | `POST /api/ocrResults/proofread/PageResult`（加密） |
| 取标注/切分页 | `POST /api/ocrResults/markPageDetail` |
| 提交标注/切分 | `POST /api/ocrResults/markPageSubmit` |
| 页面图片 | `GET /api/bookImages/{bookId}/{pageNum}` |

保存校对结果的明文是
`{userId, bookId, pageNum, content: JSON.stringify(page), isDeleteInDoubt, formatText}`，
再用 AES-256-CBC（PKCS7）+ RSA-1024/PKCS1v15 混合加密成
`{encryptedData, iv, encryptedAESKey}`。`api.py` 已用 `cryptography` 实现，
不需要在浏览器里手动调用前端函数。

## 填充规则（与培训文档一致）

- `fill` 只改文字，**不动字框**；框数不够时在同一列补框并重排序号。
- 本地文字比平台字框少时，多出的框留空并计入 `blank`，需人工补空白字/存疑字。
- 平台要求一字一框；`fill` 发现一个框里塞多字时会拆框（`added` 计数）。
- 提交前必须过 `preview`：绿框=空框、橙框=存疑，和原图逐字核对。
- 集外字、异体字、小字括号、换行符仍按培训文档人工处理；
  本工具只负责把机器识别文字放到对应字框里。

## 安全边界

- `push` 默认只做本地校验；真实写入必须显式加 `--yes`。
- 不要批量提交未核对的页；平台保存会覆盖该页现有校对结果。
- 先在练习册/测试书上跑一页，确认 `preview` 与平台显示一致再上正式任务。

## 代码

- `page_model.py`：page 结构、均分框、按平台字框对齐回填、校验
- `api.py`：登录、取页、保存、混合加密
- `preview.py`：离线核对 HTML
- `cli.py`：`convert / fill / preview / login / fetch / push`
