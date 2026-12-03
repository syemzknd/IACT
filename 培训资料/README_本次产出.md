# 本次培训资料处理产出

## 当前状态（2026-11-26）

- 视频转写、培训文档、平台接口分析、`msq_bridge` 工具、示例页填字已完成。
- **平台侧尚未登录、未提交任何数据**；等账号与分配页码后实操。
- 下一步（2026-11-27）：登录 → 拉一页核对字段 → `work` + `preview` →
  `push --dry-run` → 练习册一页 `--yes` 验证。

## 视频

- `e1b7c6a9bde10126ff012b56f1a7f7ad.mp4`：59:53 古籍 OCR 标注平台培训
- `视频转写_带时间戳.txt`：faster-whisper 转写，1555 段，带起止时间
- `视频转写_纯文本.txt`：去掉时间戳的连续文本
- `视频培训要点.md`：按四步流程整理的操作要点 + docx 硬规则

## 文档

- `OCR校对培训6.25更新.docx`：原始培训文档
- `OCR校对培训6.25更新_正文.txt`：抽取的正文（图片未含）
- `OCR识别接入标注平台方案.md`：本地 OCR 如何接入平台、主动标注、回填文字

## 工具

- `../msq_bridge/`：本地 OCR 与平台 page JSON 的桥接
  - `README.md`：用法
  - `page_model.py` / `api.py` / `preview.py` / `cli.py`

## 示例产物

- `../out/bridge/1_page.json`、`2_page.json`：本地 OCR 生成的平台 page
- `../out/bridge/1_filled.json`、`2_filled.json`：回填后的平台保存格式
- `../out/bridge/1_page.html`、`2_page.html`：字框/文字核对页
- `../out/bridge/1_filled.txt`、`2_filled.txt`：逐列文字

## 视频识别流水线产物

- `../../视频内容识别模型/out_annotation_training/`：视频内容总结 Markdown/HTML/JSON
  （已生成；本视频无烧录字幕，屏幕 OCR 主要抓到浏览器/工具栏文字，噪声较大）
- `../../视频内容识别模型/work/e1b7c6a9bde10126ff012b56f1a7f7ad/`：ASR、OCR、关键帧中间产物
