# 本地古籍语料目录

`reference_finder` 会用 ripgrep 在这里按短语检索，作为维基文库之外的参考源。

## 已登记

见 `registry.json`。当前已克隆 Kanripo 4 种子集：

- `KR2a0007` 前漢書
- `KR3e0028` 證類本草
- `KR3e0079` 本草綱目
- `KR4c0062` 箋註評點李長吉歌詩

## 推荐语料

- **Kanripo 漢籍リポジトリ**（CC BY-SA 4.0）
  - GitHub: `https://github.com/kanripo`
  - 克隆所需文本到 `data/corpus/kanripo/`（org-mode 纯文本）。
- **殆知阁 daizhigev20**（古籍原文公有领域；整理文本版权自行核对）
  - GitHub: `https://github.com/daizhige-org/daizhigev20`
  - 克隆 `data` 分支到 `data/corpus/daizhige/`（约 2GB）。

## 使用

在 `config.json` 的 `corpus_sources` 中登记目录即可：

```json
{"name": "kanripo", "path": "msq_auto/data/corpus/kanripo", "license": "CC BY-SA 4.0"}
```

`sample/` 是本地测试样例，可删除。

## 许可

- Kanripo: CC BY-SA 4.0，使用时保留来源与许可。
- 殆知阁: 古籍原文属公有领域；现代标点/校记的版权需自行核对。
- 不要抓取明确禁止自动下载的站点（如 ctext）。
