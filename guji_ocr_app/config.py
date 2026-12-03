"""Configuration: environment variables override defaults, optional config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULTS: Dict[str, Any] = {
    "ocr": {
        "engine": "openai",    # openai=本地 VLM 服务 | bimai=BiMai 逐列模型 | local=传统 OCR
        "engines": ["rapidocr"],   # 本地引擎：rapidocr/tesseract/paddleocr/cnocr（已安装才生效）
        "variants": ["orig", "enh", "bin"],   # 本地整页多预处理视角
        "bimai_long_side": 2000,   # BiMai 列图缩放后的最长边
        "bimai_prompt": "",        # 空=使用官方提示词
        "second_base_url": "http://127.0.0.1:11434/v1",   # ensemble 第二模型
        "second_model": "qwen2.5vl:3b",
        "base_url": "",        # engine=openai 时使用；必须是本地/自建地址
        "model": "",
        "models": [],
        "temperature": 0.0,
        "max_tokens": 1024,
        "timeout": 600,
        "passes": 1,
        "views": ["page"],     # 本地模式默认只用整页多预处理；halves/columns 仅 openai 模式
        "max_workers": 1,      # RapidOCR 单例，建议 1
    },
    "consensus": {
        "min_votes": 2,        # 至少多少个视角支持才直接采纳
    },
    "verify": {
        "enabled": True,
        "engine": "deepseek",  # deepseek=文本裁决 | lm=本地语言模型 | openai=本地VLM | none
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key": "",
        "window": 2,           # 目标字前后各取几个字作上下文
        "max_candidates": 4,
        "timeout": 180,
        "max_workers": 4,
        "keep_crops": False,
        "max_per_page": 40,
        "confirm_passes": 2,   # 同题换序再问一次，两次一致才改字
    },
    "langmodel": {
        "cache": "",           # 可选：字符 bigram 缓存（build-lm 生成）
    },
    "source": {
        "dir": "",             # 可选：已知版本原文目录（按页名匹配 *.txt）
        "auto_apply": False,   # 仅在高置信对齐处直接改字
    },
    "collate": {
        "enabled": True,       # 文本提案/参考原文 + 单字图像复核
        "require_glyph": True, # 没看到字形的改动一律不改
        "text_proposals": True,
        "max_edits": 12,
        "reference_min_confidence": 0.8,
        "confirm_passes": 2,
        "lm_margin": 2.0,
    },
    "correct": {
        "enabled": False,
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "temperature": 0.0,
        "max_tokens": 4096,
        "timeout": 240,
    },
    "translate": {
        "enabled": False,
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "temperature": 0.0,
        "max_tokens": 4096,
        "timeout": 300,
        "chunk_chars": 200,
        "json_mode": True,
        "faithfulness": True,  # 译后逐句忠实性自检
        "glossary": "",        # 空=app 目录下 glossary.yaml
        "context_chars": 80,   # 前后页上下文送入提示词的字数
    },
    "preprocess": {
        "upscale": 1.0,
        "max_side": 1600,   # 送本地 VLM 前的最长边上限（0=不限制）
        "superres": False,  # 识别前超分（需 opencv-contrib）
        "sr_algo": "espcn", # espcn|fsrcnn|edsr
        "sr_model": "",
        "sr_scale": 4,
        "clahe": True,
        "denoise": True,
        "deskew": True,
    },
    "layout": {
        "mode": "column",      # column | page
        "min_column_ratio": 0.35,
    },
    "normalize": {
        "traditional": True,
    },
}


@dataclass
class Config:
    ocr_engine: str = "local"
    ocr_engines: list[str] = field(default_factory=lambda: ["rapidocr"])
    ocr_variants: list[str] = field(default_factory=lambda: ["orig", "enh", "bin"])

    ocr_base_url: str = ""
    ocr_model: str = ""
    ocr_temperature: float = 0.0
    ocr_max_tokens: int = 2048
    ocr_timeout: int = 240
    ocr_api_key: str = ""
    ocr_passes: int = 1
    ocr_models: list[str] = field(default_factory=list)
    ocr_views: list[str] = field(default_factory=lambda: ["page"])
    ocr_max_workers: int = 1
    bimai_long_side: int = 2000
    bimai_prompt: str = ""
    ocr_second_base_url: str = "http://127.0.0.1:11434/v1"
    ocr_second_model: str = "qwen2.5vl:3b"

    consensus_min_votes: int = 2

    verify_enabled: bool = True
    verify_engine: str = "deepseek"
    verify_base_url: str = "https://api.deepseek.com/v1"
    verify_model: str = "deepseek-chat"
    verify_api_key: str = ""
    verify_window: int = 2
    verify_max_candidates: int = 4
    verify_timeout: int = 180
    verify_max_workers: int = 4
    verify_keep_crops: bool = False
    verify_max_per_page: int = 40
    verify_confirm_passes: int = 2

    langmodel_cache: str = ""

    source_dir: str = ""
    source_auto_apply: bool = False

    collate_enabled: bool = True
    collate_require_glyph: bool = True
    collate_text_proposals: bool = True
    collate_max_edits: int = 12
    collate_reference_min_confidence: float = 0.8
    collate_confirm_passes: int = 2
    collate_lm_margin: float = 2.0

    correct_enabled: bool = False
    correct_base_url: str = "https://api.deepseek.com/v1"
    correct_model: str = "deepseek-chat"
    correct_temperature: float = 0.0
    correct_max_tokens: int = 4096
    correct_timeout: int = 240
    correct_api_key: str = ""

    translate_enabled: bool = False
    translate_base_url: str = "https://api.deepseek.com/v1"
    translate_model: str = "deepseek-chat"
    translate_temperature: float = 0.0
    translate_max_tokens: int = 4096
    translate_timeout: int = 300
    translate_chunk_chars: int = 200
    translate_json_mode: bool = True
    translate_api_key: str = ""
    translate_faithfulness: bool = True
    translate_glossary: str = ""
    translate_context_chars: int = 80

    upscale: float = 1.0
    max_side: int = 1600
    superres_enabled: bool = False
    sr_algo: str = "espcn"
    sr_model: str = ""
    sr_scale: int = 4
    clahe: bool = True
    denoise: bool = True
    deskew: bool = True

    layout_mode: str = "column"
    min_column_ratio: float = 0.35
    normalize_traditional: bool = True

    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        data = {k: dict(v) for k, v in DEFAULTS.items()}
        cfg_file = Path(path) if path else Path(__file__).with_name("config.yaml")
        if cfg_file.exists():
            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            for section, values in loaded.items():
                if isinstance(values, dict):
                    data.setdefault(section, {}).update(values)
                else:
                    data[section] = values

        ocr = data["ocr"]
        ocr_key = os.environ.get("GUJI_OCR_API_KEY", "")
        cons = data["consensus"]
        ver = data["verify"]
        lm = data["langmodel"]
        src = data["source"]
        col = data.get("collate", {})
        corr = data["correct"]
        corr_key = os.environ.get("DEEPSEEK_API_KEY", "")
        tr = data["translate"]
        tr_key = os.environ.get("DEEPSEEK_API_KEY", "")
        pre = data["preprocess"]
        lay = data["layout"]
        nrm = data.get("normalize", {})

        models = ocr.get("models") or []
        if isinstance(models, str):
            models = [models]
        views = ocr.get("views") or ["page"]
        if isinstance(views, str):
            views = [views]
        engines = ocr.get("engines") or ["rapidocr"]
        if isinstance(engines, str):
            engines = [engines]
        variants = ocr.get("variants") or ["orig", "enh", "bin"]
        if isinstance(variants, str):
            variants = [variants]

        ocr_base = os.environ.get("GUJI_OCR_BASE_URL", ocr.get("base_url", ""))
        if not ocr_key and ("127.0.0.1" in ocr_base or "localhost" in ocr_base):
            ocr_key = "ollama"
        verify_base = os.environ.get("GUJI_VERIFY_BASE_URL",
                                     ver.get("base_url") or tr["base_url"])
        verify_key = os.environ.get("GUJI_VERIFY_API_KEY",
                                    ver.get("api_key") or tr_key)
        if not verify_key and ("127.0.0.1" in verify_base
                               or "localhost" in verify_base):
            verify_key = "ollama"

        source_dir = str(src.get("dir", "") or "")
        if source_dir and not os.path.isabs(source_dir) and cfg_file.exists():
            source_dir = str((cfg_file.parent / source_dir).resolve())

        lm_cache = os.environ.get("GUJI_LM_CACHE", lm.get("cache") or "")
        if lm_cache and not os.path.isabs(lm_cache) and cfg_file.exists():
            lm_cache = str((cfg_file.parent / lm_cache).resolve())

        return cls(
            ocr_engine=str(ocr.get("engine", "local")),
            ocr_engines=[str(e) for e in engines],
            ocr_variants=[str(v) for v in variants],
            ocr_base_url=ocr_base,
            ocr_model=os.environ.get("GUJI_OCR_MODEL", ocr.get("model", "")),
            ocr_temperature=float(os.environ.get("GUJI_OCR_TEMPERATURE", ocr.get("temperature", 0.0))),
            ocr_max_tokens=int(os.environ.get("GUJI_OCR_MAX_TOKENS", ocr.get("max_tokens", 2048))),
            ocr_timeout=int(os.environ.get("GUJI_OCR_TIMEOUT", ocr.get("timeout", 240))),
            ocr_api_key=os.environ.get("GUJI_OCR_API_KEY", ocr_key),
            ocr_passes=int(os.environ.get("GUJI_OCR_PASSES", ocr.get("passes", 1))),
            ocr_models=[str(m) for m in models],
            ocr_views=[str(v) for v in views],
            ocr_max_workers=int(ocr.get("max_workers", 1)),
            bimai_long_side=int(ocr.get("bimai_long_side", 2000)),
            bimai_prompt=str(ocr.get("bimai_prompt", "") or ""),
            ocr_second_base_url=os.environ.get(
                "GUJI_SECOND_BASE_URL", ocr.get("second_base_url", "")),
            ocr_second_model=os.environ.get(
                "GUJI_SECOND_MODEL", ocr.get("second_model", "")),
            consensus_min_votes=int(cons.get("min_votes", 2)),
            verify_enabled=bool(ver.get("enabled", True)),
            verify_engine=os.environ.get("GUJI_VERIFY_ENGINE", ver.get("engine", "deepseek")),
            verify_base_url=os.environ.get("GUJI_VERIFY_BASE_URL",
                                           ver.get("base_url") or tr["base_url"]),
            verify_model=os.environ.get("GUJI_VERIFY_MODEL",
                                        ver.get("model") or tr["model"]),
            verify_api_key=os.environ.get("GUJI_VERIFY_API_KEY",
                                          ver.get("api_key") or tr_key),
            verify_window=int(ver.get("window", 2)),
            verify_max_candidates=int(ver.get("max_candidates", 4)),
            verify_timeout=int(ver.get("timeout", 180)),
            verify_max_workers=int(ver.get("max_workers", 4)),
            verify_keep_crops=bool(ver.get("keep_crops", False)),
            verify_max_per_page=int(ver.get("max_per_page", 40)),
            verify_confirm_passes=int(ver.get("confirm_passes", 2)),
            langmodel_cache=lm_cache,
            source_dir=source_dir,
            source_auto_apply=bool(src.get("auto_apply", False)),
            collate_enabled=bool(col.get("enabled", True)),
            collate_require_glyph=bool(col.get("require_glyph", True)),
            collate_text_proposals=bool(col.get("text_proposals", True)),
            collate_max_edits=int(col.get("max_edits", 12)),
            collate_reference_min_confidence=float(
                col.get("reference_min_confidence", 0.8)),
            collate_confirm_passes=int(col.get("confirm_passes", 2)),
            collate_lm_margin=float(col.get("lm_margin", 2.0)),
            correct_enabled=bool(corr.get("enabled", False)),
            correct_base_url=corr["base_url"],
            correct_model=corr["model"],
            correct_temperature=corr["temperature"],
            correct_max_tokens=corr["max_tokens"],
            correct_timeout=corr["timeout"],
            correct_api_key=os.environ.get("GUJI_CORRECT_API_KEY", corr_key),
            translate_enabled=bool(tr.get("enabled", False)),
            translate_base_url=os.environ.get("GUJI_TRANSLATE_BASE_URL", tr["base_url"]),
            translate_model=os.environ.get("GUJI_TRANSLATE_MODEL", tr["model"]),
            translate_temperature=float(tr["temperature"]),
            translate_max_tokens=int(tr["max_tokens"]),
            translate_timeout=int(tr["timeout"]),
            translate_chunk_chars=int(tr.get("chunk_chars", 200)),
            translate_json_mode=bool(tr.get("json_mode", True)),
            translate_faithfulness=bool(tr.get("faithfulness", True)),
            translate_glossary=str(tr.get("glossary", "") or ""),
            translate_context_chars=int(tr.get("context_chars", 80)),
            translate_api_key=os.environ.get("GUJI_TRANSLATE_API_KEY", tr_key),
            upscale=float(pre["upscale"]),
            max_side=int(pre.get("max_side", 1600)),
            superres_enabled=bool(pre.get("superres", False)),
            sr_algo=str(pre.get("sr_algo", "espcn")),
            sr_model=os.environ.get("GUJI_SR_MODEL", pre.get("sr_model", "") or ""),
            sr_scale=int(pre.get("sr_scale", 4)),
            clahe=bool(pre["clahe"]),
            denoise=bool(pre["denoise"]),
            deskew=bool(pre["deskew"]),
            layout_mode=str(lay["mode"]),
            min_column_ratio=float(lay["min_column_ratio"]),
            normalize_traditional=bool(nrm.get("traditional", True)),
            extra=data,
        )
