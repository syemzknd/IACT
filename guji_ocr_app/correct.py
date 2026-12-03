"""Optional LLM proof-reading of OCR output."""

from __future__ import annotations

from .engine import TextLLMClient

SYSTEM = """你是古籍校勘专家。用户给出的是行书/草书古籍的 OCR 结果，按竖排从右到左排列，每列一行。
请只修正明显的 OCR 误识（形近字、笔画粘连造成的错字），依据上下文和古文用词判断。
严格遵守：
1. 不得增删任何字，每一列的字数必须与输入完全相同。
2. 不转繁简，不补标点，不改写句子。
3. 人名、地名、书名等专名保持原样，除非字形明显有误。
4. 无法确定的地方保持原样。
5. 输出与输入相同的行结构，只输出修正后的文字，不加任何解释。"""


def proofread(client: TextLLMClient, text: str) -> str:
    return client.chat(SYSTEM, "OCR 结果如下：\n" + text).strip()
