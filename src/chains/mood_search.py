"""
Mood-to-meditation chain.

Two-step LCEL chain:
  Step 1: LLM extracts structured retrieval parameters from the user's mood description
  Step 2: Retrieve matching segments using extracted parameters
  Step 3: LLM formats a recommendation response

Demonstrates chaining multiple LLM calls with structured intermediate output.
"""

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, Runnable

from src.retrieval.metadata_filter import build_metadata_filter_retriever
from src.vectorstore.store import MeditationVectorStore

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是冥想推荐系统。根据用户描述的心情或需求，提取检索参数。

返回严格的 JSON 格式（不要有额外文字）：
{{
  "desired_phase": "breathing" | "induction" | "visualization" | "affirmation" | "closing" | null,
  "dominant_emotion": "calm" | "happy" | "melancholic" | null,
  "min_avg_pause": <float 秒，如需要缓慢节奏则设为3.0，否则null>,
  "brainwave_band": "theta" | "delta" | "alpha" | null,
  "semantic_query": "<用中文描述用户最需要的内容，用于语义检索>",
  "reasoning": "<一句话解释你的判断>"
}}

参考规则：
- 焦虑/压力大 → phase=breathing 或 induction，min_avg_pause=2.5，emotion=calm
- 睡眠困难 → brainwave_band=delta，phase=induction
- 需要自信/积极 → phase=affirmation，emotion=happy
- 想放松冥想 → brainwave_band=theta，phase=induction
- 需要引导进入状态 → phase=visualization"""),
    ("human", "用户说：{mood_description}"),
])

RECOMMENDATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是冥想推荐专家。根据检索到的冥想片段，为用户提供个性化推荐。

以下是匹配到的片段：
{retrieved}

用户的需求：{mood_description}
检索参数（供参考）：{params}

请：
1. 推荐最合适的 1-2 个片段，说明推荐理由
2. 解释为什么这些片段适合用户当前状态
3. 如果适合，说明建议的使用方式（时间、姿势等）

回答请简洁友善。"""),
    ("human", "请给出推荐。"),
])


def _format_retrieved(docs) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        parts.append(
            f"片段{i}｜产品={m.get('product_id')} 方法={m.get('method_name')} "
            f"阶段={m.get('phase')} 停顿={m.get('avg_pause', 0):.1f}s\n"
            f"文本：{doc.page_content[:120]}..."
        )
    return "\n\n".join(parts) if parts else "未找到匹配片段。"


def build_mood_search_chain(vs: MeditationVectorStore, llm: BaseChatModel) -> Runnable:
    """
    Build a mood-to-meditation recommendation chain.

    Input:  str (mood description in natural language)
    Output: str (recommendation text)
    """
    str_parser = StrOutputParser()

    def extract_and_retrieve(mood_description: str) -> dict:
        # Step 1: Extract retrieval parameters
        raw = (EXTRACTION_PROMPT | llm | str_parser).invoke(
            {"mood_description": mood_description}
        )
        try:
            params = json.loads(raw)
        except json.JSONDecodeError:
            # Graceful fallback: semantic-only search
            params = {"semantic_query": mood_description}

        # Step 2: Retrieve with extracted parameters
        retriever = build_metadata_filter_retriever(
            vs=vs,
            k=4,
            phase=params.get("desired_phase"),
            dominant_emotion=params.get("dominant_emotion"),
            min_avg_pause=params.get("min_avg_pause"),
            brainwave_band=params.get("brainwave_band"),
        )
        query = params.get("semantic_query", mood_description)
        docs = retriever.invoke(query)

        return {
            "mood_description": mood_description,
            "params": json.dumps(params, ensure_ascii=False, indent=2),
            "retrieved": _format_retrieved(docs),
            "raw_docs": docs,
        }

    recommendation_chain = RECOMMENDATION_PROMPT | llm | str_parser

    return RunnableLambda(extract_and_retrieve) | RunnablePassthrough.assign(
        answer=recommendation_chain
    )
