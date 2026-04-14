"""
RAG Q&A chain using LCEL (LangChain Expression Language).

Demonstrates the canonical RAG pattern:
  retriever → format_docs → prompt → LLM → output_parser
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, Runnable

SYSTEM_PROMPT = """你是一个冥想内容专家，专门分析现实转换（Reality Shifting）引导冥想的文本数据。

你的知识库包含多个冥想产品的分段文本，每段附有：
- 情绪向量（8维）：[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
  数值通常极小（0.001-0.015），冥想内容以 calm 为主
- 停顿时长（avg_pause / max_pause）：较长的停顿标志着重要的反思或肯定时刻
- 脑波频段（theta=冥想/创意，delta=深睡眠，alpha=放松专注）
- 脚本阶段（intro/breathing/induction/visualization/affirmation/closing 等）

请根据以下检索到的上下文回答问题。引用具体产品和方法名称时请标明。

上下文：
{context}"""

HUMAN_TEMPLATE = "{question}"


def _format_docs(docs) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        header = (
            f"[片段 {i}] 产品={m.get('product_id', '?')} | "
            f"方法={m.get('method_name', '?')} | "
            f"阶段={m.get('phase', '?')} | "
            f"停顿={m.get('avg_pause', 0):.1f}s | "
            f"情绪={m.get('dominant_emotion', '?')}"
        )
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_qa_chain(retriever, llm: BaseChatModel) -> Runnable:
    """
    Build a RAG Q&A chain.

    Input:  str (question)
    Output: str (answer)

    LCEL pipeline:
      {"context": retriever | format_docs, "question": passthrough}
      → prompt → llm → str_parser
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_TEMPLATE),
    ])

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
