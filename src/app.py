"""
Streamlit demo app for the Meditation RAG system.

Three tabs:
  1. 智能问答  — RAG Q&A over meditation content
  2. 多策略对比 — Side-by-side comparison of 4 retrieval strategies
  3. 情绪探索  — Mood-driven segment discovery

Run:
  streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from langchain_openai import ChatOpenAI

from src.config import settings
from src.vectorstore.store import MeditationVectorStore, build_embedding_model

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="冥想 RAG Demo",
    page_icon="🧘",
    layout="wide",
)

# ─── Cached resources ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="加载向量库...")
def get_vectorstore() -> MeditationVectorStore:
    embeddings = build_embedding_model(
        provider=settings.embedding_provider,
        api_url=settings.api_url,
        api_key=settings.api_key,
        api_proxy_token=settings.api_proxy_token,
    )
    return MeditationVectorStore(
        embeddings=embeddings,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )


@st.cache_resource(show_spinner="初始化 LLM...")
def get_llm() -> ChatOpenAI:
    extra_headers = {}
    if settings.api_proxy_token:
        extra_headers["X-Proxy-Token"] = settings.api_proxy_token
    return ChatOpenAI(
        base_url=settings.api_url,
        api_key=settings.api_key,
        model=settings.model_name,
        temperature=0.3,
        default_headers=extra_headers if extra_headers else None,
    )


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧘 冥想 RAG Demo")
    st.caption(f"模型: `{settings.model_name}`")
    st.caption(f"Embedding: `{settings.embedding_provider}`")
    st.divider()

    # Data ingestion section
    st.subheader("数据导入")
    source_dir = st.text_input(
        "Pluto 产品目录路径",
        value=settings.pluto_product_dir or "",
        placeholder="/path/to/pluto/src/product",
    )
    col_a, col_b = st.columns(2)
    ingest_btn = col_a.button("导入数据", use_container_width=True)
    force_btn = col_b.button("强制重导", use_container_width=True)

    if ingest_btn or force_btn:
        if not source_dir:
            st.error("请输入产品目录路径")
        else:
            from src.ingestion.pipeline import ingest_pluto_dir
            vs = get_vectorstore()
            with st.spinner("导入中..."):
                result = ingest_pluto_dir(
                    product_base_dir=Path(source_dir),
                    vectorstore=vs,
                    skip_existing=not force_btn,
                )
            st.success(
                f"完成: {result['products']} 个产品, "
                f"{result['segments']} 个片段, "
                f"跳过 {result['skipped']} 个"
            )
            st.cache_resource.clear()
            st.rerun()

    st.divider()

    # Vector store stats
    st.subheader("向量库统计")
    try:
        vs = get_vectorstore()
        stats = vs.get_stats()
        st.metric("总片段数", stats["total_segments"])
        st.metric("产品数量", stats["total_products"])

        if stats["methods"]:
            with st.expander("方法分布"):
                for method, count in list(stats["methods"].items())[:8]:
                    st.text(f"{method}: {count}")

        if stats["phases"]:
            with st.expander("阶段分布"):
                for phase, count in stats["phases"].items():
                    st.text(f"{phase}: {count}")
    except Exception as e:
        st.warning(f"向量库未就绪: {e}")

# ─── Main tabs ────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["💬 智能问答", "🔍 多策略对比", "🌈 情绪探索"])

# ══════════════════════════════════════════════════════════
# Tab 1: RAG Q&A
# ══════════════════════════════════════════════════════════
with tab1:
    st.header("智能问答")
    st.caption("使用 LangChain LCEL 构建的 RAG 问答链，支持对全部冥想内容提问。")

    from src.chains.qa_chain import build_qa_chain
    from src.retrieval.semantic import build_semantic_retriever

    qa_strategy = st.radio(
        "检索策略",
        ["语义检索", "Self-Query (智能过滤)"],
        horizontal=True,
    )

    question = st.text_input(
        "提问",
        placeholder="例：哪个产品有最多的肯定句？Train 方法的可视化阶段描述了什么？",
    )

    if st.button("提问", key="qa_ask") and question:
        try:
            vs = get_vectorstore()
            llm = get_llm()

            if qa_strategy == "语义检索":
                retriever = build_semantic_retriever(vs, k=5)
            else:
                from src.retrieval.self_query import build_self_query_retriever
                retriever = build_self_query_retriever(vs, llm, k=5)

            chain = build_qa_chain(retriever, llm)

            with st.spinner("检索 + 生成回答..."):
                # Stream the answer
                answer_box = st.empty()
                full_answer = ""
                for chunk in chain.stream(question):
                    full_answer += chunk
                    answer_box.markdown(full_answer)

            # Show retrieved sources
            with st.expander("查看引用来源"):
                source_docs = retriever.invoke(question)
                for i, doc in enumerate(source_docs, 1):
                    m = doc.metadata
                    st.markdown(
                        f"**片段 {i}** | 产品 `{m.get('product_id')}` | "
                        f"方法 `{m.get('method_name')}` | "
                        f"阶段 `{m.get('phase')}` | "
                        f"停顿 `{m.get('avg_pause', 0):.1f}s`"
                    )
                    st.text(doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""))
                    st.divider()

        except Exception as e:
            st.error(f"错误: {e}")

# ══════════════════════════════════════════════════════════
# Tab 2: Multi-Strategy Comparison
# ══════════════════════════════════════════════════════════
with tab2:
    st.header("多策略检索对比")
    st.caption(
        "同一查询在 4 种检索策略下的结果对比，展示各策略的优势和差异。"
        "\n\n这是 RAG 系统的核心工程亮点：不同策略适合不同查询类型。"
    )

    compare_query = st.text_input(
        "输入查询",
        placeholder="例：深呼吸放松  |  我是光  |  Train 方法可视化",
        key="compare_query",
    )

    # Metadata filter controls
    with st.expander("元数据过滤参数（用于策略 2）"):
        col1, col2, col3 = st.columns(3)
        filter_phase = col1.selectbox(
            "阶段",
            ["(不限)", "intro", "setup", "breathing", "induction",
             "visualization", "affirmation", "interactive", "closing"],
        )
        filter_emotion = col2.selectbox(
            "主导情绪",
            ["(不限)", "calm", "happy", "melancholic", "sad"],
        )
        filter_band = col3.selectbox(
            "脑波频段",
            ["(不限)", "theta", "delta", "alpha", "none"],
        )
        filter_pause = st.slider("最小平均停顿 (秒)", 0.0, 6.0, 0.0, 0.5)

    if st.button("并行检索 4 种策略", key="compare_run") and compare_query:
        try:
            vs = get_vectorstore()
            llm = get_llm()

            from src.retrieval.ensemble import build_ensemble_retriever
            from src.retrieval.metadata_filter import build_metadata_filter_retriever
            from src.retrieval.self_query import build_self_query_retriever
            from src.retrieval.semantic import build_semantic_retriever

            strategies = {
                "1️⃣ 语义检索": build_semantic_retriever(vs, k=4),
                "2️⃣ 元数据过滤": build_metadata_filter_retriever(
                    vs, k=4,
                    phase=None if filter_phase == "(不限)" else filter_phase,
                    dominant_emotion=None if filter_emotion == "(不限)" else filter_emotion,
                    brainwave_band=None if filter_band == "(不限)" else filter_band,
                    min_avg_pause=filter_pause if filter_pause > 0 else None,
                ),
                "3️⃣ Self-Query": build_self_query_retriever(vs, llm, k=4),
                "4️⃣ Ensemble (RRF)": build_ensemble_retriever(vs, llm, k=4),
            }

            cols = st.columns(4)
            for col, (name, retriever) in zip(cols, strategies.items()):
                with col:
                    st.subheader(name)
                    with st.spinner("检索..."):
                        try:
                            docs = retriever.invoke(compare_query)
                        except Exception as e:
                            st.error(str(e))
                            docs = []

                    for i, doc in enumerate(docs, 1):
                        m = doc.metadata
                        with st.container(border=True):
                            st.caption(
                                f"#{i} `{m.get('method_name', '?')}` · "
                                f"`{m.get('phase', '?')}`"
                            )
                            st.caption(
                                f"⏸ {m.get('avg_pause', 0):.1f}s · "
                                f"💫 {m.get('dominant_emotion', '?')} · "
                                f"🧠 {m.get('brainwave_band', 'none')}"
                            )
                            st.text(
                                doc.page_content[:100] +
                                ("..." if len(doc.page_content) > 100 else "")
                            )

        except Exception as e:
            st.error(f"错误: {e}")

# ══════════════════════════════════════════════════════════
# Tab 3: Mood Explorer
# ══════════════════════════════════════════════════════════
with tab3:
    st.header("情绪探索")
    st.caption(
        "描述你的心情或需求，系统自动分析并推荐最匹配的冥想片段。\n"
        "展示 LLM 提取结构化参数 → 元数据过滤检索 → 个性化推荐的完整链路。"
    )

    mood_input = st.text_area(
        "描述你的状态",
        placeholder=(
            "例：\n"
            "- 今天工作压力很大，焦虑睡不着\n"
            "- 想要增强自信，肯定自我\n"
            "- 想进入深度冥想，做现实转换练习"
        ),
        height=100,
    )

    if st.button("推荐冥想片段", key="mood_search") and mood_input:
        try:
            vs = get_vectorstore()
            llm = get_llm()

            from src.chains.mood_search import build_mood_search_chain
            chain = build_mood_search_chain(vs, llm)

            with st.spinner("分析情绪 + 检索 + 生成推荐..."):
                result = chain.invoke(mood_input)

            # Show extracted parameters
            with st.expander("LLM 提取的检索参数"):
                st.code(result.get("params", "{}"), language="json")

            # Show recommendation
            st.subheader("推荐")
            st.markdown(result.get("answer", ""))

            # Show raw retrieved segments
            raw_docs = result.get("raw_docs", [])
            if raw_docs:
                st.subheader("匹配片段")
                for i, doc in enumerate(raw_docs, 1):
                    m = doc.metadata
                    with st.expander(
                        f"片段 {i} | {m.get('method_name', '?')} · "
                        f"{m.get('phase', '?')} · "
                        f"停顿{m.get('avg_pause', 0):.1f}s"
                    ):
                        st.text(doc.page_content)

                        # Show emotion values as a mini chart
                        import pandas as pd
                        emo_data = {
                            "happy": m.get("emo_happy", 0),
                            "calm": m.get("emo_calm", 0),
                            "melancholic": m.get("emo_melancholic", 0),
                            "sad": m.get("emo_sad", 0),
                            "surprised": m.get("emo_surprised", 0),
                        }
                        emo_df = pd.DataFrame.from_dict(
                            emo_data, orient="index", columns=["value"]
                        )
                        st.bar_chart(emo_df)

        except Exception as e:
            st.error(f"错误: {e}")
