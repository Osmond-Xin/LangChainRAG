"""
Self-Query Retriever.

The most impressive retrieval pattern for a portfolio demo:
the user asks a natural language question, and the LLM automatically
decomposes it into a semantic query + structured metadata filters.

Example:
  Input:  "找 Train 方法里有长停顿的可视化引导片段"
  Output: query="可视化引导", filter={method_name="Train", phase="visualization", avg_pause>4.0}
"""

from __future__ import annotations

from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_core.language_models import BaseChatModel

from src.vectorstore.store import MeditationVectorStore

# Describe each filterable metadata field to the LLM.
# Clear descriptions are critical — they determine filter quality.
METADATA_FIELD_INFO = [
    AttributeInfo(
        name="method_name",
        description=(
            "The meditation method name. Known values: Julia, Train, Alice, Lucid Dream, "
            "Hug, Estelle, Void State, Raindrop, Waiting Room, Intention, Red Door, "
            "Double Staircase, Raven, Sunni, 5 Senses, ADHD, or Product-XX."
        ),
        type="string",
    ),
    AttributeInfo(
        name="phase",
        description=(
            "The structural phase within the meditation script. Values: "
            "'intro' (greeting and channel promotion), "
            "'setup' (position and preparation), "
            "'breathing' (deep breathing exercises), "
            "'induction' (relaxation, body scan, consciousness deepening), "
            "'visualization' (method-specific imagery and guided scenes), "
            "'affirmation' (repeated self-affirmation statements like '我是…'), "
            "'interactive' (questions directed at the listener), "
            "'closing' (return to waking state and farewell), "
            "'unknown' (uncategorised)."
        ),
        type="string",
    ),
    AttributeInfo(
        name="dominant_emotion",
        description=(
            "The dominant emotion in the segment's emotion vector. "
            "Values: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm. "
            "Meditation segments are almost always 'calm', with occasional 'happy'."
        ),
        type="string",
    ),
    AttributeInfo(
        name="avg_pause",
        description=(
            "Average pause duration in seconds between sentences in this segment. "
            "Higher values indicate slower, more contemplative pacing. "
            "Range: 0.0 – 8.0 seconds."
        ),
        type="float",
    ),
    AttributeInfo(
        name="max_pause",
        description=(
            "Maximum pause duration in seconds in this segment. "
            "Pauses > 5 seconds mark significant reflection or affirmation moments."
        ),
        type="float",
    ),
    AttributeInfo(
        name="brainwave_band",
        description=(
            "Target brainwave frequency band from binaural beats configuration. "
            "Values: 'delta' (< 4 Hz, deep sleep), 'theta' (4–8 Hz, meditation/creativity), "
            "'alpha' (8–13 Hz, relaxed focus), 'beta' (> 13 Hz, active thinking), 'none' (no binaural)."
        ),
        type="string",
    ),
    AttributeInfo(
        name="emotion_intensity",
        description=(
            "Sum of all 8 emotion vector values. Higher values indicate more emotionally "
            "expressive segments. Range: 0.0 – ~0.05 for most meditation content."
        ),
        type="float",
    ),
    AttributeInfo(
        name="duration",
        description="Duration of this segment in seconds.",
        type="float",
    ),
    AttributeInfo(
        name="sentence_count",
        description="Number of sentences in this segment.",
        type="integer",
    ),
    AttributeInfo(
        name="total_product_duration",
        description="Total duration of the full meditation product this segment belongs to, in seconds.",
        type="float",
    ),
]

DOCUMENT_CONTENT_DESCRIPTION = (
    "Chinese guided meditation transcript segments. Each segment is a coherent phase "
    "of a reality-shifting meditation (现实转换引导冥想), containing text, emotional "
    "speech synthesis parameters, and timing information."
)


def build_self_query_retriever(
    vs: MeditationVectorStore,
    llm: BaseChatModel,
    k: int = 5,
    enable_limit: bool = True,
) -> SelfQueryRetriever:
    """
    Build a SelfQueryRetriever that translates natural language questions
    into (semantic query, metadata filter) pairs automatically.

    The LLM interprets the user's query and extracts structured constraints,
    enabling precise filtering without the user needing to know the schema.
    """
    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vs.store,
        document_contents=DOCUMENT_CONTENT_DESCRIPTION,
        metadata_field_info=METADATA_FIELD_INFO,
        enable_limit=enable_limit,
        search_kwargs={"k": k},
    )
