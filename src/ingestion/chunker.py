"""
Phase-aware chunker for guided meditation transcripts.

Instead of generic fixed-size splitting, this chunker understands the semantic
structure of guided meditations and groups sentences into coherent phases.
This produces much higher quality retrieval units than naive chunking.
"""

from __future__ import annotations

from src.models.meditation import (
    EMOTION_LABELS,
    BinauralBeats,
    MeditationProduct,
    MeditationSegment,
    MeditationSentence,
)

# --- Phase detection rules ---
# Each phase maps to a list of trigger keywords found in the sentence text.
# Order matters: more specific patterns should come first.

PHASE_PATTERNS: list[tuple[str, list[str]]] = [
    ("intro", [
        "大家好", "我是爱森", "一键三连", "patreon", "Patreon",
        "引导冥想的博主", "订阅", "关注",
    ]),
    ("breathing", [
        "吸气", "呼气", "深呼吸", "呼出", "憋住", "屏住",
        "吸一口气", "缓缓地吸", "缓缓地呼", "深深地吸",
    ]),
    ("setup", [
        "舒适的姿势", "躺下", "坐下", "闭上眼睛", "找一个",
        "准备好", "处理好", "轻轻地闭", "找个舒服",
    ]),
    ("affirmation", [
        "我是转移", "我已经", "这种能力", "我是光", "我是自由",
        "我是可能性", "我是爱", "不是我", "我能", "我有能力",
    ]),
    ("interactive", [
        "你叫什么名字", "你在哪里", "你看到了什么", "你感受到",
        "剥落之后", "告诉我", "你能告诉我", "你现在在哪",
        "你脑海中", "你能感受到", "你在等待",
    ]),
    ("visualization", [
        "想象", "去想象", "看到", "火车", "兔子洞", "爱丽丝", "星空",
        "光芒", "走进", "楼梯", "电梯", "花园", "你正坐着",
        "你现在正", "你站在", "你走进", "看见", "浮现",
    ]),
    ("induction", [
        "放松", "意识", "沉入", "虚空", "漂浮", "越来越深",
        "更深", "身体", "每一次", "一层一层", "剥落",
        "轻轻地", "慢慢地", "让它", "专注于", "停留在",
        "下沉", "沉浸", "继续呼吸", "继续保持",
    ]),
    ("closing", [
        "睁开眼睛", "欢迎回来", "结束", "慢慢地睁", "带回",
        "保持这份", "把这份", "随时都在", "慢慢地回",
    ]),
]

MAX_SEGMENT_CHARS = 500   # split segments larger than this at the longest pause
MIN_SEGMENT_CHARS = 40    # merge segments smaller than this with neighbours


def _classify_phase(sentence: MeditationSentence) -> str:
    text = sentence.text
    for phase, keywords in PHASE_PATTERNS:
        if any(kw in text for kw in keywords):
            return phase
    # Fallback: long pause suggests a contemplative/induction moment
    if sentence.pause_after >= 4.0:
        return "induction"
    return "unknown"


def _avg_emo(sentences: list[MeditationSentence]) -> list[float]:
    """Average emotion vectors across sentences; return zeros if none have vectors."""
    vectors = [s.emo_vector for s in sentences if s.emo_vector]
    if not vectors:
        return [0.0] * 8
    n = len(vectors)
    return [sum(v[i] for v in vectors) / n for i in range(8)]


def _make_segment(
    product: MeditationProduct,
    phase: str,
    sentences: list[MeditationSentence],
    idx: int,
) -> MeditationSegment:
    avg_emo = _avg_emo(sentences)
    max_emo_idx = avg_emo.index(max(avg_emo))
    emotion_intensity = sum(avg_emo)

    pauses = [s.pause_after for s in sentences]
    binaural = product.binaural_beats

    return MeditationSegment(
        segment_id=f"{product.product_id}_{phase}_{idx:02d}",
        product_id=product.product_id,
        method_name=product.method_name,
        youtube_title=product.youtube_title,
        phase=phase,
        text="".join(s.text for s in sentences),
        start_time=sentences[0].start_time,
        end_time=sentences[-1].end_time,
        duration=sentences[-1].end_time - sentences[0].start_time,
        avg_pause=sum(pauses) / len(pauses),
        max_pause=max(pauses),
        sentence_count=len(sentences),
        emo_happy=avg_emo[0],
        emo_angry=avg_emo[1],
        emo_sad=avg_emo[2],
        emo_afraid=avg_emo[3],
        emo_disgusted=avg_emo[4],
        emo_melancholic=avg_emo[5],
        emo_surprised=avg_emo[6],
        emo_calm=avg_emo[7],
        dominant_emotion=EMOTION_LABELS[max_emo_idx],
        emotion_intensity=emotion_intensity,
        brainwave_band=binaural.brainwave_band if binaural else None,
        binaural_target_freq=binaural.target_freq if binaural else None,
        total_product_duration=product.total_duration,
    )


def chunk_product(product: MeditationProduct) -> list[MeditationSegment]:
    """
    Chunk a MeditationProduct into semantically coherent segments.

    Steps:
    1. Classify each sentence into a phase
    2. Group consecutive sentences with the same phase
    3. Split groups that exceed MAX_SEGMENT_CHARS at the longest pause
    4. Merge groups smaller than MIN_SEGMENT_CHARS with their neighbour
    """
    if not product.sentences:
        return []

    # Step 1 & 2: Classify and group by phase
    groups: list[tuple[str, list[MeditationSentence]]] = []
    current_phase = _classify_phase(product.sentences[0])
    current_group: list[MeditationSentence] = [product.sentences[0]]

    for sentence in product.sentences[1:]:
        phase = _classify_phase(sentence)
        if phase == current_phase:
            current_group.append(sentence)
        else:
            groups.append((current_phase, current_group))
            current_phase = phase
            current_group = [sentence]
    groups.append((current_phase, current_group))

    # Step 3: Split oversized groups at the longest pause
    split_groups: list[tuple[str, list[MeditationSentence]]] = []
    for phase, sentences in groups:
        text_len = sum(len(s.text) for s in sentences)
        if text_len <= MAX_SEGMENT_CHARS or len(sentences) <= 2:
            split_groups.append((phase, sentences))
            continue

        # Find the index with the longest pause_after (split point)
        split_idx = max(range(len(sentences) - 1), key=lambda i: sentences[i].pause_after)
        split_groups.append((phase, sentences[: split_idx + 1]))
        split_groups.append((phase, sentences[split_idx + 1 :]))

    # Step 4: Merge tiny groups with their neighbour
    merged: list[tuple[str, list[MeditationSentence]]] = []
    for phase, sentences in split_groups:
        text_len = sum(len(s.text) for s in sentences)
        if text_len < MIN_SEGMENT_CHARS and merged:
            prev_phase, prev_sentences = merged[-1]
            merged[-1] = (prev_phase, prev_sentences + sentences)
        else:
            merged.append((phase, sentences))

    # Step 5: Build MeditationSegment objects
    phase_counters: dict[str, int] = {}
    segments: list[MeditationSegment] = []
    for phase, sentences in merged:
        idx = phase_counters.get(phase, 0)
        phase_counters[phase] = idx + 1
        segments.append(_make_segment(product, phase, sentences, idx))

    return segments
