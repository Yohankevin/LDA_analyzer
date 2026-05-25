from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.feature_extraction.text import CountVectorizer

try:
    import pyLDAvis
    try:
        import pyLDAvis.sklearn as pyldavis_adapter
    except Exception:
        import pyLDAvis.lda_model as pyldavis_adapter
except Exception:
    pyLDAvis = None
    pyldavis_adapter = None

try:
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel
except Exception:
    Dictionary = None
    CoherenceModel = None


APP_TITLE = "LDA 主题模型分析软件"

CN_STOPWORDS = {
    "的", "了", "和", "是", "在", "我", "有", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说",
    "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那", "可以", "因为", "所以", "如果", "但是",
    "并", "及", "与", "或", "等", "中", "对", "从", "为", "以", "把", "被", "而", "更", "将", "其", "该", "于",
}

EN_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "of", "to", "in", "on", "for",
    "with", "without", "by", "from", "as", "at", "is", "are", "was", "were", "be", "been", "being", "this",
    "that", "these", "those", "it", "its", "we", "you", "they", "he", "she", "i", "our", "your", "their",
}

JIEBA_READY: bool | None = None
SCI_BLUE_SCALE = ["#eaf2f8", "#cfe0ee", "#a9c9df", "#79abc9", "#4d8aae", "#2d6f96", "#174e73"]
SCI_BLUE = "#1f5f8b"
SCI_BLUE_DARK = "#173f5f"
SCI_BLUE_SOFT = "#dbeaf3"


@dataclass
class LDAResult:
    model: LatentDirichletAllocation
    vectorizer: CountVectorizer
    doc_topic: np.ndarray
    topic_word: np.ndarray
    doc_term_matrix: object
    feature_names: list[str]
    tokens: list[list[str]]
    doc_names: list[str]
    perplexity: float
    coherence: float | None
    topic_prevalence: np.ndarray


def set_page_style() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="LDA", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --bg: #e5eaed;
            --panel: #f8fafb;
            --panel2: #eef4f6;
            --ink: #1e2d36;
            --muted: #5f707a;
            --line: #bac8cf;
            --accent: #24566b;
            --accent2: #7b693f;
            --soft: #d7e4e8;
        }
        .stApp { background: var(--bg); color: var(--ink); }
        .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
        section[data-testid="stSidebar"] {
            background: #d9e4e8;
            border-right: 1px solid var(--line);
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { color: var(--ink); }
        h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
        h1 { font-size: 2.05rem; margin-bottom: .25rem; }
        h2 { font-size: 1.35rem; margin-top: .45rem; }
        h3 { font-size: 1.08rem; }
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 12px 14px;
            box-shadow: 0 1px 0 rgba(31,45,56,.04);
        }
        div[data-testid="stMetricLabel"] { color: var(--muted); }
        div[data-testid="stMetricValue"] { color: var(--ink); font-size: 1.45rem; }
        .hero {
            background: linear-gradient(135deg, #f8fafb 0%, #edf4f6 58%, #d8e6eb 100%);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .hero-title {
            font-size: 1.9rem;
            line-height: 1.2;
            font-weight: 750;
            color: var(--ink);
        }
        .hero-subtitle {
            color: var(--muted);
            margin-top: 6px;
            line-height: 1.55;
        }
        .status-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 14px 0;
        }
        .status-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 12px 14px;
        }
        .status-card .label {
            color: var(--muted);
            font-size: .86rem;
            margin-bottom: 4px;
        }
        .status-card .value {
            color: var(--ink);
            font-size: 1.2rem;
            font-weight: 720;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .section-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 14px 16px;
            margin: 8px 0 12px 0;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.08rem;
            font-weight: 720;
            margin-bottom: 4px;
        }
        .small-note {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.55;
        }
        .yohan-watermark {
            position: fixed;
            right: 18px;
            bottom: 12px;
            z-index: 9999;
            color: rgba(23, 63, 95, .42);
            background: rgba(248, 250, 251, .72);
            border: 1px solid rgba(159, 182, 198, .55);
            border-radius: 999px;
            padding: 5px 10px;
            font-size: .82rem;
            font-weight: 650;
            pointer-events: none;
            backdrop-filter: blur(4px);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #d9e4e8;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 6px;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border-radius: 6px;
            padding: 8px 14px;
            color: var(--muted);
        }
        .stTabs [aria-selected="true"] {
            background: var(--panel);
            color: var(--ink);
            border: 1px solid var(--line);
        }
        button[kind="primary"] {
            background: var(--accent);
            border: 1px solid var(--accent);
        }
        @media (max-width: 900px) {
            .status-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        <div class="yohan-watermark">By Yohan</div>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-title">LDA 主题模型分析软件</div>
          <div class="hero-subtitle">面向中英文文本的主题发现、参数评估、主题解释与可视化输出。支持停用词库、自定义词库、重点词统计、pyLDAvis 气泡图和结果导出。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_strip(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        f"<div class='status-card'><div class='label'>{label}</div><div class='value'>{value}</div></div>"
        for label, value in items
    )
    st.markdown(f"<div class='status-strip'>{cards}</div>", unsafe_allow_html=True)


def section_card(title: str, note: str = "") -> None:
    st.markdown(
        f"<div class='section-card'><div class='section-title'>{title}</div><div class='small-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def pyldavis_download_area(html: str | None, key: str) -> None:
    section_card("pyLDAvis 气泡图导出", "运行模型后可将交互式气泡图导出为 HTML 文件，单独用浏览器打开。")
    if html:
        st.download_button(
            "下载 pyLDAvis 气泡图（HTML）",
            data=html.encode("utf-8"),
            file_name="lda_pyldavis_bubble.html",
            mime="text/html",
            use_container_width=True,
            type="primary",
            key=key,
        )
    else:
        st.warning("当前未生成 pyLDAvis HTML，因此暂时无法导出。请确认模型已经成功运行；若仍失败，页面会显示备用气泡图。")


def read_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, str]:
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        data = pd.read_csv(uploaded_file)
        return data, "table"
    if suffix in {".xlsx", ".xls"}:
        data = pd.read_excel(uploaded_file)
        return data, "table"
    if suffix == ".txt":
        raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        docs = [line.strip() for line in re.split(r"\n\s*\n|\n", raw) if line.strip()]
        return pd.DataFrame({"文本": docs}), "text"
    raise ValueError("请上传 CSV、Excel 或 TXT 文件。")


def parse_word_lines(text: str) -> set[str]:
    words: set[str] = set()
    for line in text.splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        words.add(item.split()[0])
    return words


def read_word_file(uploaded_file) -> set[str]:
    if uploaded_file is None:
        return set()
    content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    return parse_word_lines(content)


def add_user_dictionary(words: set[str]) -> None:
    for word in sorted(words):
        if word:
            jieba.add_word(word)


def fallback_chinese_tokens(text: str, custom_words: set[str], keep_numbers: bool) -> list[str]:
    raw_text = str(text).lower()
    found_custom = [word for word in custom_words if word and word in raw_text]
    pieces = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+|\d+", raw_text)
    tokens: list[str] = []
    for piece in pieces:
        if piece.isdigit() and not keep_numbers:
            continue
        if re.fullmatch(r"[a-zA-Z]+|\d+", piece):
            tokens.append(piece)
            continue
        if len(piece) <= 4:
            tokens.append(piece)
        else:
            tokens.extend(piece[idx : idx + 2] for idx in range(len(piece) - 1))
    return [*found_custom, *tokens]


def safe_jieba_lcut(text: str) -> list[str] | None:
    global JIEBA_READY
    if JIEBA_READY is False:
        return None
    try:
        if JIEBA_READY is None:
            jieba.initialize()
            JIEBA_READY = True
        return jieba.lcut(text)
    except Exception:
        JIEBA_READY = False
        return None


def tokenize_chinese(text: str, stopwords: set[str], min_len: int, keep_numbers: bool, custom_words: set[str]) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text))
    raw_tokens = safe_jieba_lcut(cleaned)
    if raw_tokens is None:
        raw_tokens = fallback_chinese_tokens(cleaned, custom_words, keep_numbers)
    tokens = []
    for token in raw_tokens:
        token = token.strip().lower()
        if not token or token in stopwords:
            continue
        if len(token) < min_len:
            continue
        if not keep_numbers and token.isdigit():
            continue
        if re.fullmatch(r"[\W_]+", token):
            continue
        tokens.append(token)
    return tokens


def tokenize_english(text: str, stopwords: set[str], min_len: int, keep_numbers: bool) -> list[str]:
    pattern = r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+" if keep_numbers else r"[A-Za-z]+(?:'[A-Za-z]+)?"
    raw_tokens = re.findall(pattern, str(text).lower())
    return [token for token in raw_tokens if len(token) >= min_len and token not in stopwords]


def preprocess_documents(
    docs: pd.Series,
    language: str,
    stopwords: set[str],
    custom_words: set[str],
    min_len: int,
    keep_numbers: bool,
) -> tuple[list[list[str]], pd.DataFrame]:
    if language == "中文":
        add_user_dictionary(custom_words)
        tokenized = [tokenize_chinese(text, stopwords, min_len, keep_numbers, custom_words) for text in docs]
    else:
        tokenized = [tokenize_english(text, stopwords, min_len, keep_numbers) for text in docs]

    rows = []
    for idx, tokens in enumerate(tokenized, start=1):
        rows.append({"文档": f"Doc {idx}", "有效词数": len(tokens), "分词预览": " ".join(tokens[:35])})
    return tokenized, pd.DataFrame(rows)


def filter_empty_docs(tokens: list[list[str]], names: list[str]) -> tuple[list[list[str]], list[str]]:
    filtered_tokens = []
    filtered_names = []
    for doc_tokens, name in zip(tokens, names):
        if doc_tokens:
            filtered_tokens.append(doc_tokens)
            filtered_names.append(name)
    return filtered_tokens, filtered_names


def compute_npmi_coherence(tokens: list[list[str]], topic_words: list[list[str]]) -> float | None:
    doc_sets = [set(doc) for doc in tokens if doc]
    n_docs = len(doc_sets)
    if n_docs == 0:
        return None
    scores = []
    for words in topic_words:
        usable = [word for word in words if any(word in doc for doc in doc_sets)]
        for idx, word_i in enumerate(usable):
            docs_i = sum(1 for doc in doc_sets if word_i in doc)
            if docs_i == 0:
                continue
            for word_j in usable[idx + 1 :]:
                docs_j = sum(1 for doc in doc_sets if word_j in doc)
                docs_ij = sum(1 for doc in doc_sets if word_i in doc and word_j in doc)
                if docs_j == 0 or docs_ij == 0:
                    continue
                p_i = docs_i / n_docs
                p_j = docs_j / n_docs
                p_ij = docs_ij / n_docs
                pmi = math.log(p_ij / (p_i * p_j))
                scores.append(pmi / (-math.log(p_ij)))
    return float(np.mean(scores)) if scores else None


def compute_coherence(tokens: list[list[str]], topic_words: list[list[str]]) -> float | None:
    if Dictionary is None or CoherenceModel is None or not tokens:
        return compute_npmi_coherence(tokens, topic_words)
    dictionary = Dictionary(tokens)
    if len(dictionary) == 0:
        return compute_npmi_coherence(tokens, topic_words)
    try:
        model = CoherenceModel(topics=topic_words, texts=tokens, dictionary=dictionary, coherence="c_v")
        return float(model.get_coherence())
    except Exception:
        return compute_npmi_coherence(tokens, topic_words)


def train_lda(
    tokens: list[list[str]],
    doc_names: list[str],
    n_topics: int,
    max_features: int,
    min_df: int,
    max_df: float,
    max_iter: int,
    random_state: int,
    top_n: int,
) -> LDAResult:
    docs_joined = [" ".join(doc) for doc in tokens]
    vectorizer = CountVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        max_features=max_features or None,
        min_df=min_df,
        max_df=max_df,
    )
    x = vectorizer.fit_transform(docs_joined)
    if x.shape[1] < 2:
        raise ValueError("有效词汇量太少，请降低最小词频、减少停用词，或检查文本列。")
    if n_topics >= x.shape[0]:
        raise ValueError("主题数不能大于或等于有效文档数。")

    model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=max_iter,
        learning_method="batch",
        random_state=random_state,
        evaluate_every=-1,
    )
    doc_topic = model.fit_transform(x)
    topic_word = model.components_ / model.components_.sum(axis=1, keepdims=True)
    feature_names = vectorizer.get_feature_names_out().tolist()
    topic_prevalence = doc_topic.mean(axis=0)
    top_words = get_topic_words(topic_word, feature_names, top_n)
    coherence = compute_coherence(tokens, [row["主题词"] for row in top_words])
    return LDAResult(
        model=model,
        vectorizer=vectorizer,
        doc_topic=doc_topic,
        topic_word=topic_word,
        doc_term_matrix=x,
        feature_names=feature_names,
        tokens=tokens,
        doc_names=doc_names,
        perplexity=float(model.perplexity(x)),
        coherence=coherence,
        topic_prevalence=topic_prevalence,
    )


def evaluate_topic_range(
    tokens: list[list[str]],
    doc_names: list[str],
    topic_values: list[int],
    max_features: int,
    min_df: int,
    max_df: float,
    max_iter: int,
    random_state: int,
    top_n: int,
) -> pd.DataFrame:
    rows = []
    for n_topics in topic_values:
        try:
            result = train_lda(tokens, doc_names, n_topics, max_features, min_df, max_df, max_iter, random_state, top_n)
            rows.append(
                {
                    "主题数": n_topics,
                    "困惑度": result.perplexity,
                    "一致性(c_v)": np.nan if result.coherence is None else result.coherence,
                }
            )
        except Exception as exc:
            rows.append({"主题数": n_topics, "困惑度": np.nan, "一致性(c_v)": np.nan, "备注": str(exc)})
    return pd.DataFrame(rows)


def get_topic_words(topic_word: np.ndarray, feature_names: list[str], top_n: int) -> list[dict]:
    rows = []
    for topic_idx, weights in enumerate(topic_word, start=1):
        order = np.argsort(weights)[::-1][:top_n]
        rows.append(
            {
                "主题": f"Topic {topic_idx}",
                "主题词": [feature_names[i] for i in order],
                "权重": [float(weights[i]) for i in order],
            }
        )
    return rows


def topic_words_table(result: LDAResult, top_n: int) -> pd.DataFrame:
    rows = []
    for item in get_topic_words(result.topic_word, result.feature_names, top_n):
        for rank, (word, weight) in enumerate(zip(item["主题词"], item["权重"]), start=1):
            rows.append({"主题": item["主题"], "排序": rank, "词语": word, "主题内权重": weight})
    return pd.DataFrame(rows)


def doc_topic_table(result: LDAResult) -> pd.DataFrame:
    rows = []
    for name, weights in zip(result.doc_names, result.doc_topic):
        dominant = int(np.argmax(weights)) + 1
        row = {"文档": name, "主导主题": f"Topic {dominant}", "主导主题概率": float(weights.max())}
        for idx, value in enumerate(weights, start=1):
            row[f"Topic {idx}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def watched_words_table(result: LDAResult, watched_words: list[str]) -> pd.DataFrame:
    if not watched_words:
        return pd.DataFrame(columns=["词语", "全样本词频", "最高权重主题", "最高主题权重"])
    vocabulary = {word: idx for idx, word in enumerate(result.feature_names)}
    corpus_counter = Counter(token for doc in result.tokens for token in doc)
    rows = []
    for word in watched_words:
        idx = vocabulary.get(word)
        if idx is None:
            rows.append({"词语": word, "全样本词频": corpus_counter.get(word, 0), "最高权重主题": "未进入模型词表", "最高主题权重": np.nan})
            continue
        weights = result.topic_word[:, idx]
        best_topic = int(np.argmax(weights)) + 1
        rows.append({"词语": word, "全样本词频": corpus_counter.get(word, 0), "最高权重主题": f"Topic {best_topic}", "最高主题权重": float(weights.max())})
    return pd.DataFrame(rows)


def topic_bubble_chart(result: LDAResult) -> go.Figure:
    points = result.topic_word
    if points.shape[0] == 1:
        coords = np.array([[0.0, 0.0]])
    else:
        coords = PCA(n_components=2, random_state=0).fit_transform(points)
    sizes = 28 + 90 * result.topic_prevalence / max(result.topic_prevalence.max(), 1e-12)
    labels = [f"Topic {idx}" for idx in range(1, len(result.topic_prevalence) + 1)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            text=labels,
            textposition="middle center",
            marker=dict(
                size=sizes,
                color=result.topic_prevalence,
                colorscale=SCI_BLUE_SCALE,
                line=dict(color=SCI_BLUE_DARK, width=1.4),
                showscale=True,
                colorbar=dict(title="主题占比"),
            ),
            hovertemplate="%{text}<br>坐标1=%{x:.3f}<br>坐标2=%{y:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="主题差异维度 1")
    fig.update_yaxes(title_text="主题差异维度 2")
    return apply_science_layout(fig, 520, "主题气泡图")


def pyldavis_html(result: LDAResult) -> str | None:
    if pyLDAvis is None or pyldavis_adapter is None:
        return None
    try:
        if not hasattr(result.vectorizer, "get_feature_names"):
            result.vectorizer.get_feature_names = result.vectorizer.get_feature_names_out
        original_drop = pd.DataFrame.drop

        def compatible_drop(self, labels=None, axis=0, *args, **kwargs):
            return original_drop(self, labels=labels, axis=axis, *args, **kwargs)

        pd.DataFrame.drop = compatible_drop
        prepared = pyldavis_adapter.prepare(result.model, result.doc_term_matrix, result.vectorizer)
        return pyLDAvis.prepared_data_to_html(prepared)
    except Exception:
        return None
    finally:
        if "original_drop" in locals():
            pd.DataFrame.drop = original_drop


def apply_science_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=17, color="#173f5f")) if title else None,
        height=height,
        paper_bgcolor="#f8fafb",
        plot_bgcolor="#f2f6f9",
        font=dict(family="Microsoft YaHei UI, Arial", color="#20323d", size=12),
        margin=dict(l=54, r=36, t=58 if title else 34, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        coloraxis_colorbar=dict(title=dict(font=dict(color="#20323d"))),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#d9e5ec", zeroline=False, linecolor="#9fb6c6", ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor="#d9e5ec", zeroline=False, linecolor="#9fb6c6", ticks="outside")
    return fig


def topic_word_bar_chart(topic_table: pd.DataFrame, topic: str) -> go.Figure:
    data = topic_table[topic_table["主题"] == topic].sort_values("主题内权重", ascending=True)
    fig = px.bar(
        data,
        x="主题内权重",
        y="词语",
        orientation="h",
        text=data["主题内权重"].map(lambda value: f"{value:.4f}"),
    )
    fig.update_traces(marker_color=SCI_BLUE, marker_line_color=SCI_BLUE_DARK, marker_line_width=0.6, textposition="outside")
    fig.update_xaxes(title_text="主题内权重")
    fig.update_yaxes(title_text="")
    return apply_science_layout(fig, 460, f"{topic} 主题词分布")


def topic_word_heatmap(topic_table: pd.DataFrame) -> go.Figure:
    pivot = topic_table.pivot_table(index="主题", columns="词语", values="主题内权重", fill_value=0)
    fig = px.imshow(
        pivot,
        labels=dict(x="主题词", y="主题", color="权重"),
        color_continuous_scale=SCI_BLUE_SCALE,
        aspect="auto",
    )
    fig.update_xaxes(tickangle=35)
    return apply_science_layout(fig, 540, "主题-主题词权重热力图")


def evaluation_chart(eval_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if "困惑度" in eval_df:
        fig.add_trace(
            go.Scatter(
                x=eval_df["主题数"],
                y=eval_df["困惑度"],
                mode="lines+markers",
                name="困惑度",
                line=dict(color=SCI_BLUE_DARK, width=2.4),
                marker=dict(size=8, color=SCI_BLUE_DARK),
            )
        )
    if "一致性(c_v)" in eval_df:
        fig.add_trace(
            go.Scatter(
                x=eval_df["主题数"],
                y=eval_df["一致性(c_v)"],
                mode="lines+markers",
                name="一致性(c_v)",
                yaxis="y2",
                line=dict(color="#4b83b6", width=2.4, dash="dot"),
                marker=dict(size=8, color="#4b83b6"),
            )
        )
    fig.update_layout(
        xaxis_title="主题数",
        yaxis=dict(title="困惑度", gridcolor="#d9e5ec"),
        yaxis2=dict(title="一致性", overlaying="y", side="right", showgrid=False),
    )
    return apply_science_layout(fig, 430, "主题数评估")


def topic_summary_table(result: LDAResult, topic_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, share in enumerate(result.topic_prevalence, start=1):
        topic = f"Topic {idx}"
        words = topic_table.loc[topic_table["主题"] == topic, "词语"].head(6).tolist()
        rows.append({"主题": topic, "主题占比": share, "建议命名依据": "、".join(words)})
    return pd.DataFrame(rows)


def interpretation_lines(result: LDAResult, topic_table: pd.DataFrame, eval_df: pd.DataFrame | None) -> list[str]:
    lines = [
        f"本次 LDA 模型共识别出 {result.topic_word.shape[0]} 个主题，有效文档数为 {len(result.tokens):,}，进入模型的词表规模为 {len(result.feature_names):,}。",
        f"模型困惑度为 {result.perplexity:,.2f}。困惑度用于衡量模型对文本的预测能力，通常在同一数据和同一预处理口径下越低越好。",
    ]
    if result.coherence is None:
        lines.append("一致性指标暂不可计算，建议重点查看主题词是否语义集中，以及 pyLDAvis 中主题之间是否区分明显。")
    else:
        lines.append(f"主题一致性为 {result.coherence:,.4f}。一致性越高，说明同一主题内高权重词之间越容易形成可解释的语义组合。")

    dominant_idx = int(np.argmax(result.topic_prevalence)) + 1
    dominant_share = float(result.topic_prevalence[dominant_idx - 1])
    dominant_words = topic_table.loc[topic_table["主题"] == f"Topic {dominant_idx}", "词语"].head(6).tolist()
    lines.append(f"占比最高的主题是 Topic {dominant_idx}，平均文档占比约为 {dominant_share:.2%}，主要主题词包括：{'、'.join(dominant_words)}。")

    shares = result.topic_prevalence
    if shares.max() > 0.5:
        lines.append("主题分布较集中，说明大量文档被同一个主题解释；如果研究目标是发现更细分的话题，可以适当增加主题数或提高停用词清理力度。")
    elif shares.max() - shares.min() < 0.08:
        lines.append("各主题占比较均衡，说明当前主题数没有明显被单一主题支配；后续可重点检查每个主题词是否具有清晰含义。")
    else:
        lines.append("主题占比存在一定差异，建议结合样本文档回看大主题和小主题是否对应真实研究对象。")

    if eval_df is not None and not eval_df.empty and "一致性(c_v)" in eval_df:
        valid = eval_df.dropna(subset=["一致性(c_v)"])
        if not valid.empty:
            best = valid.loc[valid["一致性(c_v)"].idxmax()]
            lines.append(f"在当前评估范围内，一致性最高的主题数为 {int(best['主题数'])}，对应一致性为 {float(best['一致性(c_v)']):.4f}。")
    return lines


def interpretation_table(lines: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"序号": range(1, len(lines) + 1), "结果解读": lines})


def make_excel(
    result: LDAResult,
    topic_table: pd.DataFrame,
    doc_table: pd.DataFrame,
    watched_table: pd.DataFrame,
    eval_df: pd.DataFrame | None,
    interpretation: list[str],
) -> bytes:
    output = io.BytesIO()
    summary = pd.DataFrame(
        [
            {"指标": "主题数", "结果": result.topic_word.shape[0]},
            {"指标": "文档数", "结果": len(result.tokens)},
            {"指标": "词表规模", "结果": len(result.feature_names)},
            {"指标": "困惑度", "结果": result.perplexity},
            {"指标": "一致性(c_v)", "结果": result.coherence if result.coherence is not None else "N/A"},
        ]
    )
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        topic_table.to_excel(writer, sheet_name="topic_words", index=False)
        topic_summary_table(result, topic_table).to_excel(writer, sheet_name="topic_summary", index=False)
        interpretation_table(interpretation).to_excel(writer, sheet_name="interpretation", index=False)
        doc_table.to_excel(writer, sheet_name="doc_topic", index=False)
        watched_table.to_excel(writer, sheet_name="watched_words", index=False)
        if eval_df is not None and not eval_df.empty:
            eval_df.to_excel(writer, sheet_name="topic_number_eval", index=False)
    return output.getvalue()


def main() -> None:
    set_page_style()
    hero()

    with st.sidebar:
        st.header("分析设置")
        st.subheader("1. 数据与词库")
        uploaded = st.file_uploader("上传文本数据", type=["txt", "csv", "xlsx", "xls"])
        language = st.radio("文本语言", ["中文", "英文"], horizontal=True)
        stop_mode = st.selectbox("停用词库", ["内置停用词", "上传停用词", "内置 + 上传", "不使用停用词"], index=2)
        stop_file = st.file_uploader("上传停用词 TXT", type=["txt"], key="stopwords")
        custom_stop_text = st.text_area("手动补充停用词（每行一个）", height=80)
        dict_file = st.file_uploader("上传自定义词库 TXT", type=["txt"], key="dict")
        custom_dict_text = st.text_area("手动补充自定义词（每行一个）", height=80)

        st.subheader("2. 分词与词表")
        min_len = st.slider("最小词长", 1, 6, 2 if language == "英文" else 1)
        keep_numbers = st.checkbox("保留数字", value=False)
        min_df = st.number_input("词语至少出现在多少篇文档", min_value=1, max_value=50, value=2, step=1)
        max_df = st.slider("过滤过于常见词：最大文档占比", 0.50, 1.00, 0.90, 0.01)
        max_features = st.number_input("最多保留词语数", min_value=100, max_value=50000, value=3000, step=100)
        watched_text = st.text_area("重点统计词语（每行一个）", height=100)

        st.subheader("3. LDA 参数")
        n_topics = st.slider("最终模型主题数", 2, 30, 5)
        top_n = st.slider("每个主题展示词数", 5, 30, 12)
        max_iter = st.slider("最大迭代次数", 5, 100, 20, 5)
        random_state = st.number_input("随机种子", value=42, step=1)
        run_eval = st.checkbox("评估多个主题数", value=True)
        eval_min, eval_max = st.slider("主题数评估范围", 2, 30, (2, 10))
        run_button = st.button("运行 LDA 分析", type="primary", use_container_width=True)

    if uploaded is None:
        section_card("开始分析", "请先在左侧上传 TXT、CSV 或 Excel 文本数据。上传后页面会自动展示文本列选择、分词预览和模型参数。")
        return

    try:
        raw_data, data_kind = read_uploaded_file(uploaded)
    except Exception as exc:
        st.error(f"读取失败：{exc}")
        return

    text_columns = raw_data.select_dtypes(include=["object", "string"]).columns.tolist()
    if not text_columns:
        st.error("表格中没有可用的文本列。")
        return

    section_card("数据识别", "选择用于主题建模的文本列；如果数据量较大，可以先限制文档数进行快速试算。")
    top_cols = st.columns([1.6, 1, 1])
    with top_cols[0]:
        text_col = st.selectbox("文本列", text_columns, index=0, label_visibility="collapsed")
    with top_cols[1]:
        doc_limit = st.number_input("最多分析文档数（0 表示全部）", min_value=0, value=0, step=100)
    with top_cols[2]:
        st.metric("原始文档数", f"{len(raw_data):,}")

    docs = raw_data[text_col].dropna().astype(str)
    docs = docs[docs.str.strip() != ""]
    if doc_limit:
        docs = docs.head(int(doc_limit))

    default_stopwords = CN_STOPWORDS if language == "中文" else EN_STOPWORDS
    uploaded_stopwords = read_word_file(stop_file)
    custom_stopwords = parse_word_lines(custom_stop_text)
    if stop_mode == "内置停用词":
        stopwords = set(default_stopwords)
    elif stop_mode == "上传停用词":
        stopwords = uploaded_stopwords
    elif stop_mode == "内置 + 上传":
        stopwords = set(default_stopwords) | uploaded_stopwords
    else:
        stopwords = set()
    stopwords |= custom_stopwords

    custom_words = read_word_file(dict_file) | parse_word_lines(custom_dict_text)
    watched_words = sorted(parse_word_lines(watched_text))

    tokens, token_preview = preprocess_documents(docs, language, stopwords, custom_words, int(min_len), keep_numbers)
    doc_names = [f"Doc {idx}" for idx in range(1, len(tokens) + 1)]
    tokens, doc_names = filter_empty_docs(tokens, doc_names)

    status_strip(
        [
            ("有效文档", f"{len(tokens):,}"),
            ("文本语言", language),
            ("停用词", f"{len(stopwords):,}"),
            ("自定义词", f"{len(custom_words):,}"),
        ]
    )

    preview_tab, eval_tab, explain_tab, result_tab, chart_tab, export_tab = st.tabs(["数据预览", "参数评估", "结果解读", "主题结果", "专业图表", "导出结果"])
    with preview_tab:
        left_preview, right_preview = st.columns([1.05, 1])
        with left_preview:
            section_card("原始数据", "展示前 80 行，便于检查文本列是否选择正确。")
            st.dataframe(raw_data.head(80), use_container_width=True, height=420)
        with right_preview:
            section_card("分词预览", "展示每篇文档的有效词数和前若干个分词结果。")
            st.dataframe(token_preview.head(80), use_container_width=True, height=420)

    if not run_button:
        section_card("等待运行", "参数设置完成后，点击左侧“运行 LDA 分析”。")
        return

    if len(tokens) < 3:
        st.error("有效文档太少，至少需要 3 篇包含有效词语的文档。")
        return

    eval_df = None
    try:
        with st.spinner("正在训练 LDA 模型并计算指标..."):
            if run_eval:
                topic_values = list(range(int(eval_min), int(eval_max) + 1))
                topic_values = [value for value in topic_values if value < len(tokens)]
                eval_df = evaluate_topic_range(
                    tokens,
                    doc_names,
                    topic_values,
                    int(max_features),
                    int(min_df),
                    float(max_df),
                    int(max_iter),
                    int(random_state),
                    int(top_n),
                )
            result = train_lda(
                tokens,
                doc_names,
                int(n_topics),
                int(max_features),
                int(min_df),
                float(max_df),
                int(max_iter),
                int(random_state),
                int(top_n),
            )
    except Exception as exc:
        st.error(f"LDA 分析失败：{exc}")
        return

    topic_table = topic_words_table(result, int(top_n))
    doc_table = doc_topic_table(result)
    watched_table = watched_words_table(result, watched_words)
    explanation = interpretation_lines(result, topic_table, eval_df)
    pyldavis_export_html = pyldavis_html(result)

    with eval_tab:
        section_card("关键参数", "困惑度通常越低越好；一致性通常越高越好。实际主题数需要结合指标和主题词可解释性判断。")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("困惑度", f"{result.perplexity:,.2f}")
        c2.metric("一致性(c_v)", "N/A" if result.coherence is None else f"{result.coherence:,.4f}")
        c3.metric("词表规模", f"{len(result.feature_names):,}")
        c4.metric("有效文档数", f"{len(result.tokens):,}")
        if eval_df is not None and not eval_df.empty:
            st.plotly_chart(evaluation_chart(eval_df), use_container_width=True)
            st.dataframe(eval_df, use_container_width=True)

    with explain_tab:
        section_card("结果解读", "以下说明可作为初步报告文本使用；主题命名仍建议结合原始文档语境人工校准。")
        for line in explanation:
            st.markdown(f"- {line}")
        st.dataframe(topic_summary_table(result, topic_table), use_container_width=True, height=320)

    with result_tab:
        table_left, table_right = st.columns([1, 1])
        with table_left:
            section_card("主题词表", "每个主题中权重最高的词语，适合用于主题命名和解释。")
            st.dataframe(topic_table, use_container_width=True, height=520)
        with table_right:
            section_card("文档主题归属", "每篇文档的主导主题与各主题概率。")
            st.dataframe(doc_table, use_container_width=True, height=520)
        if watched_words:
            section_card("重点词语统计", "查看指定词语是否进入模型词表，以及它主要归属于哪个主题。")
            st.dataframe(watched_table, use_container_width=True)

    with chart_tab:
        section_card("pyLDAvis 主题气泡图", "左侧气泡表示主题距离和主题占比；右侧展示选中主题的高相关词语。")
        pyldavis_download_area(pyldavis_export_html, "download_pyldavis_chart_tab")
        if pyldavis_export_html:
            components.html(pyldavis_export_html, height=760, scrolling=True)
        else:
            st.warning("pyLDAvis 图暂时无法生成，已显示备用主题气泡图。")
            st.plotly_chart(topic_bubble_chart(result), use_container_width=True)

        chart_left, chart_right = st.columns([1, 1])
        with chart_left:
            section_card("主题词分布", "选择一个主题，查看该主题内部权重最高的词。")
            topic_choice = st.selectbox("选择主题", sorted(topic_table["主题"].unique()))
            st.plotly_chart(topic_word_bar_chart(topic_table, topic_choice), use_container_width=True)
        with chart_right:
            section_card("主题-主题词热力图", "横向比较不同主题中高频主题词的权重差异。")
            st.plotly_chart(topic_word_heatmap(topic_table), use_container_width=True)

    with export_tab:
        section_card("导出结果", "导出 Excel 包含指标摘要、主题词表、文档主题概率、重点词统计和主题数评估。")
        excel_bytes = make_excel(result, topic_table, doc_table, watched_table, eval_df, explanation)
        st.download_button(
            "下载 Excel 分析结果",
            data=excel_bytes,
            file_name="lda_topic_analysis_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        st.download_button(
            "下载主题词 CSV",
            data=topic_table.to_csv(index=False).encode("utf-8-sig"),
            file_name="lda_topic_words.csv",
            mime="text/csv",
            use_container_width=True,
        )
        pyldavis_download_area(pyldavis_export_html, "download_pyldavis_export_tab")


if __name__ == "__main__":
    main()
