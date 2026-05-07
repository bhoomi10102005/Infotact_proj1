from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "week1.ipynb"
DOCS_DIR = ROOT / "docs"
FIG_DIR = ROOT / "reports" / "figures"
PROCESSED_DIR = ROOT / "data" / "processed"
METRICS_PATH = DOCS_DIR / "week1_metrics.json"
SUMMARY_PATH = DOCS_DIR / "week1_summary.md"
JUPYTER_RUNTIME_DIR = ROOT / ".jupyter_runtime"
IPYTHON_DIR = ROOT / ".ipython"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                # Week 1 - Data Collection, Text Cleaning, and EDA

                This notebook completes the Week 1 milestone for the **AI-Driven Citizen Grievance & Sentiment Analysis System**.

                **Week 1 goals**
                - load and inspect the grievance dataset
                - clean complaint text for downstream NLP work
                - document data quality issues and modeling risks
                - perform exploratory data analysis with visuals
                - prepare outputs that Week 2 can reuse directly
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                from pathlib import Path
                import json
                import re

                import matplotlib.pyplot as plt
                import pandas as pd
                import seaborn as sns
                from IPython.display import Markdown, display
                from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
                from wordcloud import WordCloud

                from nltk.tokenize import RegexpTokenizer
                from nltk.stem import WordNetLemmatizer
                import nltk

                pd.options.display.max_colwidth = 140
                sns.set_theme(style="whitegrid")
                plt.rcParams["figure.figsize"] = (12, 6)
                plt.rcParams["axes.titlesize"] = 12

                ROOT = Path.cwd()
                FIG_DIR = ROOT / "reports" / "figures"
                PROCESSED_DIR = ROOT / "data" / "processed"
                DOCS_DIR = ROOT / "docs"

                FIG_DIR.mkdir(parents=True, exist_ok=True)
                PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                DOCS_DIR.mkdir(parents=True, exist_ok=True)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Dataset Overview

                The working dataset is `real_grievance_v2.csv`. It contains complaint text plus operational metadata such as department, priority, channel, status, and sentiment labels.

                The notebook documents:
                - dataset structure and column meanings
                - missing values and duplicate-text behavior
                - label distributions and time coverage
                - preprocessing choices and their tradeoffs
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                df = pd.read_csv(ROOT / "real_grievance_v2.csv")
                df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
                df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")
                df["resolution_days"] = pd.to_numeric(df["resolution_days"], errors="coerce")
                raw_rows, raw_columns = df.shape

                display(Markdown(f"**Dataset shape:** {raw_rows:,} rows x {raw_columns} columns"))
                display(df.head(3))

                column_dictionary = {
                    "id": "Unique grievance identifier",
                    "created_date": "Date when the complaint was filed",
                    "closed_date": "Date when the complaint was closed, if resolved",
                    "city": "City where the grievance originated",
                    "ward_number": "Administrative ward reference",
                    "area": "Local area or neighborhood",
                    "department": "Target government department",
                    "complaint_channel": "Submission channel used by the citizen",
                    "priority": "Operational priority assigned in the source data",
                    "text": "Raw complaint description",
                    "sentiment_label": "Numeric sentiment code",
                    "sentiment_text": "Human-readable sentiment class",
                    "resolution_days": "Days taken to close the complaint",
                    "status": "Current complaint status",
                    "escalated": "Whether the issue was escalated",
                    "reopened": "Whether the complaint was reopened",
                }

                dictionary_df = pd.DataFrame(
                    [{"column": col, "description": desc} for col, desc in column_dictionary.items()]
                )
                display(Markdown("### Column Dictionary"))
                display(dictionary_df)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                missing_values = df.isna().sum().rename("missing_count").to_frame()
                missing_values["missing_pct"] = (missing_values["missing_count"] / len(df) * 100).round(2)

                duplicate_text_rows = int(df["text"].duplicated().sum())
                unique_texts = int(df["text"].nunique())
                duplicate_id_rows = int(df["id"].duplicated().sum())
                pending_without_closed = int(((df["status"] == "Pending") & (df["closed_date"].isna())).sum())

                dataset_summary = pd.DataFrame(
                    {
                        "metric": [
                            "rows",
                            "columns",
                            "created_date_min",
                            "created_date_max",
                            "closed_date_min",
                            "closed_date_max",
                            "duplicate_id_rows",
                            "duplicate_text_rows",
                            "unique_texts",
                            "pending_without_closed_date",
                        ],
                        "value": [
                            len(df),
                            len(df.columns),
                            df["created_date"].min().date(),
                            df["created_date"].max().date(),
                            df["closed_date"].min().date(),
                            df["closed_date"].max().date(),
                            duplicate_id_rows,
                            duplicate_text_rows,
                            unique_texts,
                            pending_without_closed,
                        ],
                    }
                )

                sentiment_mapping = (
                    df[["sentiment_label", "sentiment_text"]]
                    .drop_duplicates()
                    .sort_values("sentiment_label")
                    .reset_index(drop=True)
                )

                display(Markdown("### Dataset Quality Summary"))
                display(dataset_summary)
                display(Markdown("### Missing Values"))
                display(missing_values)
                display(Markdown("### Canonical Sentiment Mapping"))
                display(sentiment_mapping)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Text Preprocessing

                The preprocessing pipeline below is designed for Week 2 reuse.

                **Pipeline steps**
                1. lowercase text
                2. remove URLs and non-letter noise
                3. tokenize with `RegexpTokenizer`
                4. remove stopwords while preserving negation
                5. apply lemmatization where possible
                6. store the result in `clean_text`

                **Environment note**

                The current environment has `nltk` installed but its downloadable corpora are not available locally. The notebook therefore checks for WordNet resources and falls back to a small rule-based lemmatizer when they are unavailable. This keeps the notebook executable offline while still normalizing common plural and verb forms.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                NEGATIONS = {"no", "not", "never", "nor", "cannot", "can't", "won't"}
                DOMAIN_STOPWORDS = {
                    "please",
                    "kindly",
                    "sir",
                    "madam",
                    "hello",
                    "regard",
                    "thanks",
                    "thank",
                }
                STOPWORDS = set(ENGLISH_STOP_WORDS).union(DOMAIN_STOPWORDS) - NEGATIONS

                tokenizer = RegexpTokenizer(r"[A-Za-z']+")

                try:
                    nltk.data.find("corpora/wordnet")
                    nltk.data.find("corpora/omw-1.4")
                    WORDNET_AVAILABLE = True
                except LookupError:
                    WORDNET_AVAILABLE = False

                lemmatizer = WordNetLemmatizer()
                irregular_map = {
                    "buses": "bus",
                    "children": "child",
                    "citizens": "citizen",
                    "complaints": "complaint",
                    "drains": "drain",
                    "feet": "foot",
                    "geese": "goose",
                    "leaks": "leak",
                    "men": "man",
                    "meters": "meter",
                    "mice": "mouse",
                    "people": "person",
                    "potholes": "pothole",
                    "roads": "road",
                    "services": "service",
                    "teeth": "tooth",
                    "women": "woman",
                    "workers": "worker",
                }

                def light_lemmatize(token: str) -> str:
                    if token in NEGATIONS:
                        return token
                    if token in irregular_map:
                        return irregular_map[token]
                    if len(token) <= 3:
                        return token
                    if token.endswith("ies") and len(token) > 4:
                        return token[:-3] + "y"
                    if token.endswith("ves") and len(token) > 4:
                        return token[:-3] + "f"
                    if token.endswith("ing") and len(token) > 5:
                        stem = token[:-3]
                        if len(stem) >= 2 and stem[-1] == stem[-2]:
                            stem = stem[:-1]
                        return stem
                    if token.endswith("ed") and len(token) > 4:
                        stem = token[:-2]
                        if len(stem) >= 2 and stem[-1] == stem[-2]:
                            stem = stem[:-1]
                        return stem
                    if token.endswith(("ches", "shes", "sses", "xes", "zes")) and len(token) > 4:
                        return token[:-2]
                    if token.endswith("es") and len(token) > 4:
                        return token[:-1]
                    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
                        return token[:-1]
                    return token

                def normalize_token(token: str) -> str:
                    if WORDNET_AVAILABLE:
                        return lemmatizer.lemmatize(token)
                    return light_lemmatize(token)

                def clean_text(text: str) -> str:
                    if not isinstance(text, str):
                        return ""
                    text = text.lower()
                    text = re.sub(r"http\\S+|www\\S+", " ", text)
                    tokens = tokenizer.tokenize(text)
                    cleaned_tokens = []
                    for token in tokens:
                        if token in STOPWORDS:
                            continue
                        if len(token) < 2:
                            continue
                        normalized = normalize_token(token)
                        if normalized:
                            cleaned_tokens.append(normalized)
                    return " ".join(cleaned_tokens)

                df["clean_text"] = df["text"].apply(clean_text)
                df["text_word_count"] = df["text"].fillna("").str.split().str.len()
                df["clean_word_count"] = df["clean_text"].str.split().str.len()

                processed_output_path = PROCESSED_DIR / "grievances_week1_cleaned.csv"
                df.to_csv(processed_output_path, index=False)

                preprocessing_status = pd.DataFrame(
                    {
                        "setting": ["wordnet_available", "processed_output_path", "empty_clean_text_rows"],
                        "value": [WORDNET_AVAILABLE, str(processed_output_path), int((df["clean_text"].str.len() == 0).sum())],
                    }
                )

                comparison_sample = df.loc[:, ["text", "clean_text"]].head(5)

                display(Markdown("### Preprocessing Status"))
                display(preprocessing_status)
                display(Markdown("### Original vs Cleaned Text Sample"))
                display(comparison_sample)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Exploratory Data Analysis

                This section covers label distributions, time trends, resolution patterns, duplicate-text behavior, and the most common cleaned text patterns.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                department_counts = df["department"].value_counts()
                sentiment_counts = df["sentiment_text"].value_counts()
                priority_counts = df["priority"].value_counts()
                city_counts = df["city"].value_counts()
                channel_counts = df["complaint_channel"].value_counts()
                monthly_counts = df.groupby(df["created_date"].dt.to_period("M")).size().sort_index()

                fig, axes = plt.subplots(3, 2, figsize=(18, 18))

                sns.barplot(x=department_counts.values, y=department_counts.index, ax=axes[0, 0], palette="Blues_r")
                axes[0, 0].set_title("Complaints by Department")
                axes[0, 0].set_xlabel("Count")
                axes[0, 0].set_ylabel("Department")

                sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, ax=axes[0, 1], palette="Set2")
                axes[0, 1].set_title("Sentiment Distribution")
                axes[0, 1].set_xlabel("Sentiment")
                axes[0, 1].set_ylabel("Count")

                sns.barplot(x=priority_counts.index, y=priority_counts.values, ax=axes[1, 0], palette="Oranges")
                axes[1, 0].set_title("Priority Distribution")
                axes[1, 0].set_xlabel("Priority")
                axes[1, 0].set_ylabel("Count")

                sns.barplot(x=city_counts.index, y=city_counts.values, ax=axes[1, 1], palette="Greens")
                axes[1, 1].set_title("Complaints by City")
                axes[1, 1].set_xlabel("City")
                axes[1, 1].set_ylabel("Count")

                sns.barplot(x=channel_counts.index, y=channel_counts.values, ax=axes[2, 0], palette="Purples")
                axes[2, 0].set_title("Complaint Channel Distribution")
                axes[2, 0].set_xlabel("Channel")
                axes[2, 0].set_ylabel("Count")
                axes[2, 0].tick_params(axis="x", rotation=20)

                axes[2, 1].plot(monthly_counts.index.astype(str), monthly_counts.values, marker="o", linewidth=2)
                axes[2, 1].set_title("Monthly Complaint Volume")
                axes[2, 1].set_xlabel("Month")
                axes[2, 1].set_ylabel("Count")
                axes[2, 1].tick_params(axis="x", rotation=45)

                plt.tight_layout()
                distribution_fig_path = FIG_DIR / "week1_distribution_dashboard.png"
                plt.savefig(distribution_fig_path, dpi=160, bbox_inches="tight")
                plt.show()

                display(Markdown("### Core Label Tables"))
                display(department_counts.rename_axis("department").reset_index(name="count"))
                display(sentiment_counts.rename_axis("sentiment").reset_index(name="count"))
                display(priority_counts.rename_axis("priority").reset_index(name="count"))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                resolution_summary = (
                    df.groupby("department")["resolution_days"]
                    .agg(["mean", "median", "max"])
                    .round(2)
                    .sort_values("mean", ascending=False)
                )

                top_duplicate_texts = (
                    df["text"].value_counts()
                    .rename_axis("text")
                    .reset_index(name="count")
                    .query("count > 1")
                    .head(10)
                )

                fig, axes = plt.subplots(1, 2, figsize=(18, 6))

                sns.boxplot(data=df, x="department", y="resolution_days", ax=axes[0], palette="pastel")
                axes[0].set_title("Resolution Days by Department")
                axes[0].set_xlabel("Department")
                axes[0].set_ylabel("Resolution Days")
                axes[0].tick_params(axis="x", rotation=20)

                sns.histplot(df["resolution_days"].dropna(), bins=30, kde=True, ax=axes[1], color="#4C72B0")
                axes[1].set_title("Overall Resolution Day Distribution")
                axes[1].set_xlabel("Resolution Days")
                axes[1].set_ylabel("Complaint Count")

                plt.tight_layout()
                resolution_fig_path = FIG_DIR / "week1_resolution_analysis.png"
                plt.savefig(resolution_fig_path, dpi=160, bbox_inches="tight")
                plt.show()

                display(Markdown("### Resolution Summary by Department"))
                display(resolution_summary)
                display(Markdown("### Most Repeated Complaint Texts"))
                display(top_duplicate_texts)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## N-gram Analysis and Word Clouds

                N-grams highlight recurring service issues, while word clouds help us quickly inspect the most common complaint vocabulary overall and within departments.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                def top_ngrams(corpus: pd.Series, n: int, top_k: int = 15) -> pd.DataFrame:
                    vectorizer = CountVectorizer(ngram_range=(n, n), min_df=2, max_features=5000)
                    matrix = vectorizer.fit_transform(corpus)
                    counts = matrix.sum(axis=0).A1
                    vocab = vectorizer.get_feature_names_out()
                    top_idx = counts.argsort()[::-1][:top_k]
                    return pd.DataFrame(
                        {
                            "ngram": vocab[top_idx],
                            "count": counts[top_idx],
                        }
                    )

                top_unigrams = top_ngrams(df["clean_text"], 1, top_k=15)
                top_bigrams = top_ngrams(df["clean_text"], 2, top_k=15)
                top_trigrams = top_ngrams(df["clean_text"], 3, top_k=15)

                fig, axes = plt.subplots(1, 3, figsize=(24, 7))
                for ax, ngram_df, title, color in [
                    (axes[0], top_unigrams, "Top Unigrams", "#4C72B0"),
                    (axes[1], top_bigrams, "Top Bigrams", "#55A868"),
                    (axes[2], top_trigrams, "Top Trigrams", "#C44E52"),
                ]:
                    sns.barplot(data=ngram_df, x="count", y="ngram", ax=ax, color=color)
                    ax.set_title(title)
                    ax.set_xlabel("Count")
                    ax.set_ylabel("")

                plt.tight_layout()
                ngram_fig_path = FIG_DIR / "week1_ngram_analysis.png"
                plt.savefig(ngram_fig_path, dpi=160, bbox_inches="tight")
                plt.show()

                display(Markdown("### Top Unigrams"))
                display(top_unigrams)
                display(Markdown("### Top Bigrams"))
                display(top_bigrams)
                display(Markdown("### Top Trigrams"))
                display(top_trigrams)
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                overall_text = " ".join(df["clean_text"])
                overall_wordcloud = WordCloud(
                    width=1600,
                    height=800,
                    background_color="white",
                    colormap="viridis",
                    max_words=150,
                ).generate(overall_text)

                plt.figure(figsize=(16, 8))
                plt.imshow(overall_wordcloud, interpolation="bilinear")
                plt.axis("off")
                plt.title("Overall Complaint Word Cloud")
                overall_wordcloud_path = FIG_DIR / "week1_wordcloud_overall.png"
                plt.savefig(overall_wordcloud_path, dpi=160, bbox_inches="tight")
                plt.show()

                departments = df["department"].value_counts().index.tolist()
                fig, axes = plt.subplots(3, 2, figsize=(18, 18))
                axes = axes.flatten()

                for idx, department in enumerate(departments):
                    department_text = " ".join(df.loc[df["department"] == department, "clean_text"])
                    wc = WordCloud(
                        width=1200,
                        height=700,
                        background_color="white",
                        colormap="plasma",
                        max_words=100,
                    ).generate(department_text)
                    axes[idx].imshow(wc, interpolation="bilinear")
                    axes[idx].axis("off")
                    axes[idx].set_title(f"{department} Word Cloud")

                if len(departments) < len(axes):
                    for idx in range(len(departments), len(axes)):
                        axes[idx].axis("off")

                plt.tight_layout()
                department_wordcloud_path = FIG_DIR / "week1_wordcloud_by_department.png"
                plt.savefig(department_wordcloud_path, dpi=160, bbox_inches="tight")
                plt.show()
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Key Observations

                Week 1 should end with explicit findings, not only charts. The next cell summarizes the most important observations from the analysis above.
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                top_department = department_counts.idxmax()
                top_department_pct = department_counts.iloc[0] / len(df) * 100
                top_city = city_counts.idxmax()
                top_city_pct = city_counts.iloc[0] / len(df) * 100
                top_channel = channel_counts.idxmax()
                top_channel_pct = channel_counts.iloc[0] / len(df) * 100
                avg_resolution_leader = resolution_summary.index[0]
                avg_resolution_value = resolution_summary.iloc[0]["mean"]

                observations = [
                    f"1. `{top_department}` receives the highest complaint volume with {department_counts.iloc[0]:,} complaints ({top_department_pct:.2f}% of the dataset).",
                    f"2. `Negative` is the dominant sentiment class with {sentiment_counts['Negative']:,} records, showing that dissatisfaction is the default tone of the corpus.",
                    f"3. `Critical` complaints already account for {sentiment_counts['Critical']:,} records, so Week 3 must optimize for minority-class recall rather than plain accuracy.",
                    f"4. `Medium` is the most common source priority, but the same exact complaint text can appear with different priorities, so `priority` is a noisy urgency label.",
                    f"5. `{top_city}` contributes the largest share of complaints at {city_counts.iloc[0]:,} records ({top_city_pct:.2f}%).",
                    f"6. `{top_channel}` is the leading complaint channel with {channel_counts.iloc[0]:,} submissions ({top_channel_pct:.2f}%), which is useful context for future integration planning.",
                    f"7. `{avg_resolution_leader}` has the slowest average resolution time at {avg_resolution_value:.2f} days, making it a strong candidate for operational process review.",
                    f"8. Exact duplicate complaint texts are common: {duplicate_text_rows:,} rows are repeats, leaving only {unique_texts:,} unique complaint texts in the entire dataset.",
                    "9. Duplicate complaint texts keep the same department and sentiment labels, but not always the same priority, which confirms the need for grouped splitting and caution with priority-based supervision.",
                    "10. The cleaned text preserves negation terms such as `no` and `not`, which is important for complaints like `no water supply` and for later sentiment modeling.",
                ]

                display(Markdown("### Written Observations"))
                display(Markdown("\\n".join(f"- {item}" for item in observations)))
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(
                """
                ## Week 1 Conclusion

                Week 1 is complete once the notebook is documented, the text has been cleaned into a reusable `clean_text` column, the data quality risks are written down, and the exploratory analysis is saved for reuse.

                **Ready for Week 2**
                - processed dataset export is available
                - core department and sentiment distributions are documented
                - duplicate-text leakage risk is clearly identified
                - the repo now has saved figures and a written summary under `docs/`
                """
            ).strip()
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            dedent(
                """
                summary_metrics = {
                    "rows": int(raw_rows),
                    "raw_columns": int(raw_columns),
                    "processed_columns": int(len(df.columns)),
                    "created_date_min": str(df["created_date"].min().date()),
                    "created_date_max": str(df["created_date"].max().date()),
                    "duplicate_id_rows": duplicate_id_rows,
                    "duplicate_text_rows": duplicate_text_rows,
                    "unique_texts": unique_texts,
                    "pending_without_closed_date": pending_without_closed,
                    "top_department": top_department,
                    "top_department_count": int(department_counts.iloc[0]),
                    "top_department_pct": round(float(top_department_pct), 2),
                    "top_city": top_city,
                    "top_city_count": int(city_counts.iloc[0]),
                    "top_city_pct": round(float(top_city_pct), 2),
                    "top_channel": top_channel,
                    "top_channel_count": int(channel_counts.iloc[0]),
                    "top_channel_pct": round(float(top_channel_pct), 2),
                    "avg_resolution_slowest_department": avg_resolution_leader,
                    "avg_resolution_slowest_value": round(float(avg_resolution_value), 2),
                    "negative_count": int(sentiment_counts["Negative"]),
                    "critical_count": int(sentiment_counts["Critical"]),
                    "wordnet_available": bool(WORDNET_AVAILABLE),
                    "processed_output_path": str(processed_output_path),
                    "figure_files": sorted(str(path.as_posix()) for path in FIG_DIR.glob("week1_*.png")),
                    "observation_count": len(observations),
                    "generated_at": pd.Timestamp.utcnow().isoformat(),
                }

                metrics_path = DOCS_DIR / "week1_metrics.json"
                with open(metrics_path, "w", encoding="utf-8") as file:
                    json.dump(summary_metrics, file, indent=2)

                display(Markdown(f"**Saved summary metrics to:** `{metrics_path}`"))
                display(summary_metrics)
                """
            ).strip()
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.x",
        },
    }
    return nb


def write_notebook() -> None:
    notebook = build_notebook()
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as file:
        nbf.write(notebook, file)


def execute_notebook() -> None:
    with NOTEBOOK_PATH.open("r", encoding="utf-8") as file:
        notebook = nbf.read(file, as_version=4)

    executor = ExecutePreprocessor(timeout=1800, kernel_name="python3")
    executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})

    with NOTEBOOK_PATH.open("w", encoding="utf-8") as file:
        nbf.write(notebook, file)


def write_summary() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    figure_lines = "\n".join(f"- `{path}`" for path in metrics["figure_files"])

    summary = (
        f"# Week 1 Execution Summary\n\n"
        f"Generated on `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`.\n\n"
        "## Completion Status\n\n"
        "Week 1 has been executed and documented successfully. The notebook now includes:\n"
        "- documented markdown sections\n"
        "- data quality checks\n"
        "- text preprocessing with negation preservation\n"
        "- a reusable `clean_text` column\n"
        "- saved EDA figures\n"
        "- written observations and a Week 1 conclusion\n\n"
        "## Dataset Snapshot\n\n"
        f"- Rows: `{metrics['rows']:,}`\n"
        f"- Raw columns: `{metrics['raw_columns']}`\n"
        f"- Processed columns after Week 1 feature creation: `{metrics['processed_columns']}`\n"
        f"- Date range: `{metrics['created_date_min']}` to `{metrics['created_date_max']}`\n"
        f"- Duplicate text rows: `{metrics['duplicate_text_rows']:,}`\n"
        f"- Unique complaint texts: `{metrics['unique_texts']:,}`\n"
        f"- Pending complaints without `closed_date`: `{metrics['pending_without_closed_date']:,}`\n\n"
        "## Key Findings\n\n"
        f"- `{metrics['top_department']}` is the busiest department with `{metrics['top_department_count']:,}` complaints (`{metrics['top_department_pct']}%`).\n"
        f"- `{metrics['top_city']}` contributes the highest city volume with `{metrics['top_city_count']:,}` complaints (`{metrics['top_city_pct']}%`).\n"
        f"- `{metrics['top_channel']}` is the main complaint channel with `{metrics['top_channel_count']:,}` submissions (`{metrics['top_channel_pct']}%`).\n"
        f"- `Negative` sentiment dominates the dataset with `{metrics['negative_count']:,}` rows.\n"
        f"- `Critical` sentiment already appears in `{metrics['critical_count']:,}` rows, which makes minority-class handling important for Week 3.\n"
        f"- `{metrics['avg_resolution_slowest_department']}` has the slowest mean resolution time at `{metrics['avg_resolution_slowest_value']}` days.\n"
        "- Duplicate complaint text is a major modeling risk, so Week 2 and Week 3 should use grouped splitting by exact text.\n\n"
        "## Generated Artifacts\n\n"
        "- Notebook: `week1.ipynb`\n"
        f"- Processed dataset: `{metrics['processed_output_path']}`\n"
        "- Figures:\n"
        f"{figure_lines}\n\n"
        "## Environment Note\n\n"
        f"`wordnet_available` was `{metrics['wordnet_available']}` during execution. "
        "Because downloadable NLTK corpora were unavailable locally, the notebook used an offline-safe lemmatization fallback. "
        "If WordNet resources are installed later, the same notebook code will automatically use them.\n"
    )

    SUMMARY_PATH.write_text(summary + "\n", encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    JUPYTER_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    IPYTHON_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["JUPYTER_RUNTIME_DIR"] = str(JUPYTER_RUNTIME_DIR)
    os.environ["IPYTHONDIR"] = str(IPYTHON_DIR)

    write_notebook()
    execute_notebook()
    write_summary()

    print(f"Notebook written and executed: {NOTEBOOK_PATH}")
    print(f"Summary written: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
