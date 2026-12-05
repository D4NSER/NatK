from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer

SIDES = {"left": 0, "right": 1}
TOKEN_RE = re.compile(r"[a-z0-9]+")
STEMMER = SnowballStemmer("english")


def stem_tokens(text: str) -> list[str]:
    return [STEMMER.stem(token) for token in TOKEN_RE.findall(text.casefold())]


def validate_candidates(candidates: pd.DataFrame, min_candidates: int, max_candidates: int) -> None:
    required = {"phrase", "side", "topic"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Candidate CSV is missing columns: {sorted(missing)}")
    candidates["side"] = candidates["side"].astype(str).str.strip().str.casefold()
    if not candidates["side"].isin(SIDES).all():
        raise ValueError("Candidate side values must be 'left' or 'right'.")
    counts = candidates["side"].value_counts().reindex(SIDES, fill_value=0)
    if (counts < min_candidates).any() or (counts > max_candidates).any():
        raise ValueError(
            "Expected "
            f"{min_candidates}–{max_candidates} candidates per side; "
            f"got left={counts['left']}, right={counts['right']}."
        )
    candidates["phrase"] = candidates["phrase"].astype(str).str.strip()
    if candidates["phrase"].eq("").any():
        raise ValueError("Candidate phrases must not be empty.")
    candidates["_stem_phrase"] = candidates["phrase"].map(lambda phrase: " ".join(stem_tokens(phrase)))
    if candidates["_stem_phrase"].eq("").any():
        raise ValueError("Candidate phrases must contain at least one English letter or digit.")
    if candidates["_stem_phrase"].duplicated().any():
        duplicate = candidates.loc[candidates["_stem_phrase"].duplicated(), "phrase"].tolist()[:5]
        raise ValueError(f"Duplicate phrases after English stemming: {duplicate}")


def score_candidates(
    articles: pd.DataFrame,
    candidates: pd.DataFrame,
    min_frequency: int,
    ratio_threshold: float,
) -> pd.DataFrame:
    candidate_features = candidates["_stem_phrase"].tolist()
    vocabulary = {phrase: index for index, phrase in enumerate(candidate_features)}
    max_words = max(len(phrase.split()) for phrase in candidate_features)
    vectorizer = CountVectorizer(
        analyzer="word",
        tokenizer=stem_tokens,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, max_words),
        vocabulary=vocabulary,
        binary=True,
    )
    matrix = vectorizer.transform(articles["content_clean"].fillna("").astype(str))
    labels = articles["bias"].astype(int).to_numpy()
    left_mask = labels == SIDES["left"]
    right_mask = labels == SIDES["right"]
    left_docs = int(left_mask.sum())
    right_docs = int(right_mask.sum())
    left_count = matrix[left_mask].sum(axis=0).A1
    right_count = matrix[right_mask].sum(axis=0).A1

    scores = candidates.drop(columns="_stem_phrase").copy()
    scores["left_articles"] = left_count
    scores["right_articles"] = right_count
    scores["total_articles"] = left_count + right_count
    scores["left_rate"] = (left_count + 0.5) / (left_docs + 1)
    scores["right_rate"] = (right_count + 0.5) / (right_docs + 1)
    scores["rate_ratio"] = scores[["left_rate", "right_rate"]].max(axis=1) / scores[
        ["left_rate", "right_rate"]
    ].min(axis=1)
    scores["expected_side_rate"] = [
        row.left_rate if row.side == "left" else row.right_rate
        for row in scores.itertuples()
    ]
    scores["opposite_side_rate"] = [
        row.right_rate if row.side == "left" else row.left_rate
        for row in scores.itertuples()
    ]
    scores["passes_frequency"] = scores["total_articles"] >= min_frequency
    scores["passes_direction"] = scores["expected_side_rate"] > scores["opposite_side_rate"]
    scores["passes_ratio"] = scores["rate_ratio"] >= ratio_threshold
    scores["selected"] = (
        scores["passes_frequency"] & scores["passes_direction"] & scores["passes_ratio"]
    )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidate phrases on training articles.")
    parser.add_argument("--articles", type=Path, default=Path("data/processed/articles_clean.csv"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits_clean_media.csv"))
    parser.add_argument("--candidates", type=Path, default=Path("data/lexicon_candidates.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--min-candidates", type=int, default=150)
    parser.add_argument("--max-candidates", type=int, default=300)
    parser.add_argument("--min-frequency", type=int, default=10)
    parser.add_argument("--ratio-threshold", type=float, default=1.5)
    parser.add_argument("--min-final", type=int, default=50)
    parser.add_argument("--max-final", type=int, default=100)
    args = parser.parse_args()

    articles = pd.read_csv(args.articles, keep_default_na=False, dtype={"ID": str})
    splits = pd.read_csv(args.splits, dtype={"ID": str})
    candidates = pd.read_csv(args.candidates)
    validate_candidates(candidates, args.min_candidates, args.max_candidates)
    train_ids = set(splits.loc[splits["split"] == "train", "ID"].astype(str))
    training = articles.loc[articles["ID"].astype(str).isin(train_ids)].copy()
    if training.empty:
        raise ValueError("No training articles match the cleaned split membership.")
    if not set(training["bias"].astype(int)).issubset({0, 1}):
        raise ValueError("Training labels must be binary: left=0, right=1.")
    if set(training["bias"].astype(int)) != {0, 1}:
        raise ValueError("The training split must contain both left and right articles.")

    scores = score_candidates(
        training, candidates, args.min_frequency, args.ratio_threshold
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "dictionary_candidate_scores.csv"
    scores.sort_values(["side", "selected", "rate_ratio"], ascending=[True, False, False]).to_csv(
        stats_path, index=False
    )

    selected_parts = []
    for side in SIDES:
        side_scores = scores.loc[(scores["side"] == side) & scores["selected"]].copy()
        side_scores.sort_values("rate_ratio", ascending=False, inplace=True)
        if len(side_scores) < args.min_final:
            raise ValueError(
                f"Only {len(side_scores)} usable {side} phrases remain; "
                f"need at least {args.min_final}. See {stats_path} and revise candidates "
                "or the ratio threshold."
            )
        selected_parts.append(side_scores.head(args.max_final))
    final = pd.concat(selected_parts, ignore_index=True)
    final[["phrase", "side", "topic", "left_articles", "right_articles", "left_rate", "right_rate", "rate_ratio"]].to_csv(
        args.output_dir / "political_dictionary.csv", index=False
    )
    print(
        "Saved dictionary with "
        f"{(final['side'] == 'left').sum()} left and "
        f"{(final['side'] == 'right').sum()} right phrases."
    )


if __name__ == "__main__":
    main()
