from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REPOSITORY_URL = (
    "https://github.com/ramybaly/Article-Bias-Prediction/archive/refs/heads/main.zip"
)
REQUIRED_FIELDS = ("topic", "source", "url", "authors", "content_original", "bias_text")
BIAS_TO_LABEL = {"left": 0, "right": 1}
SPLIT_NAMES = ("train", "valid", "test")


def download_dataset(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "Article-Bias-Prediction"
    if (target / "data" / "jsons").is_dir():
        return target

    with tempfile.TemporaryDirectory(dir=destination) as temp_dir:
        archive_path = Path(temp_dir) / "dataset.zip"
        urllib.request.urlretrieve(REPOSITORY_URL, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            root = Path(temp_dir).resolve()
            for member in archive.infolist():
                member_path = (root / member.filename).resolve()
                if root not in member_path.parents and member_path != root:
                    raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            archive.extractall(root)
        extracted = next(Path(temp_dir).glob("Article-Bias-Prediction-*"))
        shutil.move(str(extracted), target)
    return target


def publisher_domain(source_url: object, url: object) -> str:
    for value in (source_url, url):
        if not isinstance(value, str) or not value.strip():
            continue
        candidate = value.strip()
        if "://" not in candidate:
            candidate = f"//{candidate}"
        hostname = urlsplit(candidate).hostname
        if hostname:
            hostname = hostname.casefold().rstrip(".")
            for prefix in ("www.", "m.", "amp.", "mobile.", "edition."):
                if hostname.startswith(prefix):
                    hostname = hostname[len(prefix):]
                    break
            return hostname
    return ""


def load_articles(json_dir: Path) -> pd.DataFrame:
    records = []
    for path in sorted(json_dir.glob("*.json")):
        with path.open(encoding="utf-8") as file:
            item = json.load(file)
        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(f"{path.name} is missing required fields: {missing}")
        article_id = str(item.get("ID") or path.stem)
        bias_text = str(item["bias_text"]).strip().casefold()
        if bias_text not in {"left", "center", "right"}:
            raise ValueError(f"Unexpected bias_text={item['bias_text']!r} in {path.name}")
        records.append(
            {
                "ID": article_id,
                "topic": item["topic"],
                "source": item["source"],
                "publisher_domain": publisher_domain(
                    item.get("source_url"), item.get("url")
                ),
                "url": item["url"],
                "authors": item["authors"],
                "content_original": item["content_original"],
                "bias_text": bias_text,
                "bias": BIAS_TO_LABEL.get(bias_text),
            }
        )
    if not records:
        raise FileNotFoundError(f"No article JSON files found in {json_dir}")

    articles = pd.DataFrame.from_records(records)
    if articles["ID"].duplicated().any():
        duplicates = articles.loc[articles["ID"].duplicated(), "ID"].tolist()[:5]
        raise ValueError(f"Duplicate article IDs found: {duplicates}")
    return articles


def load_split_ids(
    split_dir: Path, all_article_ids: set[str], binary_article_ids: set[str]
) -> tuple[dict[str, list[str]], dict]:
    memberships: dict[str, list[str]] = {}
    report: dict = {"missing_ids": {}, "center_ids": {}, "overlap_ids": {}}
    seen: set[str] = set()
    for split_name in SPLIT_NAMES:
        path = split_dir / f"{split_name}.tsv"
        split_df = pd.read_csv(path, sep="\t", dtype={"ID": str})
        if "ID" not in split_df:
            raise ValueError(f"Split file has no ID column: {path}")
        ids = split_df["ID"].astype(str)
        duplicated = ids[ids.duplicated()].unique().tolist()
        if duplicated:
            raise ValueError(f"Duplicate IDs in {path}: {duplicated[:5]}")
        missing = sorted(set(ids) - all_article_ids)
        center = sorted((set(ids) & all_article_ids) - binary_article_ids)
        report["missing_ids"][split_name] = len(missing)
        report["center_ids"][split_name] = len(center)
        overlap = sorted(set(ids) & seen)
        report["overlap_ids"][split_name] = len(overlap)
        if overlap:
            raise ValueError(f"Article IDs occur in multiple splits: {overlap[:5]}")
        seen.update(ids)
        memberships[split_name] = [
            article_id for article_id in ids if article_id in binary_article_ids
        ]
    return memberships, report


def grouped_memberships(
    articles: pd.DataFrame,
    test_size: float = 0.1,
    valid_size: float = 0.1,
    random_state: int = 42,
) -> dict[str, list[str]]:
    if not 0 < test_size < 1 or not 0 < valid_size < 1 - test_size:
        raise ValueError("test_size and valid_size must be positive and sum to less than 1")
    group_column = "publisher_domain" if "publisher_domain" in articles else "source"
    groups = articles[group_column].fillna("").astype(str).to_numpy()
    if "publisher_domain" in articles:
        missing_groups = groups == ""
        groups[missing_groups] = (
            articles.loc[missing_groups, "source"].fillna("").astype(str).to_numpy()
        )
    missing_groups = groups == ""
    groups[missing_groups] = articles.loc[missing_groups, "ID"].astype(str).to_numpy()
    ids = articles["ID"].astype(str).to_numpy()
    all_indices = list(range(len(articles)))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_valid_idx, test_idx = next(outer.split(all_indices, groups=groups))
    inner_fraction = valid_size / (1 - test_size)
    inner = GroupShuffleSplit(n_splits=1, test_size=inner_fraction, random_state=random_state)
    train_rel, valid_rel = next(
        inner.split(train_valid_idx, groups=groups[train_valid_idx])
    )
    indices = {
        "train": train_valid_idx[train_rel],
        "valid": train_valid_idx[valid_rel],
        "test": test_idx,
    }
    return {name: ids[index].tolist() for name, index in indices.items()}


def publisher_overlap(
    articles: pd.DataFrame, memberships: dict[str, list[str]]
) -> dict[str, list[str]]:
    group_column = "publisher_domain" if "publisher_domain" in articles else "source"
    group_by_id = articles.set_index("ID")[group_column].fillna("").astype(str)
    if "publisher_domain" in articles:
        source_by_id = articles.set_index("ID")["source"].fillna("").astype(str)
        group_by_id = group_by_id.where(group_by_id.ne(""), source_by_id)
        group_by_id = group_by_id.where(
            group_by_id.ne(""), pd.Series(group_by_id.index, index=group_by_id.index)
        )
    groups = {
        name: set(group_by_id.reindex(ids).dropna())
        for name, ids in memberships.items()
    }
    overlaps = {}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlaps[f"{left}_vs_{right}"] = sorted(groups[left] & groups[right])
    return overlaps


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the article-bias dataset and splits.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/Article-Bias-Prediction"))
    parser.add_argument("--download", action="store_true", help="Download the dataset if absent.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    dataset_dir = download_dataset(args.dataset_dir.parent) if args.download else args.dataset_dir
    articles_all = load_articles(dataset_dir / "data" / "jsons")
    class_counts = articles_all["bias_text"].value_counts().to_dict()
    articles = articles_all.loc[articles_all["bias_text"].isin(BIAS_TO_LABEL)].copy()
    articles["bias"] = articles["bias_text"].map(BIAS_TO_LABEL).astype("int8")
    articles.reset_index(drop=True, inplace=True)
    article_ids = set(articles["ID"])
    bias_by_id = articles.set_index("ID")["bias_text"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    articles.to_csv(args.output_dir / "articles.csv", index=False)

    report_rows = [
        {"metric": "all_articles", "value": len(articles_all)},
        {"metric": "center_removed", "value": class_counts.get("center", 0)},
        {"metric": "left_articles", "value": class_counts.get("left", 0)},
        {"metric": "right_articles", "value": class_counts.get("right", 0)},
    ]
    for split_type in ("random", "media"):
        memberships, split_report = load_split_ids(
            dataset_dir / "data" / "splits" / split_type,
            set(articles_all["ID"]),
            article_ids,
        )
        memberships = {
            name: [article_id for article_id in ids if article_id in article_ids]
            for name, ids in memberships.items()
        }
        overlaps = publisher_overlap(articles, memberships)
        fallback_used = split_type == "media" and any(overlaps.values())
        if fallback_used:
            memberships = grouped_memberships(articles, random_state=args.random_state)
            overlaps = publisher_overlap(articles, memberships)
            if any(overlaps.values()):
                raise RuntimeError("GroupShuffleSplit produced overlapping publisher groups.")

        split_records = [
            {"ID": article_id, "split": split_name}
            for split_name, ids in memberships.items()
            for article_id in ids
        ]
        pd.DataFrame(split_records).to_csv(
            args.output_dir / f"splits_{split_type}.csv", index=False
        )
        for split_name, ids in memberships.items():
            report_rows.append(
                {"metric": f"{split_type}_{split_name}_articles", "value": len(ids)}
            )
            label_counts = bias_by_id.reindex(ids).value_counts()
            for label in BIAS_TO_LABEL:
                report_rows.append(
                    {
                        "metric": f"{split_type}_{split_name}_{label}_articles",
                        "value": int(label_counts.get(label, 0)),
                    }
                )
        assigned_ids = {
            article_id for ids in memberships.values() for article_id in ids
        }
        unassigned = articles.loc[~articles["ID"].isin(assigned_ids), "bias_text"]
        report_rows.extend(
            [
                {
                    "metric": f"{split_type}_unassigned_articles",
                    "value": len(unassigned),
                },
                {
                    "metric": f"{split_type}_unassigned_left",
                    "value": int((unassigned == "left").sum()),
                },
                {
                    "metric": f"{split_type}_unassigned_right",
                    "value": int((unassigned == "right").sum()),
                },
            ]
        )
        report_rows.extend(
            [
                {
                    "metric": f"{split_type}_publisher_overlap_{pair}",
                    "value": len(sources),
                }
                for pair, sources in overlaps.items()
            ]
        )
        report_rows.extend(
            [
                {
                    "metric": f"{split_type}_fallback_used",
                    "value": int(fallback_used),
                },
                {
                    "metric": f"{split_type}_missing_ids",
                    "value": sum(split_report["missing_ids"].values()),
                },
                {
                    "metric": f"{split_type}_center_ids_removed",
                    "value": sum(split_report["center_ids"].values()),
                },
            ]
        )

    pd.DataFrame(report_rows).to_csv(args.output_dir / "dataset_summary.csv", index=False)
    print(f"Loaded {len(articles_all):,}; retained left/right {len(articles):,}.")
    print(f"Saved dataset and split memberships to {args.output_dir}")


if __name__ == "__main__":
    main()
