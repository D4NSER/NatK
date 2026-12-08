"""7 punktas: politinė ašis iš spaCy en_core_web_md žodžių vektorių.

Kiekvienam splitui (media, random) ir kiekvienam frazių šaltiniui:
  left_point  = left frazių vektorių vidurkis
  right_point = right frazių vektorių vidurkis
  axis        = right_point - left_point
Straipsnio vektorius = jo žodžių vektorių vidurkis be stop žodžių, skyrybos ir tarpų.
Straipsnio balas = kosinusinis panašumas su ašimi. Balas > slenkstis -> right.

Ašys:
  dictionary           - 1 nario žodynas (to splito)
  top_words            - 6 punkto top 30 + 30 logistinės regresijos žodžių
  top_words_no_template - tie patys, be šablonų / leidinių pavadinimų (category == template)

Slenkstis: 0 ir slenkstis, parinktas train dalyje pagal macro-F1. Vertinama valid ir test dalyse.
"""
import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score


REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "processed"
REPORTS = REPO / "reports"
SPLITS = ("media", "random")
PARTS = ("train", "valid", "test")
DICTIONARIES = {
    "media": DATA / "political_dictionary.csv",
    "random": DATA / "lexicon_random" / "political_dictionary.csv",
}
VECTOR_CACHE = DATA / "article_vectors_md.npz"


def mean_vector(nlp, doc):
    """Žodžių vektorių vidurkis be stop žodžių, skyrybos, tarpų ir žodžių be vektoriaus."""
    vectors = nlp.vocab.vectors
    keys = np.array(
        [t.orth for t in doc if not (t.is_stop or t.is_punct or t.is_space)], dtype=np.uint64
    )
    if not len(keys):
        return None
    rows = vectors.find(keys=keys)
    rows = rows[rows >= 0]
    if not len(rows):
        return None
    return vectors.data[rows].mean(axis=0)


def article_vectors(nlp, articles):
    # Cache galioja tik tiems patiems tekstams: pasikeitus valymui, vektoriai perskaičiuojami.
    digest = hashlib.sha256("\x00".join(articles["ID"] + "\x01" + articles["content_clean"]).encode("utf-8")).hexdigest()
    if VECTOR_CACHE.exists():
        cached = np.load(VECTOR_CACHE, allow_pickle=False)
        if "digest" in cached and str(cached["digest"]) == digest:
            print("Loaded cached article vectors", flush=True)
            return cached["vectors"], cached["empty"]

    dim = nlp.vocab.vectors.shape[1]
    result = np.zeros((len(articles), dim), dtype=np.float32)
    empty = np.zeros(len(articles), dtype=bool)
    # Reikia tik tokenizatoriaus: is_stop / is_punct ir vektoriai yra leksiniai.
    for i, doc in enumerate(nlp.tokenizer.pipe(articles["content_clean"], batch_size=256)):
        vector = mean_vector(nlp, doc)
        if vector is None:
            empty[i] = True
        else:
            result[i] = vector
        if (i + 1) % 5000 == 0:
            print(f"Vectorized {i + 1:,}/{len(articles):,}", flush=True)
    np.savez(VECTOR_CACHE, digest=digest, vectors=result, empty=empty)
    return result, empty


def build_axis(nlp, phrases):
    """phrases: DataFrame su stulpeliais phrase, side. Grąžina ašį ir informaciją apie praleistas frazes."""
    points, used, skipped = {}, {}, []
    for side in ("left", "right"):
        vectors = []
        for phrase in phrases.loc[phrases["side"] == side, "phrase"]:
            vector = mean_vector(nlp, nlp.make_doc(phrase))
            if vector is None:
                skipped.append(f"{phrase} ({side})")
            else:
                vectors.append(vector)
        if not vectors:
            raise ValueError(f"No {side} phrases with vectors")
        points[side] = np.mean(vectors, axis=0)
        used[side] = len(vectors)
    return points["right"] - points["left"], points, used, skipped


def cosine(matrix, axis):
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(axis)
    return np.divide(matrix @ axis, norms, out=np.zeros(len(matrix)), where=norms > 0)


def best_threshold(scores, labels):
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    f1 = [f1_score(labels, (scores > t).astype(int), average="macro") for t in candidates]
    return float(candidates[int(np.argmax(f1))])


def evaluate(labels, predicted):
    return {
        "articles": len(labels),
        "accuracy": accuracy_score(labels, predicted),
        "macro_f1": f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0),
        "left_recall": (predicted[labels == 0] == 0).mean(),
        "right_recall": (predicted[labels == 1] == 1).mean(),
    }


def axis_sources(split, nlp_md):
    dictionary = pd.read_csv(DICTIONARIES[split], keep_default_na=False)[["phrase", "side"]]
    top = pd.read_csv(REPORTS / "top_words.csv", keep_default_na=False)
    top = top[top["split"] == split].rename(columns={"word": "phrase"})
    return {
        "dictionary": dictionary,
        "top_words": top[["phrase", "side"]],
        "top_words_no_template": top.loc[top["category"] != "template", ["phrase", "side"]],
    }


def plot(split, scores_by_axis, labels, thresholds, part):
    names = list(scores_by_axis)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.8))
    for ax, name in zip(np.atleast_1d(axes), names):
        scores = scores_by_axis[name]
        bins = np.linspace(scores.min(), scores.max(), 50)
        ax.hist(scores[labels == 0], bins=bins, alpha=0.6, color="#3b6fb6", label="left")
        ax.hist(scores[labels == 1], bins=bins, alpha=0.6, color="#c8423b", label="right")
        ax.axvline(0, color="grey", linestyle=":", linewidth=1, label="0")
        ax.axvline(thresholds[name], color="black", linestyle="--", linewidth=1, label="train slenkstis")
        ax.set_title(f"{split} / {name} ({part})")
        ax.set_xlabel("kosinusinis panašumas su ašimi")
        ax.set_ylabel("straipsniai")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = REPORTS / f"axis_{split}_{part}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Part 7: political axis from spaCy vectors.")
    parser.parse_args()
    REPORTS.mkdir(exist_ok=True)

    nlp = spacy.load("en_core_web_md")
    articles = pd.read_csv(
        DATA / "articles_clean.csv", usecols=["ID", "bias", "content_clean"], dtype={"ID": str}, keep_default_na=False
    )
    vectors, empty = article_vectors(nlp, articles)
    position = {article_id: i for i, article_id in enumerate(articles["ID"])}
    print(f"Articles with empty vector: {int(empty.sum())}", flush=True)

    summary, report, comparison = [], [], []
    for split in SPLITS:
        membership = pd.read_csv(DATA / f"splits_clean_{split}.csv", dtype={"ID": str})
        index = {part: membership.loc[membership["split"] == part, "ID"].map(position).to_numpy() for part in PARTS}
        labels = {part: membership.loc[membership["split"] == part, "bias"].to_numpy() for part in PARTS}
        nonempty = {part: ~empty[index[part]] for part in PARTS}

        axes, scores, thresholds = {}, {}, {}
        for name, phrases in axis_sources(split, nlp).items():
            axis, points, used, skipped = build_axis(nlp, phrases)
            axes[name] = axis
            scores[name] = {part: cosine(vectors[index[part]], axis) for part in PARTS}
            train_mask = nonempty["train"]
            thresholds[name] = best_threshold(scores[name]["train"][train_mask], labels["train"][train_mask])
            report.append(
                f"=== {split} / {name} ===\n"
                f"phrases used: left {used['left']}, right {used['right']}; skipped (no vector): {skipped or '-'}\n"
                f"cos(left_point, right_point) = {cosine(points['left'][None], points['right'])[0]:.4f}\n"
                f"train-selected threshold = {thresholds[name]:.4f}\n"
            )
            for threshold_name, threshold in (("zero", 0.0), ("train_best", thresholds[name])):
                for part in PARTS:
                    mask = nonempty[part]
                    predicted = (scores[name][part][mask] > threshold).astype(int)
                    actual = labels[part][mask]
                    row = {
                        "split": split,
                        "axis": name,
                        "threshold_rule": threshold_name,
                        "threshold": threshold,
                        "part": part,
                        "empty_vectors": int((~mask).sum()),
                        **evaluate(actual, predicted),
                    }
                    summary.append(row)
                    if part == "test":
                        report.append(
                            f"--- test, threshold {threshold_name} = {threshold:.4f}\n"
                            + classification_report(actual, predicted, labels=[0, 1], target_names=["left", "right"], digits=4, zero_division=0)
                            + f"Confusion matrix (rows actual, columns predicted; left, right)\n{confusion_matrix(actual, predicted, labels=[0, 1])}\n"
                        )

        # Ašių palyginimas: kryptis ir straipsnių balų koreliacija test dalyje.
        names = list(axes)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                comparison.append(
                    {
                        "split": split,
                        "axis_a": a,
                        "axis_b": b,
                        "axis_cosine": cosine(axes[a][None], axes[b])[0],
                        "test_score_pearson": np.corrcoef(scores[a]["test"], scores[b]["test"])[0, 1],
                    }
                )

        for part in ("train", "test"):
            plot(split, {n: scores[n][part] for n in names}, labels[part], thresholds, part)

        pd.DataFrame(
            {
                "ID": membership.loc[membership["split"] == "test", "ID"].to_numpy(),
                "bias": labels["test"],
                **{f"score_{n}": scores[n]["test"] for n in names},
            }
        ).to_csv(REPORTS / f"axis_scores_{split}_test.csv", index=False)

    summary = pd.DataFrame(summary)
    comparison = pd.DataFrame(comparison)
    summary.to_csv(REPORTS / "axis_summary.csv", index=False)
    comparison.to_csv(REPORTS / "axis_comparison.csv", index=False)
    (REPORTS / "axis_report.txt").write_text("\n".join(report), encoding="utf-8")

    pd.set_option("display.width", 200)
    test = summary[summary["part"] == "test"]
    print(test[["split", "axis", "threshold_rule", "threshold", "accuracy", "macro_f1", "left_recall", "right_recall"]].round(4).to_string(index=False))
    print()
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
