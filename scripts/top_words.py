"""6 punktas: svarbiausi logistinės regresijos žodžiai, palyginimas su žodynu ir klaidų pavyzdžiai.

Iš 2 nario išsaugoto modelio paimami coef_[0] ir get_feature_names_out().
bias: 0 = left, 1 = right, todėl teigiamas koeficientas rodo right, neigiamas - left.

Išvestys (reports/):
  top_words.csv                - top N žodžių kiekvienai pusei ir jų kategorija
  top_words_vs_dictionary.csv  - žodyno frazės: ar modelis jas turi, koeficientas, rangas, ar sutampa pusė
  top_words_summary.txt        - suvestinė: sutampa / tik žodyne / tik modelyje
  misclassified_{split}.csv    - ~20 klaidingai klasifikuotų test straipsnių su stulpeliu error_type pildymui"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS


REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "processed"
MODELS = REPO / "models"
REPORTS = REPO / "reports"
SPLITS = ("media", "random")
LABELS = {0: "left", 1: "right"}
DICTIONARIES = {
    "media": DATA / "political_dictionary.csv",
    "random": DATA / "lexicon_random" / "political_dictionary.csv",
}

# Rankinė anotacija (lemų forma). Papildykite, jei po perskaičiavimo atsiras naujų.
# template   - svetainių šablonai, nuotraukų kreditai, leidinių pavadinimai -> pranešti 1 nariui
# style      - leidinio rašymo stilius (kreipiniai, vardų forma, datos), ne politinis turinys
# function   - funkciniai žodžiai ir dažnos konstrukcijos be aiškios politinės prasmės
# kita        -> political
TEMPLATE = {
    "continue below", "story continue", "below", "continue", "story", "also on",
    "getty", "getty images", "images", "vox", "ad ad", "click here", "more on", "more on this",
    "analysis opinion", "read", "read more", "see also", "main story", "continue reading",
    "this article",
}
STYLE = {
    "mr", "mrs", "ms", "mr obama", "mrs clinton", "say mr", "president trump", "president obama",
    "president barack", "barack obama", "barack", "president donald", "donald trump", "donald",
    "us", "the us", "calif", "sen", "yesterday", "sunday", "on monday", "on tuesday", "on wednesday",
    "on thursday", "on friday", "sept", "percent", "the obama", "president", "hillary", "chair", "aide",
}
FUNCTION = {
    "on", "in", "for", "of", "but", "have", "his", "like", "say the", "tell the", "also say",
    "tell", "on this", "accord to", "accord", "report", "expert", "it", "there", "could", "should",
    "such", "more", "be also", "be more", "he say", "she say", "say", "would", "this", "that",
}


def category(word):
    if word in TEMPLATE:
        return "template"
    if word in STYLE:
        return "style"
    if word in FUNCTION:
        return "function"
    return "political"


def content_tokens(text):
    # Žodžiai be stop žodžių, kad "the left" nesutaptų su "secure the border" vien dėl "the".
    return {token for token in text.split() if token not in STOP_WORDS}


def load_model(split):
    model = joblib.load(MODELS / f"logistic_regression_{split}.joblib")
    vectorizer = joblib.load(MODELS / f"tfidf_vectorizer_{split}.joblib")
    classifier = model.named_steps["classifier"]
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError(f"{split}: expected classes [0, 1], got {classifier.classes_}")
    coefficients = classifier.coef_[0]
    words = vectorizer.get_feature_names_out()
    if len(coefficients) != len(words):
        raise ValueError(f"{split}: {len(coefficients)} coefficients but {len(words)} features")
    return model, vectorizer, words, coefficients


def top_words(split, words, coefficients, n):
    order = np.argsort(coefficients)
    rows = []
    for side, indices in (("right", order[::-1][:n]), ("left", order[:n])):
        for rank, index in enumerate(indices, start=1):
            word = words[index]
            rows.append(
                {
                    "split": split,
                    "side": side,
                    "rank": rank,
                    "word": word,
                    "coefficient": coefficients[index],
                    "category": category(word),
                }
            )
    return rows


def lemmatize(nlp, phrases):
    # Ta pati taisyklė kaip scripts/lemmatize_articles.py, kad frazės atitiktų modelio požymius.
    return [
        " ".join((t.lemma_ or t.text).lower() for t in doc if not t.is_space and not t.is_punct)
        for doc in nlp.pipe(phrases)
    ]


def compare_with_dictionary(split, nlp, words, coefficients, top):
    dictionary = pd.read_csv(DICTIONARIES[split], keep_default_na=False)
    dictionary["lemma"] = lemmatize(nlp, dictionary["phrase"].tolist())

    index = {word: i for i, word in enumerate(words)}
    # Rangas pagal pusę: 1 = stipriausias tos pusės požymis visame modelyje.
    right_rank = pd.Series(coefficients).rank(ascending=False).to_numpy()
    left_rank = pd.Series(coefficients).rank(ascending=True).to_numpy()

    top_split = top[top["split"] == split]
    top_set = {(row.side, row.word) for row in top_split.itertuples()}
    top_tokens = {side: content_tokens(" ".join(top_split.loc[top_split["side"] == side, "word"])) for side in LABELS.values()}

    rows = []
    for row in dictionary.itertuples():
        i = index.get(row.lemma)
        coef = coefficients[i] if i is not None else np.nan
        model_side = None if i is None else ("right" if coef > 0 else "left")
        rows.append(
            {
                "split": split,
                "phrase": row.phrase,
                "lemma": row.lemma,
                "dictionary_side": row.side,
                "in_model_vocabulary": i is not None,
                "coefficient": coef,
                "model_side": model_side,
                "same_side": model_side == row.side if i is not None else None,
                "rank_on_own_side": (right_rank if row.side == "right" else left_rank)[i] if i is not None else np.nan,
                "in_top": (row.side, row.lemma) in top_set,
                "shares_word_with_top": bool(content_tokens(row.lemma) & top_tokens[row.side]),
            }
        )
    return pd.DataFrame(rows)


def summarize(split, comparison, top, n_features):
    top_split = top[top["split"] == split]
    in_vocab = comparison[comparison["in_model_vocabulary"]]
    lines = [f"=== {split} ===", f"Model features: {n_features:,}"]
    lines.append(f"Top words by category: {top_split['category'].value_counts().to_dict()}")
    for side in ("right", "left"):
        part = top_split[top_split["side"] == side]
        lines.append(f"  {side} template words: {', '.join(part.loc[part['category'] == 'template', 'word']) or '-'}")
    lines.append("")
    lines.append(f"Dictionary phrases: {len(comparison)}")
    lines.append(f"  in model vocabulary (uni/bigram, min_df=5): {len(in_vocab)}")
    lines.append(f"  model agrees on side: {int(in_vocab['same_side'].sum())} / {len(in_vocab)}")
    lines.append(f"  in top words exactly: {int(comparison['in_top'].sum())}")
    lines.append(f"  share at least one word with same-side top words: {int(comparison['shares_word_with_top'].sum())}")

    lines.append("\nSUTAMPA (žodyno frazė yra top sąraše):")
    lines += [f"  {r.phrase} ({r.dictionary_side})" for r in comparison[comparison["in_top"]].itertuples()] or ["  -"]

    lines.append("\nŽODYNE, bet modelis priskiria PRIEŠINGAI pusei:")
    wrong = in_vocab[~in_vocab["same_side"].astype(bool)].sort_values("coefficient")
    lines += [f"  {r.phrase} ({r.dictionary_side}) coef {r.coefficient:+.3f}" for r in wrong.itertuples()] or ["  -"]

    lines.append("\nŽODYNE, stipriausios pagal modelį (savo pusėje):")
    strong = in_vocab[in_vocab["same_side"].astype(bool)].sort_values("rank_on_own_side").head(10)
    lines += [f"  {r.phrase} ({r.dictionary_side}) coef {r.coefficient:+.3f}, rank {int(r.rank_on_own_side):,}" for r in strong.itertuples()]

    lines.append("\nTIK MODELYJE (top political žodžiai, kurių nėra nė vienoje žodyno frazėje):")
    dict_tokens = content_tokens(" ".join(comparison["lemma"]))
    political = top_split[top_split["category"] == "political"]
    only_model = political[[not (content_tokens(w) & dict_tokens) for w in political["word"]]]
    lines += [f"  {r.word} ({r.side}) coef {r.coefficient:+.3f}" for r in only_model.itertuples()] or ["  -"]
    return "\n".join(lines) + "\n"


def misclassified(split, model, vectorizer, coefficients, articles, per_direction, seed):
    membership = pd.read_csv(DATA / f"splits_clean_{split}.csv", dtype={"ID": str})
    test = membership[membership["split"] == "test"].merge(articles, on="ID", suffixes=("", "_article"))
    probability = model.predict_proba(test["content_lemma"])[:, 1]
    test["predicted"] = (probability >= 0.5).astype(int)
    test["prob_right"] = probability
    errors = test[test["predicted"] != test["bias"]]

    # Po vienodai abiejų klaidų krypčių: left->right ir right->left.
    sample = pd.concat(
        group.sample(min(per_direction, len(group)), random_state=seed) for _, group in errors.groupby("bias")
    )

    words = vectorizer.get_feature_names_out()
    matrix = vectorizer.transform(sample["content_lemma"])
    contributions = []
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index)
        values = row.data * coefficients[row.indices]
        sign = 1 if sample["predicted"].iloc[row_index] == 1 else -1
        best = np.argsort(-sign * values)[:8]
        contributions.append(", ".join(f"{words[row.indices[j]]} ({values[j]:+.3f})" for j in best))

    return pd.DataFrame(
        {
            "split": split,
            "ID": sample["ID"].to_numpy(),
            "source": sample["source"].to_numpy(),
            "publisher_domain": sample["publisher_domain"].to_numpy(),
            "topic": sample["topic"].to_numpy(),
            "actual": sample["bias"].map(LABELS).to_numpy(),
            "predicted": sample["predicted"].map(LABELS).to_numpy(),
            "prob_right": sample["prob_right"].round(3).to_numpy(),
            "top_contributing_words": contributions,
            "text_start": sample["content_clean"].str.slice(0, 600).to_numpy(),
            "error_type": "",  # pildyti rankiniu būdu
            "notes": "",
        }
    ), {"test": len(test), "errors": len(errors), "left_as_right": int((errors["bias"] == 0).sum()), "right_as_left": int((errors["bias"] == 1).sum())}


def main():
    parser = argparse.ArgumentParser(description="Part 6: top logistic regression words and error samples.")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--errors-per-direction", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    lemmas = pd.read_csv(DATA / "articles_lemmatized.csv", usecols=["ID", "content_lemma"], dtype={"ID": str}, keep_default_na=False)
    clean = pd.read_csv(
        DATA / "articles_clean.csv",
        usecols=["ID", "bias", "topic", "source", "publisher_domain", "content_clean"],
        dtype={"ID": str},
        keep_default_na=False,
    )
    articles = clean.merge(lemmas, on="ID", validate="one_to_one")

    top_rows, comparisons, summary = [], [], []
    for split in SPLITS:
        model, vectorizer, words, coefficients = load_model(split)
        top = pd.DataFrame(top_words(split, words, coefficients, args.n))
        top_rows.append(top)

        comparison = compare_with_dictionary(split, nlp, words, coefficients, top)
        comparisons.append(comparison)
        summary.append(summarize(split, comparison, top, len(words)))

        errors, counts = misclassified(split, model, vectorizer, coefficients, articles, args.errors_per_direction, args.seed)
        errors.to_csv(REPORTS / f"misclassified_{split}.csv", index=False, encoding="utf-8-sig")
        summary.append(f"Test errors: {counts}\n")
        print(f"{split}: done ({counts})", flush=True)

    pd.concat(top_rows).to_csv(REPORTS / "top_words.csv", index=False)
    pd.concat(comparisons).to_csv(REPORTS / "top_words_vs_dictionary.csv", index=False)
    text = "\n".join(summary)
    (REPORTS / "top_words_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
