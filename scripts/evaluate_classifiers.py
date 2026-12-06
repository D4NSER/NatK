import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from joblib import Memory
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from scripts.build_dictionary import stem_tokens


REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "processed"
REPORTS = REPO / "reports"
MODELS = REPO / "models"
SPLITS = ("media", "random")
CLASSES = [0, 1]
LABELS = ["left", "right"]


def read_csv(path, columns=None):
    return pd.read_csv(path, usecols=columns, dtype={"ID": str}, keep_default_na=False)


def split_rows(articles, name):
    membership = read_csv(DATA / f"splits_clean_{name}.csv")
    frame = membership.merge(articles, on="ID", validate="one_to_one", suffixes=("", "_article"))
    if len(frame) != len(membership) or not frame["bias"].eq(frame["bias_article"]).all():
        raise ValueError(f"{name}: article IDs or labels differ from the split")
    sets = {part: frame.loc[frame["split"].eq(part)] for part in ("train", "valid", "test")}
    if sum(map(len, sets.values())) != len(frame):
        raise ValueError(f"{name}: unknown split part")
    if any(set(rows["bias"]) != set(CLASSES) for rows in sets.values()):
        raise ValueError(f"{name}: classes missing in a split part")
    if name == "media":
        publishers = frame["publisher_domain"]
        if publishers.eq("").any() or frame.groupby("publisher_domain")["split"].nunique().gt(1).any():
            raise ValueError("Media split has missing or shared publisher domains")
    return sets


def metrics(actual, predicted):
    if not len(actual):
        return {"articles": 0, "accuracy": None, "macro_f1": None}
    return {
        "articles": len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0),
    }


def report(actual, predicted):
    if not len(actual):
        return "No articles to evaluate.\n"
    scores = classification_report(actual, predicted, labels=CLASSES, target_names=LABELS, digits=4, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    return f"{scores}\nConfusion matrix (rows actual, columns predicted; left, right)\n{matrix}\n"


def score_lexicon(texts, dictionary, majority):
    phrases = [" ".join(stem_tokens(phrase)) for phrase in dictionary["phrase"]]
    if any(not phrase for phrase in phrases) or len(set(phrases)) != len(phrases):
        raise ValueError("Dictionary stems must be nonempty and unique")
    if set(dictionary["side"]) != set(LABELS):
        raise ValueError("The dictionary must contain both sides")
    vectorizer = CountVectorizer(
        tokenizer=stem_tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, max(len(phrase.split()) for phrase in phrases)),
        vocabulary={phrase: index for index, phrase in enumerate(phrases)},
    )
    counts = vectorizer.transform(texts)
    left = np.asarray(counts[:, dictionary["side"].eq("left").to_numpy()].sum(axis=1)).ravel()
    right = np.asarray(counts[:, dictionary["side"].eq("right").to_numpy()].sum(axis=1)).ravel()
    total = left + right
    score = np.divide(right - left, total, out=np.zeros(len(total)), where=total > 0)
    predictions = np.select([score < 0, score > 0], [0, 1], default=majority)
    return left, right, score, predictions


def evaluate_lexicons():
    articles = read_csv(
        DATA / "articles_clean.csv", ["ID", "bias", "content_clean", "publisher_domain"]
    )
    results = []
    sections = []
    for name in SPLITS:
        rows = split_rows(articles, name)
        dictionary_dir = DATA if name == "media" else DATA / "lexicon_random"
        dictionary = read_csv(dictionary_dir / "political_dictionary.csv")
        majority = int(rows["train"]["bias"].mode().iloc[0])
        test = rows["test"]
        left, right, score, predictions = score_lexicon(test["content_clean"], dictionary, majority)
        has_hits = (left + right) > 0
        no_hits = int((~has_hits).sum())
        ties = int(((score == 0) & has_hits).sum())
        for label, selection in (("all", np.ones(len(test), dtype=bool)), ("with_hits", has_hits)):
            actual = test.loc[selection, "bias"]
            predicted = predictions[selection]
            row = {
                "split": name,
                "subset": label,
                "majority": LABELS[majority],
                "no_hits": no_hits,
                "no_hits_pct": 100 * no_hits / len(test),
                "ties_with_hits": ties,
                **metrics(actual, predicted),
            }
            results.append(row)
            sections.append(f"{name} / {label}\n{report(actual, predicted)}")
            print(row, flush=True)

    pd.DataFrame(results).to_csv(REPORTS / "lexicon_summary.csv", index=False)
    (REPORTS / "lexicon_report.txt").write_text("\n".join(sections), encoding="utf-8")


def estimators():
    return (
        (LogisticRegression(solver="liblinear", max_iter=1000, random_state=42), {"classifier__C": [0.5, 2.0]}),
        (MultinomialNB(), {"classifier__alpha": [0.1, 1.0]}),
        (LinearSVC(random_state=42, max_iter=5000), {"classifier__C": [0.5, 2.0]}),
        (KNeighborsClassifier(algorithm="brute", n_jobs=2), {"classifier__n_neighbors": [5, 15]}),
    )


def fit_on_train(rows, name, memory):
    train, valid = rows["train"], rows["valid"]
    text = train["content_lemma"]
    labels = train["bias"]
    if name == "media":
        groups = train["publisher_domain"]
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        folds = list(splitter.split(text, labels, groups))
        for fitting, scoring in folds:
            if set(groups.iloc[fitting]) & set(groups.iloc[scoring]):
                raise ValueError("Media inner fold shares a publisher")
    else:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        folds = list(splitter.split(text, labels))

    results = []
    for estimator, grid in estimators():
        model_name = type(estimator).__name__
        pipeline = Pipeline(
            [("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5)), ("classifier", estimator)],
            memory=memory,
        )
        search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=folds, error_score="raise")
        print(f"Fitting {name} {model_name}", flush=True)
        search.fit(text, labels)
        fitted = search.best_estimator_.set_params(memory=None)
        valid_predictions = fitted.predict(valid["content_lemma"])
        valid_f1 = metrics(valid["bias"], valid_predictions)["macro_f1"]
        row = {
            "split": name,
            "model": model_name,
            "best_params": str(search.best_params_),
            "train_cv_macro_f1": search.best_score_,
            "valid_macro_f1": valid_f1,
        }
        results.append((row, fitted))
        print(row, flush=True)
    return results


def save_and_verify_logistic(model, name, text, predictions):
    model_path = MODELS / f"logistic_regression_{name}.joblib"
    vectorizer_path = MODELS / f"tfidf_vectorizer_{name}.joblib"
    joblib.dump(model, model_path, compress=3)
    joblib.dump(model.named_steps["tfidf"], vectorizer_path, compress=3)
    reloaded = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    classifier = reloaded.named_steps["classifier"]
    assert classifier.classes_.tolist() == CLASSES
    assert classifier.coef_.shape == (1, len(vectorizer.get_feature_names_out()))
    assert np.array_equal(reloaded.predict(text), predictions)
    assert np.array_equal(classifier.predict(vectorizer.transform(text)), predictions)


def evaluate_models():
    articles = read_csv(DATA / "articles_lemmatized.csv", ["ID", "bias", "content_lemma"])
    domains = read_csv(DATA / "articles_clean.csv", ["ID", "publisher_domain"])
    articles = articles.merge(domains, on="ID", validate="one_to_one")
    if len(articles) != len(domains) or articles["content_lemma"].str.strip().eq("").any():
        raise ValueError("Missing or empty lemmatized articles")
    rows = {name: split_rows(articles, name) for name in SPLITS}

    with TemporaryDirectory(prefix="natk-tfidf-") as cache, config_context(working_memory=96):
        memory = Memory(cache, verbose=0)
        fitted = {name: fit_on_train(rows[name], name, memory) for name in SPLITS}
        summary = []
        sections = []
        for name in SPLITS:
            test = rows[name]["test"]
            text = test["content_lemma"]
            for row, model in fitted[name]:
                predictions = model.predict(text)
                result = {**row, **metrics(test["bias"], predictions)}
                summary.append(result)
                sections.append(f"{name} / {row['model']}\n{report(test['bias'], predictions)}")
                if row["model"] == "LogisticRegression":
                    save_and_verify_logistic(model, name, text, predictions)
                print(result, flush=True)

    pd.DataFrame(summary).to_csv(REPORTS / "ml_summary.csv", index=False)
    (REPORTS / "ml_report.txt").write_text("\n".join(sections), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate classifications on the media and random splits.")
    parser.add_argument("experiment", choices=["lexicon", "ml"])
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    if args.experiment == "lexicon":
        evaluate_lexicons()
    else:
        MODELS.mkdir(exist_ok=True)
        evaluate_models()


if __name__ == "__main__":
    main()
