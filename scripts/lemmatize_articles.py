from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import spacy


DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def main():
    articles = pd.read_csv(
        DATA / "articles_clean.csv",
        usecols=["ID", "bias", "content_clean"],
        dtype={"ID": str},
        keep_default_na=False,
    )
    if not articles["ID"].is_unique or articles["ID"].eq("").any():
        raise ValueError("Article IDs must be unique and nonempty")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    text = articles.pop("content_clean")
    started = perf_counter()
    lemmas = []
    for index, doc in enumerate(nlp.pipe(text, batch_size=48, n_process=3), start=1):
        lemma = " ".join(
            (token.lemma_ or token.text).lower()
            for token in doc
            if not token.is_space and not token.is_punct
        )
        lemmas.append(lemma)
        if index % 5000 == 0:
            print(f"Lemmatized {index:,}/{len(articles):,} in {perf_counter() - started:.0f}s", flush=True)

    articles["content_lemma"] = lemmas
    with TemporaryDirectory(dir=DATA) as directory:
        temporary = Path(directory) / "articles_lemmatized.csv"
        articles.to_csv(temporary, index=False)
        temporary.replace(DATA / temporary.name)
    print(f"Saved {len(articles):,} lemmatized articles", flush=True)


if __name__ == "__main__":
    main()
