from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd


URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
HANDLE_RE = re.compile(r"@[A-Z0-9_]+", re.IGNORECASE)
PIC_TWITTER_RE = re.compile(r"\bpic\.twitter\b\S*", re.IGNORECASE)
AD_LABEL_RE = re.compile(r"\bADVERTISEMENT\b", re.IGNORECASE)
SECTION_LABEL_RE = re.compile(
    r"(?im)^\s*(?:ANALYSIS|OPINION)(?:\s*/\s*(?:ANALYSIS|OPINION))?\s*:\s*"
)
# Politico: "Story Continued Below" tarp pastraipų ir "( Also on POLITICO: antraštė)" / "( PHOTOS: ...)".
STORY_CONTINUED_RE = re.compile(r"\bStory\s+Continued\s+Below\b", re.IGNORECASE)
INLINE_RELATED_RE = re.compile(
    r"\(\s*(?:Also\s+on\b[^:()\n]{0,40}|PHOTOS?|VIDEOS?)\s*:[^()\n]*\)", re.IGNORECASE
)
# Nuotraukų kreditai: "(Photo by X/Getty Images)", "Photograph: X/Getty Images",
# "X/AFP via Getty Images", "(AP Photo/X)", "| AP Photo", "(Photo credit should read ...)".
PHOTO_CREDIT_PAREN_RE = re.compile(
    r"\(\s*(?:[A-Z]{2,}\s+)?(?:Photo(?:graph)?s?|Image)(?:\s+credit\s+should\s+read|\s+by\b|\s*:|\s*/)"
    r"[^()\n]{0,160}\)",
    re.IGNORECASE,
)
# Iki 8 vardų / agentūrų žodžių prieš "Getty Images", atskirtų tarpais, "/" ar brūkšniais.
# Possessive kvantoriai (*+) neleidžia skaidyti žodžių, kitaip regex labai lėtas.
GETTY_CREDIT_RE = re.compile(
    r"(?:\b(?:Photo(?:graph)?|Image|Photo\s+illustration)(?:\s+by\b|\s*:)\s*)?"
    r"(?:\b[A-Z][\w.'’-]*+[ \t]*+(?:[/—–][ \t]*+)?){0,8}"
    r"(?:\bvia[ \t]+)?Getty[ \t]+Images\b\.?"
)
AGENCY_PHOTO_CREDIT_RE = re.compile(r"(?:\|\s*)?\b(?:AP|AFP|Reuters)\s+Photo\b(?:\s*/\s*[A-Z][\w.'’-]*(?:[ \t]+[A-Z][\w.'’-]*){0,3})?")
# "Click here to read the ruling." (trumpas sakinys), "CLICK HERE FOR THE FOX NEWS APP" (eilutė didž. raidėmis)
# arba tik pats "Click Here Now", kai po jo eina tikras turinys.
CLICK_HERE_RE = re.compile(
    r"\b(?i:click\s+here)\b(?:[^.!?\n]{0,80}[.!?]|[ \t]+[A-Z0-9'’&:,-]+(?:[ \t]+[A-Z0-9'’&:,-]+)*(?=\s*\n|\s*$)|(?i:[ \t]+now)?)"
)
AD_POLICY_RE = re.compile(r"\bAd\s+(?:Policy|Up\s+Next\s+Close)\b")
# Susijusių straipsnių žymės: "READ MORE:", "SEE ALSO:" (Washington Times), "<antraštė> Read more" (Guardian).
READ_MORE_LABEL_RE = re.compile(r"\b(?:READ\s+MORE|Read\s+more|READ|Read|SEE\s+ALSO|See\s+also)\s*:|\bRead\s+more\b")
NYT_CONTINUE_RE = re.compile(r"\bContinue\s+reading\s+the\s+main\s+story\b", re.IGNORECASE)
# Washington Post reklamos vietos "AD" (atskiros eilutės) ir Fox News "More On This...".
AD_PLACEHOLDER_RE = re.compile(r"(?m)^[ \t]*AD[ \t]*$|\bAD[ \t]+AD\b")
MORE_ON_THIS_RE = re.compile(r"\bMore\s+On\s+This\s*(?:\.\.\.|…)")
# Guardian: "This article is more than 1 year old", "This article was amended on ... ."
ARTICLE_NOTICE_RE = re.compile(
    r"\bThis\s+article\s+is\s+more\s+than\s+\d+\s+(?:years?|months?)\s+old\b"
    r"|\bThis\s+article\s+was\s+(?:amended|updated|corrected)\b[^.\n]*\.?"
)
# NYT / Slate nuotraukų vietos žymė "Photo" prieš sakinį, "Photo illustration by", "Photo: Vardas/Agentūra".
PHOTO_MARKER_RE = re.compile(
    r"\bPhoto\s+illustration\s+by\b|\bPhoto:[ \t]*(?:[A-Z0-9][\w.'’-]*+[ \t]*+(?:[/—–][ \t]*+)?){0,5}"
    r"|\bPhoto\b(?=\s+[A-Z“\"])"
)
EMPTY_PARENS_RE = re.compile(r"\(\s*[,.;:|/-]*\s*\)")
# Leidinių stiliaus žymės, kurios rodo leidinį, o ne turinį:
# kreipiniai (Washington Times, NYT, WSJ rašo "Mr. Trump") ir "US" vs "U.S.".
HONORIFIC_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Messrs)\b\.?(?=\s+[A-Z])")
US_ABBREVIATION_RE = re.compile(r"(?<![A-Za-z.])US(?![A-Za-z])")
CAPTION_LINE_RE = re.compile(
    r"(?im)^\s*(?:photo|image|caption|photo credit|image credit)\s*:\s*[^\n]*"
)
CAPTION_BLOCK_RE = re.compile(
    r"\bHide\s+Caption\s+\d+\s+of\s+\d+(?:\s+Photos?)?:?\s*.*?"
    r"(?:(?<=\.)\s+(?=[A-Z])|"
    r"(?=\bHide\s+Caption\s+\d+\s+of\s+\d+(?:\s+Photos?)?:)|$)",
    re.IGNORECASE | re.DOTALL,
)
NEWSLETTER_CONFIRMATION_RE = re.compile(
    r"\b(?:Email\s+)?Sign\s+Up(?:\s+Loading)?\s+By\s+signing\s+up\s+you\s+agree\s+to\s+"
    r"receive\s+email\s+newsletters\s+or\s+alerts\s+from\b.*?"
    r"\bTerms\s+of\s+Service\s+apply\.?",
    re.IGNORECASE | re.DOTALL,
)
NEWSLETTER_PROMO_RE = re.compile(
    r"\bNEWSLETTERS?\s+(?:Playbook\s+)?Sign\s+up\s+today\s+to\s+receive\s+"
    r"the\s+#?1-rated\s+newsletter\s+in\s+politics\.?",
    re.IGNORECASE,
)
NEWSLETTER_CTA_RE = re.compile(
    r"\bSign\s+up\s+for\s+(?:the\s+)?(?:Daily\s+)?(?:Opinion\s+)?Newsletter\b",
    re.IGNORECASE,
)
DAILY_NEWSLETTER_RE = re.compile(
    r"\bSign\s+up\s+for\s+Daily\s+Newsletters(?:\s+Manage\s+Newsletters)?\b",
    re.IGNORECASE,
)
MANAGE_NEWSLETTER_RE = re.compile(r"\bManage\s+Newsletters\b", re.IGNORECASE)
VIDEO_WIDGET_RE = re.compile(
    r"\b(?:JUST\s+WATCHED|REPLAY[.,;:!?]*\s+MORE\s+VIDEOS?\s+MUST\s+WATCH)\b.*?"
    r"\b\d{1,2}:\d{2}\b",
    re.IGNORECASE | re.DOTALL,
)
VIDEO_WIDGET_MARKER_RE = re.compile(
    r"\bREPLAY[.,;:!?]*\s+MORE\s+VIDEOS?\s+MUST\s+WATCH\b",
    re.IGNORECASE,
)
APP_PROMO_RE = re.compile(
    r"\b(?:CLICK\s+(?:HERE\s+)?TO\s+(?:GET|DOWNLOAD)\s+THE"
    r"(?:\s+[A-Z0-9]+){0,3}\s+APP|"
    r"GET\s+THE\s+APP|"
    r"STAY\s+UP\s+TO\s+DATE\s+WITH\s+THE\s+FREE\s+NEWS\s+APP|"
    r"GET\s+THE\s+APP\s+WITH\s+SPECIAL\s+ALERTS\s+ON\s+BREAKING\s+NEWS\s+"
    r"AND\s+TOP\s+STORIES)\b",
    re.IGNORECASE,
)
STORY_HIGHLIGHTS_RE = re.compile(r"\bSTORY\s+HIGHLIGHTS\b", re.IGNORECASE)
CLICK_FOR_MORE_RE = re.compile(
    r"\bCLICK\s+FOR\s+MORE\s+FROM\b[^.!?\n]*(?:[.!?]|$)", re.IGNORECASE
)
COPYRIGHT_FOOTER_RE = re.compile(
    r"\bCopyright\s*[©�?]?\s*(?:19|20)\d{2}\b.{0,160}?"
    r"(?:all\s+rights\s+reserved|reprint\s+permission|CREATORS\.COM|"
    r"\b(?:LLC|Inc\.?|Ltd\.?|Corp\.?)\b(?:\.\s*Click here for reprint permission)?)\.?",
    re.IGNORECASE | re.DOTALL,
)
BYLINE_ATTRIBUTION_RE = re.compile(
    r"\b(?:writer\s+)?[A-Z][A-Za-z'-]*(?:\s+[A-Z][A-Za-z'-]*){1,3}"
    r"(?:\s+in\s+[A-Z][A-Za-z'.-]*(?:\s+[A-Z][A-Za-z'.-]*){0,3},?\s+"
    r"(?:[A-Z]{2}|N\.C\.|N\.Y\.)\s*)?\s+"
    r"contributed\s+(?:reporting\s+)?to\s+(?:this\s+)?(?:report|story)\.?",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"\w+", re.UNICODE)
PARAGRAPH_RE = re.compile(r"\r?\n+")
MIN_TEMPLATE_CHARACTERS = 60
MIN_TEMPLATE_WORDS = 8


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalized_paragraphs(text: object) -> set[str]:
    if not isinstance(text, str):
        return set()
    paragraphs = set()
    for paragraph in PARAGRAPH_RE.split(text):
        normalized = normalize_space(paragraph).casefold()
        if (
            len(normalized) >= MIN_TEMPLATE_CHARACTERS
            and len(WORD_RE.findall(normalized)) >= MIN_TEMPLATE_WORDS
        ):
            paragraphs.add(normalized)
    return paragraphs


def find_repeated_templates(texts: list[str], threshold: int) -> dict[str, int]:
    paragraph_counts: Counter[str] = Counter()
    for text in texts:
        paragraph_counts.update(normalized_paragraphs(text))
    return {
        paragraph: count
        for paragraph, count in paragraph_counts.items()
        if count >= threshold
    }


def remove_repeated_templates(text: object, templates: set[str]) -> tuple[str, int]:
    if not isinstance(text, str) or not templates:
        return (text if isinstance(text, str) else "", 0)
    paragraphs = PARAGRAPH_RE.split(text)
    retained = []
    removed = 0
    for paragraph in paragraphs:
        if normalize_space(paragraph).casefold() in templates:
            removed += 1
        else:
            retained.append(paragraph)
    return "\n\n".join(retained), removed


def normalized_url(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    parsed = urlsplit(value.strip())
    if not parsed.netloc:
        return normalize_space(value).casefold().rstrip("/")
    netloc = parsed.netloc.casefold()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.casefold(), netloc, path, "", ""))


def compile_phrases(values: list[str], trusted: list[str] | None = None) -> list[re.Pattern]:
    """trusted - rankiniu būdu patikrinti pavadinimai (pvz. "Vox"), kuriems trumpų žodžių filtras netaikomas."""
    normalized_values = {normalize_space(value) for value in values if normalize_space(value)}
    normalized_values = {
        value
        for value in normalized_values
        if not (
            len(WORD_RE.findall(value)) == 1
            and len(value) < 4
            and not value.isupper()
        )
    }
    normalized_values |= {normalize_space(value) for value in trusted or [] if normalize_space(value)}
    alternatives = "|".join(
        re.escape(value) for value in sorted(normalized_values, key=len, reverse=True)
    )
    if not alternatives:
        return []
    return [re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)]


def remove_patterns(text: str, patterns: list[re.Pattern]) -> str:
    for pattern in patterns:
        text = pattern.sub(" ", text)
    return text


def clean_with_patterns(
    text: object, source_patterns: list[re.Pattern], author_patterns: list[re.Pattern]
) -> str:
    if not isinstance(text, str):
        return ""
    text = CAPTION_BLOCK_RE.sub(" ", text)
    text = NEWSLETTER_CONFIRMATION_RE.sub(" ", text)
    text = NEWSLETTER_PROMO_RE.sub(" ", text)
    text = NEWSLETTER_CTA_RE.sub(" ", text)
    text = DAILY_NEWSLETTER_RE.sub(" ", text)
    text = MANAGE_NEWSLETTER_RE.sub(" ", text)
    text = VIDEO_WIDGET_RE.sub(" ", text)
    text = VIDEO_WIDGET_MARKER_RE.sub(" ", text)
    text = APP_PROMO_RE.sub(" ", text)
    text = STORY_HIGHLIGHTS_RE.sub(" ", text)
    text = CLICK_FOR_MORE_RE.sub(" ", text)
    text = COPYRIGHT_FOOTER_RE.sub(" ", text)
    text = BYLINE_ATTRIBUTION_RE.sub(" ", text)
    text = STORY_CONTINUED_RE.sub(" ", text)
    text = INLINE_RELATED_RE.sub(" ", text)
    text = PHOTO_CREDIT_PAREN_RE.sub(" ", text)
    text = GETTY_CREDIT_RE.sub(" ", text)
    text = AGENCY_PHOTO_CREDIT_RE.sub(" ", text)
    text = CLICK_HERE_RE.sub(" ", text)
    text = AD_POLICY_RE.sub(" ", text)
    text = READ_MORE_LABEL_RE.sub(" ", text)
    text = NYT_CONTINUE_RE.sub(" ", text)
    text = AD_PLACEHOLDER_RE.sub(" ", text)
    text = MORE_ON_THIS_RE.sub(" ", text)
    text = ARTICLE_NOTICE_RE.sub(" ", text)
    text = HONORIFIC_RE.sub("", text)
    text = US_ABBREVIATION_RE.sub("U.S.", text)
    text = PIC_TWITTER_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)
    text = CAPTION_LINE_RE.sub(" ", text)
    text = PHOTO_MARKER_RE.sub(" ", text)
    text = AD_LABEL_RE.sub(" ", text)
    text = SECTION_LABEL_RE.sub(" ", text)
    text = remove_patterns(text, source_patterns)
    text = remove_patterns(text, author_patterns)
    text = NEWSLETTER_CONFIRMATION_RE.sub(" ", text)
    text = NEWSLETTER_PROMO_RE.sub(" ", text)
    text = NEWSLETTER_CTA_RE.sub(" ", text)
    text = DAILY_NEWSLETTER_RE.sub(" ", text)
    text = MANAGE_NEWSLETTER_RE.sub(" ", text)
    text = VIDEO_WIDGET_RE.sub(" ", text)
    text = VIDEO_WIDGET_MARKER_RE.sub(" ", text)
    text = APP_PROMO_RE.sub(" ", text)
    text = STORY_HIGHLIGHTS_RE.sub(" ", text)
    text = CLICK_FOR_MORE_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)[,.;:!?]+(?=\s|$)", " ", text)
    text = VIDEO_WIDGET_RE.sub(" ", text)
    text = VIDEO_WIDGET_MARKER_RE.sub(" ", text)
    text = APP_PROMO_RE.sub(" ", text)
    text = NEWSLETTER_CONFIRMATION_RE.sub(" ", text)
    text = NEWSLETTER_PROMO_RE.sub(" ", text)
    text = NEWSLETTER_CTA_RE.sub(" ", text)
    text = DAILY_NEWSLETTER_RE.sub(" ", text)
    text = MANAGE_NEWSLETTER_RE.sub(" ", text)
    text = STORY_HIGHLIGHTS_RE.sub(" ", text)
    text = CLICK_FOR_MORE_RE.sub(" ", text)
    text = re.sub(r"(?<!\w)[,.;:!?]+(?=\s|$)", " ", text)
    text = EMPTY_PARENS_RE.sub(" ", text)
    return normalize_space(text)


def clean_text(text: object, sources: list[str], authors: list[str]) -> str:
    return clean_with_patterns(text, compile_phrases(sources), compile_phrases(authors))


def parse_author_names(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    return [name.strip() for name in re.split(r"[,;]", value) if name.strip()]


def source_names(source: object) -> list[str]:
    if not isinstance(source, str):
        return []
    variants = [source.strip(), re.split(r"\s+-\s+", source, maxsplit=1)[0].strip()]
    return variants


def compile_source_patterns(source: object, aliases: list[str]) -> list[re.Pattern]:
    return compile_phrases(source_names(source), trusted=aliases)


def read_aliases(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    aliases = pd.read_csv(path)
    if "name" not in aliases:
        raise ValueError(f"Publication aliases file must have a 'name' column: {path}")
    return aliases["name"].dropna().astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove non-content cues and duplicates.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/articles.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--aliases", type=Path, default=Path("data/publication_aliases.csv"))
    parser.add_argument("--template-threshold", type=int, default=20)
    parser.add_argument("--review-samples", type=int, default=10)
    args = parser.parse_args()

    articles = pd.read_csv(args.input, keep_default_na=False)
    required = {"ID", "source", "authors", "url", "content_original", "bias"}
    missing = required - set(articles.columns)
    if missing:
        raise ValueError(f"Input dataset is missing columns: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original = articles["content_original"].astype(str)
    template_counts = find_repeated_templates(original.tolist(), args.template_threshold)
    template_texts = set(template_counts)
    template_report = pd.DataFrame(
        [
            {"normalized_paragraph": paragraph, "article_count": count}
            for paragraph, count in sorted(
                template_counts.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        columns=["normalized_paragraph", "article_count"],
    )
    template_report.to_csv(args.output_dir / "repeated_templates.csv", index=False)

    remaining = articles.copy()
    template_results = [
        remove_repeated_templates(text, template_texts) for text in original
    ]
    remaining["content_without_templates"] = [text for text, _ in template_results]
    template_segments_removed = sum(count for _, count in template_results)
    articles_with_templates = sum(count > 0 for _, count in template_results)
    aliases = read_aliases(args.aliases)
    source_patterns = {
        source: compile_source_patterns(source, aliases)
        for source in remaining["source"].unique()
    }
    author_patterns = {
        authors: compile_phrases(parse_author_names(authors))
        for authors in remaining["authors"].unique()
    }
    remaining["content_clean"] = [
        clean_with_patterns(
            text, source_patterns[source], author_patterns[authors]
        )
        for text, source, authors in zip(
            remaining["content_without_templates"],
            remaining["source"],
            remaining["authors"],
        )
    ]
    empty_mask = remaining["content_clean"].str.len().eq(0)
    removed_empty = int(empty_mask.sum())
    remaining = remaining.loc[~empty_mask].copy()

    before_dedup = len(remaining)
    remaining["_normalized_text"] = remaining["content_clean"].map(normalize_space).str.casefold()
    remaining["_normalized_url"] = remaining["url"].map(normalized_url)
    duplicate_text = remaining["_normalized_text"].duplicated(keep="first")
    removed_text_duplicates = int(duplicate_text.sum())
    remaining = remaining.loc[~duplicate_text].copy()
    duplicate_url = remaining["_normalized_url"].ne("") & remaining["_normalized_url"].duplicated(
        keep="first"
    )
    removed_url_duplicates = int(duplicate_url.sum())
    remaining = remaining.loc[~duplicate_url].copy()

    sample_columns = ["ID", "source", "bias_text", "content_original", "content_clean"]
    examples = articles.merge(
        remaining[["ID", "content_clean"]], on="ID", how="left", suffixes=("", "_cleaned")
    )
    examples["content_clean"] = examples["content_clean"].fillna("")
    examples = examples.loc[
        examples["content_original"].astype(str).map(normalize_space)
        != examples["content_clean"].map(normalize_space)
    ].head(args.review_samples)
    examples[[column for column in sample_columns if column in examples]].to_csv(
        args.output_dir / "cleaning_examples.csv", index=False
    )

    remaining.drop(
        columns=["_normalized_text", "_normalized_url", "content_without_templates"],
        inplace=True,
    )
    remaining.to_csv(args.output_dir / "articles_clean.csv", index=False)
    summary_rows = [
        {"stage": "input", "articles": len(articles)},
        {"stage": "repeated_template_paragraphs_detected", "articles": len(template_texts)},
        {"stage": "repeated_template_segments_removed", "articles": template_segments_removed},
        {"stage": "articles_with_template_segments", "articles": articles_with_templates},
        {"stage": "empty_after_cleaning_removed", "articles": removed_empty},
        {"stage": "duplicate_text_removed", "articles": removed_text_duplicates},
        {"stage": "duplicate_url_removed", "articles": removed_url_duplicates},
        {"stage": "cleaned_output", "articles": len(remaining)},
        {"stage": "deduplication_input", "articles": before_dedup},
    ]
    for stage, frame in (("input", articles), ("cleaned_output", remaining)):
        for label, count in frame["bias"].value_counts().sort_index().items():
            summary_rows.append(
                {"stage": f"{stage}_label_{int(label)}", "articles": int(count)}
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "cleaning_summary.csv", index=False)

    for split_type in ("random", "media"):
        split_path = args.output_dir / f"splits_{split_type}.csv"
        if not split_path.exists():
            continue
        split_df = pd.read_csv(split_path, dtype={"ID": str})
        clean_splits = split_df.merge(remaining[["ID", "bias"]], on="ID", how="inner")
        clean_splits.to_csv(
            args.output_dir / f"splits_clean_{split_type}.csv", index=False
        )

    print(
        f"Cleaned {len(articles):,} articles to {len(remaining):,}; "
        f"removed {len(articles) - len(remaining):,} rows."
    )


if __name__ == "__main__":
    main()
