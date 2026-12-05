import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.clean_data import (
    clean_text,
    compile_source_patterns,
    find_repeated_templates,
    normalized_url,
    remove_patterns,
    remove_repeated_templates,
    source_names,
)
from scripts.prepare_data import (
    grouped_memberships,
    load_split_ids,
    publisher_domain,
    publisher_overlap,
)


class CleaningTests(unittest.TestCase):
    def test_removes_paragraphs_repeated_across_articles(self):
        template = "Sign up for our newsletter to receive the latest updates and news every morning."
        texts = [f"{template}\n\nUnique article body number {index}." for index in range(20)]
        templates = find_repeated_templates(texts, threshold=20)
        cleaned, removed = remove_repeated_templates(texts[0], set(templates))
        self.assertIn(template.casefold(), templates)
        self.assertEqual(removed, 1)
        self.assertIn("Unique article body number 0.", cleaned)
        self.assertNotIn(template, cleaned)

    def test_removes_requested_noise_and_metadata_names(self):
        text = (
            "OPINION: By Alex Writer at New York Times. Contact me@example.com "
            "@alex@second_user https://example.com/pic pic.twitter.com/abc ADVERTISEMENT "
            "\nPhoto: A person stands outside."
        )
        cleaned = clean_text(
            text,
            ["New York Times - News", "New York Times"],
            ["Alex Writer"],
        )
        self.assertEqual(cleaned, "By at Contact")

    def test_removes_urls_adjacent_to_article_text(self):
        cleaned = clean_text("Announcementhttps://t.co/example and www.example.com/path.", [], [])
        self.assertEqual(cleaned, "Announcement and")

    def test_removes_newsletter_ctas_and_photo_caption_blocks(self):
        text = (
            "The report continued. Sign up for Daily Newsletters Manage Newsletters "
            "Hide Caption 1 of 2 Photos: A person stands outside. Hide Caption 2 of 2 "
            "A second person waves. The reporter returned to the hearing."
        )
        cleaned = clean_text(text, [], [])
        self.assertEqual(cleaned, "The report continued. The reporter returned to the hearing.")

    def test_removes_embedded_video_app_and_byline_boilerplate(self):
        text = (
            "The report continued. JUST WATCHED Video title Replay More Videos MUST WATCH "
            "Video title 01:51 The report resumed. CLICK HERE TO GET THE APP "
            "Sign up for Daily Opinion Newsletter. Chad Pergram contributed to this report."
        )
        self.assertEqual(
            clean_text(text, [], []),
            "The report continued. The report resumed.",
        )
        byline = "The event ended. Writer Beth Fouhy in Charlotte, N.C. contributed to this report."
        self.assertEqual(clean_text(byline, [], []), "The event ended.")
        replay = "The report continued. Replay More Videos MUST WATCH Clip title 01:25 The report resumed."
        self.assertEqual(clean_text(replay, [], []), "The report continued. The report resumed.")
        replay_after_normalization = "The report continued. Replay. More Videos MUST WATCH Clip title 01:25 The report resumed."
        self.assertEqual(
            clean_text(replay_after_normalization, [], []),
            "The report continued. The report resumed.",
        )
        self.assertEqual(
            clean_text("The report continued. Replay More Videos MUST WATCH The report resumed.", [], []),
            "The report continued. The report resumed.",
        )
        self.assertEqual(
            clean_text("The report ended. CLICK TO GET THE FOX NEWS APP More text.", ["Fox News"], []),
            "The report ended. More text.",
        )

    def test_removes_copyright_and_author_contribution_footer(self):
        text = (
            "The article body ends. Copyright \u00a9 2019 The Washington Times, LLC. "
            "Click here for reprint permission. Chad Pergram contributed to this report."
        )
        cleaned = clean_text(text, [], [])
        self.assertEqual(cleaned, "The article body ends.")

    def test_source_name_variants_do_not_include_generic_suffix(self):
        self.assertEqual(source_names("New York Times - News"), ["New York Times - News", "New York Times"])

    def test_source_person_name_is_removed_only_from_its_own_article(self):
        names = compile_source_patterns("Paul Ryan", ["Washington Times"])
        other_source_names = compile_source_patterns("ABC News", ["Washington Times"])
        text = "Paul Ryan spoke at the hearing."
        self.assertNotIn("Paul Ryan", remove_patterns(text, names))
        self.assertIn("Paul Ryan", remove_patterns(text, other_source_names))

    def test_url_normalization_drops_tracking_parameters(self):
        self.assertEqual(
            normalized_url("HTTPS://www.example.com/story/?utm_source=x#top"),
            "https://example.com/story",
        )

    def test_publisher_domain_normalizes_source_url_and_url_fallback(self):
        self.assertEqual(
            publisher_domain("www.nytimes.com", "https://example.com/story"),
            "nytimes.com",
        )
        self.assertEqual(publisher_domain("", "https://m.example.com/story"), "example.com")


class SplitTests(unittest.TestCase):
    def test_split_reader_excludes_centers_and_reports_them(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            split_dir = Path(temp_dir)
            for name in ("train", "valid", "test"):
                (split_dir / f"{name}.tsv").write_text("ID\tbias\n", encoding="utf-8")
            (split_dir / "train.tsv").write_text(
                "ID\tbias\nleft-id\t0\ncenter-id\t1\n", encoding="utf-8"
            )
            memberships, report = load_split_ids(
                split_dir,
                {"left-id", "center-id"},
                {"left-id"},
            )
        self.assertEqual(memberships["train"], ["left-id"])
        self.assertEqual(report["center_ids"]["train"], 1)
        self.assertEqual(report["missing_ids"]["train"], 0)

    def test_grouped_split_keeps_publishers_disjoint(self):
        articles = pd.DataFrame(
            [
                {
                    "ID": f"{publisher}-{index}",
                    "source": f"Writer {index}",
                    "publisher_domain": f"outlet{publisher}.com",
                }
                for publisher in range(12)
                for index in range(3)
            ]
        )
        memberships = grouped_memberships(articles, random_state=7)
        overlaps = publisher_overlap(articles, memberships)
        self.assertTrue(all(not sources for sources in overlaps.values()))
        self.assertEqual(set(memberships), {"train", "valid", "test"})


class DictionaryTests(unittest.TestCase):
    def test_phrase_counts_use_document_frequency_and_normalized_rates(self):
        from scripts.build_dictionary import score_candidates

        articles = pd.DataFrame(
            [
                {"bias": 0, "content_clean": "workers unions workers"},
                {"bias": 0, "content_clean": "workers rights"},
                {"bias": 1, "content_clean": "tax cuts"},
                {"bias": 1, "content_clean": "tax cuts"},
            ]
        )
        candidates = pd.DataFrame(
            [
                {"phrase": "worker", "side": "left", "topic": "labor", "_stem_phrase": "worker"},
                {"phrase": "tax cut", "side": "right", "topic": "economy", "_stem_phrase": "tax cut"},
            ]
        )
        scores = score_candidates(articles, candidates, min_frequency=2, ratio_threshold=1.5)
        self.assertEqual(scores["left_articles"].tolist(), [2, 0])
        self.assertEqual(scores["right_articles"].tolist(), [0, 2])
        self.assertTrue(scores["selected"].all())


if __name__ == "__main__":
    unittest.main()
