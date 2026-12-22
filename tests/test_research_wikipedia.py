import unittest
from unittest import mock

from src.research import ResearchClient, validate_research_packet

LONG = "In 1943 British intelligence planned an elaborate deception using a dead man with false papers. " * 3


def _scholar(i):
    return {
        "doi": f"10.1/{i}", "title": f"Paper {i}", "url": f"https://doi.org/10.1/{i}", "year": 2000 + i,
        "authors": ["A"], "venue": "J", "abstract": LONG, "record_provider": "OpenAlex",
        "provider_record_url": f"https://openalex.org/W{i}", "work_type": "article",
        "abstract_type": "scholarly_abstract", "source_type": "scholarly_work",
    }


class WikipediaResearchTests(unittest.TestCase):
    def test_wikipedia_pages_become_encyclopedic_records(self):
        client = ResearchClient({"research": {"wikipedia_enabled": True}})
        payload = {"query": {"pages": [
            {"title": "Operation Mincemeat", "fullurl": "https://en.wikipedia.org/wiki/Operation_Mincemeat", "extract": LONG, "index": 1},
            {"title": "Too short", "fullurl": "https://en.wikipedia.org/wiki/Short", "extract": "tiny", "index": 2},
            {"title": "No https", "fullurl": "http://en.wikipedia.org/wiki/X", "extract": LONG, "index": 3},
        ]}}
        with mock.patch.object(client, "_get_json", return_value=payload):
            records = client._wikipedia_records("Operation Mincemeat")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["abstract_type"], "encyclopedic_extract")
        self.assertTrue(records[0]["title"].endswith("(Wikipedia)"))

    def test_merge_keeps_wikipedia_slots_and_marks_types(self):
        wiki = {
            "doi": "", "title": "Topic (Wikipedia)", "url": "https://en.wikipedia.org/wiki/Topic", "year": None,
            "authors": [], "venue": "Wikipedia", "abstract": LONG, "record_provider": "Wikipedia",
            "provider_record_url": "https://en.wikipedia.org/wiki/Topic", "work_type": "encyclopedia-article",
        }
        merged = ResearchClient._merge_records([_scholar(i) for i in range(1, 9)] + [wiki], max_sources=5)
        self.assertEqual(len(merged), 5)
        kinds = {m["source_type"] for m in merged}
        self.assertEqual(kinds, {"scholarly_work", "encyclopedia_article"})
        wiki_item = next(m for m in merged if m["source_type"] == "encyclopedia_article")
        self.assertEqual(wiki_item["abstract_type"], "encyclopedic_extract")

    def test_wikipedia_never_satisfies_the_scholarly_abstract_minimum(self):
        wiki_sources = []
        for i in range(3):
            wiki_sources.append({
                "source_id": f"SRC-w{i}", "url": f"https://en.wikipedia.org/wiki/T{i}", "title": f"T{i} (Wikipedia)",
                "abstract": LONG, "abstract_type": "encyclopedic_extract", "source_type": "encyclopedia_article",
            })
        result = validate_research_packet({"sources": wiki_sources}, 3, 2)
        self.assertFalse(result["ok"])
        self.assertEqual(result["abstract_source_count"], 0)

    def test_provider_failure_does_not_block_other_sources(self):
        client = ResearchClient({"research": {"wikipedia_enabled": True, "minimum_sources": 2, "minimum_abstract_sources": 2}})
        with mock.patch.object(client, "_openalex_records", return_value=[_scholar(1), _scholar(2)]), \
             mock.patch.object(client, "_crossref_records", return_value=[]), \
             mock.patch.object(client, "_wikipedia_records", side_effect=RuntimeError("boom")):
            packet = client.build_packet("Operation Mincemeat history")
        self.assertEqual(packet["status"], "ready")
        self.assertTrue(any("Wikipedia" in e for e in packet["provider_errors"]))


if __name__ == "__main__":
    unittest.main()
