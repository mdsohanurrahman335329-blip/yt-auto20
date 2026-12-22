"""Free public source discovery (OpenAlex, Crossref scholarly records + Wikipedia context) for evidence-backed documentary plans."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    import requests
except Exception:  # pragma: no cover - exercised by dependency failure in production
    requests = None  # type: ignore

logger = logging.getLogger("yt_auto20.research")

OPENALEX_API = "https://api.openalex.org/works"
CROSSREF_API = "https://api.crossref.org/works"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
MAX_WIKIPEDIA_SOURCES = 3
USER_AGENT = "yt-auto20-documentary-research/1.0 (public metadata lookup)"
_QUERY_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "how", "why", "what", "when", "where",
    "is", "are", "was", "were", "does", "do", "did", "by", "from", "at", "as", "its", "it", "this", "that",
}


def _query_variants(topic: str) -> List[str]:
    """Full topic first, then progressively shorter keyword-only searches."""
    words = [w for w in re.findall(r"[A-Za-z0-9']+", topic) if w.lower() not in _QUERY_STOPWORDS]
    variants = [topic]
    for n in (6, 4, 3):
        candidate = " ".join(words[:n])
        if len(words) >= 2 and candidate and candidate not in variants:
            variants.append(candidate)
    return variants


class ResearchError(RuntimeError):
    """Raised when a topic cannot meet the configured evidence threshold."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _plain_text(value: Any) -> str:
    raw = html.unescape(str(value or ""))
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        raw = " ".join(parser.parts)
    except Exception:
        raw = re.sub(r"<[^>]+>", " ", raw)
    return " ".join(raw.split())


def _normalize_doi(value: Any) -> str:
    doi = str(value or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    return doi.lower().strip()


def _abstract_from_inverted_index(index: Any) -> str:
    if not isinstance(index, dict):
        return ""
    words: Dict[int, str] = {}
    for word, positions in index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            try:
                pos = int(position)
            except (TypeError, ValueError):
                continue
            if pos >= 0:
                words.setdefault(pos, str(word))
    return " ".join(words[pos] for pos in sorted(words))


def _first_text(value: Any) -> str:
    if isinstance(value, list):
        return _plain_text(value[0]) if value else ""
    return _plain_text(value)


def _year_from_crossref(item: Dict[str, Any]) -> Optional[int]:
    for field in ("published-print", "published-online", "published", "created"):
        parts = ((item.get(field) or {}).get("date-parts") or [])
        if parts and parts[0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                pass
    return None


def _source_id(doi: str, fallback: str) -> str:
    key = doi or fallback
    return "SRC-" + hashlib.sha256(key.lower().encode("utf-8")).hexdigest()[:12]


def _is_usable_scholarly_abstract(source: Dict[str, Any]) -> bool:
    return (
        str(source.get("abstract_type") or "").strip().lower() == "scholarly_abstract"
        and len(str(source.get("abstract") or "").strip()) >= 120
    )


class ResearchClient:
    """Build an auditable source packet from public Crossref and OpenAlex APIs.

    This component discovers scholarly records; it does not certify that a source
    is correct, peer reviewed, independent, or authoritative for every claim.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        root = config or {}
        self.config = root.get("research") if isinstance(root.get("research"), dict) else {}
        self.timeout = max(5, min(45, int(self.config.get("timeout_seconds") or 20)))
        self.max_results = max(2, min(12, int(self.config.get("max_sources") or 8)))
        self.min_sources = max(2, min(8, int(self.config.get("minimum_sources") or 3)))
        self.min_abstracts = max(1, min(self.min_sources, int(self.config.get("minimum_abstract_sources") or 2)))
        self.max_abstract_chars = max(300, min(1800, int(self.config.get("max_abstract_chars") or 1000)))
        self.wikipedia_enabled = bool(self.config.get("wikipedia_enabled", True))
        self.session = requests.Session() if requests is not None else None
        if self.session is not None:
            self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def _get_json(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if self.session is None:
            raise ResearchError("requests package is unavailable")
        response = None
        for attempt in range(3):
            response = self.session.get(endpoint, params=params, timeout=self.timeout)
            if response.status_code != 429:
                response.raise_for_status()
                break
            if attempt == 2:
                response.raise_for_status()
            retry_after = (response.headers or {}).get("Retry-After")
            delay = min(0.5 * (2 ** attempt), 2.0)
            if retry_after:
                try:
                    retry_seconds = float(retry_after)
                    if math.isfinite(retry_seconds):
                        delay = max(0.0, retry_seconds)
                except (TypeError, ValueError):
                    try:
                        retry_at = parsedate_to_datetime(str(retry_after))
                        if retry_at.tzinfo is None:
                            retry_at = retry_at.replace(tzinfo=timezone.utc)
                        delay = max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass
            time.sleep(min(delay, 5.0))
        if response is None:  # pragma: no cover - loop always performs at least one request
            raise ResearchError("Research API request did not execute")
        data = response.json()
        if not isinstance(data, dict):
            raise ResearchError("Research API returned a non-object JSON response")
        return data

    def _openalex_records(self, topic: str) -> List[Dict[str, Any]]:
        data = self._get_json(
            OPENALEX_API,
            {
                "search": topic,
                "per_page": self.max_results,
                "select": "id,doi,title,publication_year,authorships,primary_location,biblio,abstract_inverted_index,type",
            },
        )
        records: List[Dict[str, Any]] = []
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            doi = _normalize_doi(item.get("doi"))
            url = str(item.get("doi") or item.get("id") or "").strip()
            if doi:
                url = "https://doi.org/" + doi
            if not url.startswith("https://"):
                continue
            authors = []
            for author in item.get("authorships") or []:
                name = ((author.get("author") or {}).get("display_name") or "") if isinstance(author, dict) else ""
                if name:
                    authors.append(_plain_text(name))
            location = item.get("primary_location") or {}
            source = location.get("source") or {}
            abstract = _plain_text(_abstract_from_inverted_index(item.get("abstract_inverted_index")))
            records.append(
                {
                    "doi": doi,
                    "title": _plain_text(item.get("title")),
                    "url": url,
                    "year": item.get("publication_year"),
                    "authors": authors[:8],
                    "venue": _plain_text(source.get("display_name")),
                    "abstract": abstract[: self.max_abstract_chars],
                    "record_provider": "OpenAlex",
                    "provider_record_url": str(item.get("id") or ""),
                    "work_type": _plain_text(item.get("type")),
                    "abstract_type": "scholarly_abstract" if len(abstract) >= 120 else "none",
                    "source_type": "scholarly_work",
                }
            )
        return records

    def _crossref_records(self, topic: str) -> List[Dict[str, Any]]:
        data = self._get_json(
            CROSSREF_API,
            {
                "query.bibliographic": topic,
                "rows": self.max_results,
                "select": "DOI,title,author,published,published-print,published-online,created,container-title,URL,abstract,type",
            },
        )
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        records: List[Dict[str, Any]] = []
        for item in message.get("items") or []:
            if not isinstance(item, dict):
                continue
            doi = _normalize_doi(item.get("DOI"))
            url = str(item.get("URL") or ("https://doi.org/" + doi if doi else "")).strip()
            if not url.startswith("https://"):
                continue
            authors = []
            for author in item.get("author") or []:
                if isinstance(author, dict):
                    name = " ".join(x for x in (author.get("given"), author.get("family")) if x)
                    if name:
                        authors.append(_plain_text(name))
            records.append(
                {
                    "doi": doi,
                    "title": _first_text(item.get("title")),
                    "url": url,
                    "year": _year_from_crossref(item),
                    "authors": authors[:8],
                    "venue": _first_text(item.get("container-title")),
                    "abstract": _plain_text(item.get("abstract"))[: self.max_abstract_chars],
                    "record_provider": "Crossref",
                    "provider_record_url": url,
                    "work_type": _plain_text(item.get("type")),
                    "abstract_type": "scholarly_abstract" if len(_plain_text(item.get("abstract"))) >= 120 else "none",
                    "source_type": "scholarly_work",
                }
            )
        return records

    def _wikipedia_records(self, topic: str) -> List[Dict[str, Any]]:
        """Encyclopedia lead sections: narrative context for the writer, never counted as scholarly abstracts."""
        data = self._get_json(
            WIKIPEDIA_API,
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "generator": "search",
                "gsrsearch": topic,
                "gsrlimit": MAX_WIKIPEDIA_SOURCES + 1,
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": "max",
                "exchars": self.max_abstract_chars,
                "inprop": "url",
                "redirects": 1,
            },
        )
        query = data.get("query") if isinstance(data.get("query"), dict) else {}
        pages = query.get("pages") if isinstance(query.get("pages"), list) else []
        pages = [p for p in pages if isinstance(p, dict)]
        pages.sort(key=lambda p: int(p.get("index") or 999))
        records: List[Dict[str, Any]] = []
        for page in pages:
            title = _plain_text(page.get("title"))
            url = str(page.get("fullurl") or "").strip()
            extract = _plain_text(page.get("extract"))
            if not title or not url.startswith("https://") or len(extract) < 120:
                continue
            records.append(
                {
                    "doi": "",
                    "title": title + " (Wikipedia)",
                    "url": url,
                    "year": None,
                    "authors": [],
                    "venue": "Wikipedia, the free encyclopedia (CC BY-SA)",
                    "abstract": extract[: self.max_abstract_chars],
                    "record_provider": "Wikipedia",
                    "provider_record_url": url,
                    "work_type": "encyclopedia-article",
                    "abstract_type": "encyclopedic_extract",
                    "source_type": "encyclopedia_article",
                }
            )
            if len(records) >= MAX_WIKIPEDIA_SOURCES:
                break
        return records

    @staticmethod
    def _merge_records(records: Iterable[Dict[str, Any]], max_sources: int) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for record in records:
            doi = _normalize_doi(record.get("doi"))
            url = str(record.get("url") or "").strip()
            identity = "doi:" + doi if doi else "url:" + url.lower()
            if identity.endswith(":"):
                continue
            current = merged.get(identity)
            if current is None:
                current = dict(record)
                current["record_providers"] = [str(record.get("record_provider") or "")]
                merged[identity] = current
            else:
                current["record_providers"] = sorted(set(current.get("record_providers", [])) | {str(record.get("record_provider") or "")})
                for key in ("title", "url", "year", "authors", "venue", "abstract", "provider_record_url", "work_type"):
                    if not current.get(key) and record.get(key):
                        current[key] = record[key]
                if record.get("abstract") and len(str(record["abstract"])) > len(str(current.get("abstract") or "")):
                    current["abstract"] = record["abstract"]
        output: List[Dict[str, Any]] = []
        for item in merged.values():
            item["source_id"] = _source_id(str(item.get("doi") or ""), str(item.get("provider_record_url") or item.get("url") or ""))
            item["record_providers"] = [p for p in item.get("record_providers", []) if p]
            has_text = len(str(item.get("abstract") or "").strip()) >= 120
            if any(provider in {"OpenAlex", "Crossref"} for provider in item["record_providers"]):
                item["abstract_type"] = "scholarly_abstract" if has_text else "none"
                item["source_type"] = "scholarly_work"
            elif item["record_providers"] == ["Wikipedia"]:
                item["abstract_type"] = "encyclopedic_extract" if has_text else "none"
                item["source_type"] = "encyclopedia_article"
            else:
                item["abstract_type"] = "none"
                item["source_type"] = "scholarly_work"
            item.pop("record_provider", None)
            output.append(item)
        output.sort(key=lambda x: (bool(x.get("abstract")), int(x.get("year") or 0)), reverse=True)
        encyclopedic = [x for x in output if x.get("source_type") == "encyclopedia_article"][:MAX_WIKIPEDIA_SOURCES]
        scholarly = [x for x in output if x.get("source_type") != "encyclopedia_article"]
        room = max(1, max_sources - len(encyclopedic))
        return scholarly[:room] + encyclopedic

    def build_packet(self, topic: str) -> Dict[str, Any]:
        clean_topic = " ".join(str(topic or "").split()).strip()
        if len(clean_topic) < 4:
            raise ResearchError("Topic is too short for source research")
        failures: List[str] = []
        records: List[Dict[str, Any]] = []
        sources: List[Dict[str, Any]] = []
        abstract_count = 0
        for query in _query_variants(clean_topic):
            providers_to_query = [("OpenAlex", self._openalex_records), ("Crossref", self._crossref_records)]
            if self.wikipedia_enabled:
                providers_to_query.append(("Wikipedia", self._wikipedia_records))
            for label, fn in providers_to_query:
                try:
                    records.extend(fn(query))
                except Exception as exc:
                    failures.append(f"{label}[{query}]: {type(exc).__name__}: {str(exc)[:180]}")
                    logger.warning("%s research search failed for %r: %s", label, query, exc)
            sources = self._merge_records(records, max_sources=self.max_results)
            abstract_count = sum(1 for item in sources if _is_usable_scholarly_abstract(item))
            if validate_research_packet({"sources": sources}, self.min_sources, self.min_abstracts).get("ok"):
                break
            logger.info(
                "Research query %r gave %d sources / %d abstracts; trying a broader variant",
                query, len(sources), abstract_count,
            )
        packet: Dict[str, Any] = {
            "schema_version": 1,
            "topic": clean_topic,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "providers": ["OpenAlex", "Crossref"] + (["Wikipedia"] if self.wikipedia_enabled else []),
            "sources": sources,
            "source_count": len(sources),
            "usable_abstract_count": abstract_count,
            "provider_errors": failures,
            "status": "ready",
        }
        validation = validate_research_packet(packet, self.min_sources, self.min_abstracts)
        packet["validation"] = validation
        if not validation["ok"]:
            packet["status"] = "blocked"
            raise ResearchError("Insufficient research evidence: " + "; ".join(validation["errors"]))
        return packet

    @staticmethod
    def save_packet(packet: Dict[str, Any], output_path: str | Path) -> str:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return str(target)


def validate_research_packet(
    packet: Any,
    minimum_sources: int = 3,
    minimum_abstract_sources: int = 2,
) -> Dict[str, Any]:
    errors: List[str] = []
    sources = packet.get("sources") if isinstance(packet, dict) else None
    sources = [s for s in sources if isinstance(s, dict)] if isinstance(sources, list) else []
    usable: Dict[str, Dict[str, Any]] = {}
    abstract_ids = set()
    for source in sources:
        sid = str(source.get("source_id") or "").strip()
        url = str(source.get("url") or "").strip()
        title = str(source.get("title") or "").strip()
        doi = _normalize_doi(source.get("doi"))
        if not sid or not url.startswith("https://") or not title:
            continue
        identity = "doi:" + doi if doi else "url:" + url.lower()
        usable[identity] = source
        if _is_usable_scholarly_abstract(source):
            abstract_ids.add(identity)
    if len(usable) < max(1, int(minimum_sources)):
        errors.append(f"requires at least {minimum_sources} distinct valid source records; found {len(usable)}")
    if len(abstract_ids) < max(1, int(minimum_abstract_sources)):
        errors.append(f"requires at least {minimum_abstract_sources} usable source abstracts; found {len(abstract_ids)}")
    return {"ok": not errors, "errors": errors, "distinct_source_count": len(usable), "abstract_source_count": len(abstract_ids)}


def validate_cited_plan(plan: Any, packet: Any, minimum_sources_per_claim: int = 2) -> Dict[str, Any]:
    errors: List[str] = []
    if not isinstance(plan, dict):
        return {"ok": False, "errors": ["plan must be a JSON object"]}
    packet_sources = packet.get("sources") if isinstance(packet, dict) else None
    valid_ids = {
        str(source.get("source_id"))
        for source in (packet_sources or [])
        if isinstance(source, dict) and source.get("source_id")
    }
    claims = plan.get("claims") if isinstance(plan.get("claims"), list) else []
    scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    if len(claims) < 3:
        errors.append("plan must contain at least three explicit factual claims")
    claim_ids: set[str] = set()
    for index, claim in enumerate(claims, 1):
        if not isinstance(claim, dict):
            errors.append(f"claim {index} is not an object")
            continue
        cid = str(claim.get("claim_id") or "").strip()
        text = " ".join(str(claim.get("text") or "").split())
        refs = {str(x).strip() for x in (claim.get("source_ids") or []) if str(x).strip()}
        if not cid or cid in claim_ids:
            errors.append(f"claim {index} has missing or duplicate claim_id")
        claim_ids.add(cid)
        if len(text) < 20:
            errors.append(f"claim {cid or index} has no usable text")
        if len(refs) < minimum_sources_per_claim:
            errors.append(f"claim {cid or index} needs at least {minimum_sources_per_claim} source IDs")
        if not refs.issubset(valid_ids):
            errors.append(f"claim {cid or index} references an unknown source ID")
    if len(scenes) < 8:
        errors.append("plan must contain at least eight scenes")
    stage_words = {"hook", "context", "mechanism", "evidence", "turning_point", "consequences", "payoff"}
    seen_stages: set[str] = set()
    stage_positions: Dict[str, int] = {}
    total_scene_seconds = 0.0
    seen_long_sentences: Dict[str, tuple[int, int]] = {}
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            errors.append(f"scene {index} is not an object")
            continue
        narration = " ".join(str(scene.get("narration") or "").split())
        refs = {str(x).strip() for x in (scene.get("claim_ids") or []) if str(x).strip()}
        stage = re.sub(r"[^a-z0-9_]+", "_", str(scene.get("stage") or "").lower()).strip("_")
        if not narration:
            errors.append(f"scene {index} has no narration")
        try:
            scene_duration = float(scene.get("duration_seconds") or 0)
        except (TypeError, ValueError):
            scene_duration = 0.0
        if not math.isfinite(scene_duration) or not 8.0 <= scene_duration <= 60.0:
            errors.append(f"scene {index} duration must be between 8 and 60 seconds")
        else:
            total_scene_seconds += scene_duration
        for sentence_index, sentence in enumerate(re.split(r"(?<=[.!?])\s+", narration), 1):
            normalized_sentence = " ".join(re.findall(r"[a-z0-9']+", sentence.lower()))
            if len(normalized_sentence.split()) >= 12:
                previous = seen_long_sentences.get(normalized_sentence)
                if previous:
                    errors.append(
                        f"scene {index} repeats a full narration sentence from scene {previous[0]}"
                    )
                else:
                    seen_long_sentences[normalized_sentence] = (index, sentence_index)
        if not refs or not refs.issubset(claim_ids):
            errors.append(f"scene {index} must reference known claim IDs")
        if str(scene.get("visual_mode") or "").lower() not in {"broll", "graphic"}:
            errors.append(f"scene {index} visual_mode must be broll or graphic")
        if not str(scene.get("visual_brief") or "").strip():
            errors.append(f"scene {index} has no scene-specific visual brief")
        if str(scene.get("visual_mode") or "").lower() == "broll" and not str(scene.get("footage_query") or "").strip():
            errors.append(f"B-roll scene {index} has no targeted footage query")
        for point in scene.get("math_points") or []:
            if not isinstance(point, dict) or str(point.get("source_claim_id") or "") not in claim_ids:
                errors.append(f"scene {index} contains an unaudited chart data point")
                continue
            try:
                if not math.isfinite(float(point.get("value"))):
                    errors.append(f"scene {index} contains a non-finite chart value")
            except (TypeError, ValueError):
                errors.append(f"scene {index} contains a non-numeric chart value")
        if stage:
            seen_stages.add(stage)
            stage_positions.setdefault(stage, index)
        if index == 1:
            try:
                hook_duration = float(scene.get("hook_duration_seconds") or 0)
            except (TypeError, ValueError):
                hook_duration = 0
            first_words = len(str(plan.get("hook") or "").split())
            if not 5.0 <= hook_duration <= 15.0:
                errors.append("opening hook must be explicitly timed between 5 and 15 seconds")
            if first_words > 35:
                errors.append("opening scene narration exceeds 35 words in the hook segment")
            if stage != "hook":
                errors.append("first scene must be the hook stage")
            opening = " ".join(narration.lower().split())
            intro_patterns = (
                r"^(?:welcome|hello|hi)\b",
                r"^(?:in this video|in this documentary|today we (?:will|are going to)|before we begin)\b",
                r"^(?:please )?subscribe\b",
            )
            if any(re.search(pattern, opening) for pattern in intro_patterns):
                errors.append("opening hook starts with intro fluff instead of the documentary subject")
    missing_stages = sorted(stage_words - seen_stages)
    if missing_stages:
        errors.append("story plan is missing required narrative stages: " + ", ".join(missing_stages))
    ordered_stages = ("hook", "context", "mechanism", "evidence", "turning_point", "consequences", "payoff")
    for previous, current in zip(ordered_stages, ordered_stages[1:]):
        if previous in stage_positions and current in stage_positions and stage_positions[previous] >= stage_positions[current]:
            errors.append(f"narrative stage '{current}' must follow '{previous}'")
    if scenes and isinstance(scenes[-1], dict):
        final_stage = re.sub(r"[^a-z0-9_]+", "_", str(scenes[-1].get("stage") or "").lower()).strip("_")
        if final_stage != "payoff":
            errors.append("final scene must be the payoff that resolves the opening question")
    if not 480.0 <= total_scene_seconds <= 720.0:
        errors.append(f"planned narration duration must total 480-720 seconds; found {total_scene_seconds:.1f}")

    hook = " ".join(str(plan.get("hook") or "").split())
    if not hook:
        errors.append("plan is missing its explicit hook")
    elif scenes and isinstance(scenes[0], dict):
        hook_tokens = re.findall(r"[a-z0-9']+", hook.lower())
        opening_tokens = re.findall(r"[a-z0-9']+", str(scenes[0].get("narration") or "").lower())
        if not hook_tokens or opening_tokens[:len(hook_tokens)] != hook_tokens:
            errors.append("explicit hook must be spoken verbatim at the start of scene 1")
        curiosity_pattern = r"\?|\b(?:why|what|how|where|when|unseen|mystery|mysterious|unknown|hidden|missing|unexplained|unexpected|surprising|surprise|anomaly|anomalous|puzzle|puzzling|paradox|strange|startling|impossible|vanished|secret)\b"
        if not re.search(curiosity_pattern, hook.lower()):
            errors.append("opening hook lacks a question or an explicit curiosity/mystery signal")
    return {"ok": not errors, "errors": errors, "claim_count": len(claims), "scene_count": len(scenes)}