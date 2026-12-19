"""Multi-source stock footage & image fetcher with smart query fallback and media deduplication."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

try:
    import requests
except Exception:
    requests = None  # type: ignore

logger = logging.getLogger("yt_auto20.footage")

BROAD_FALLBACK_QUERIES: List[str] = [
    "ocean waves underwater",
    "earth landscape aerial view",
    "science laboratory research",
    "modern engineering architecture",
    "historical monument ruins",
    "wildlife nature habitat",
]


class FootageFetcher:
    """Fetches landscape images and videos across free sources without repeating used media."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = config or {}
        f_cfg = self.config.get("footage") if isinstance(self.config.get("footage"), dict) else {}
        p_cfg = self.config.get("project") if isinstance(self.config.get("project"), dict) else {}

        self.min_width = int(f_cfg.get("min_width") or 1280)
        self.min_height = int(f_cfg.get("min_height") or 720)
        self.per_source_limit = max(1, min(6, int(f_cfg.get("per_source_limit") or 2)))
        self.timeout_seconds = max(5, min(30, int(f_cfg.get("timeout_seconds") or 12)))
        self.prefer_landscape = bool(f_cfg.get("prefer_landscape", True))
        self.search_all_sources_first_match = bool(f_cfg.get("search_all_sources_first_match", False))
        self.sources: List[str] = [
            str(s).strip().lower()
            for s in (f_cfg.get("sources") or ["pixabay", "pexels", "nasa", "wikimedia", "internet_archive"])
            if str(s).strip()
        ]

        work_dir = Path(str(p_cfg.get("work_dir") or "/tmp/docu_work"))
        self.cache_dir = work_dir / "footage_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.used_urls: Set[str] = set()
        self.used_paths: Set[str] = set()
        self._query_cache: Dict[Tuple[str, str, str], List[Tuple[str, str]]] = {}
        self._failed_urls: Set[str] = set()
        self._asset_metadata: Dict[str, Dict[str, Any]] = {}

    def _remember_asset(
        self,
        provider: str,
        url: str,
        asset_id: Any,
        source_url: Any,
        license_name: str,
        license_url: str,
        license_family: str,
        creator: str = "",
        attribution: str = "",
    ) -> None:
        if not url:
            return
        self._asset_metadata[url] = {
            "provider": provider,
            "asset_id": str(asset_id or url),
            "source_url": str(source_url or ""),
            "license_name": str(license_name or ""),
            "license_url": str(license_url or ""),
            "license_family": str(license_family or "unknown").lower(),
            "creator": str(creator or ""),
            "attribution": str(attribution or ""),
        }

    @staticmethod
    def sanitize_query(query: str) -> str:
        text = re.sub(
            r"\b(3d|2\.5d|model|rotation|rotates|rotating|animation|animated|cgi|render|rendering|cross section)\b",
            " ",
            str(query or ""),
            flags=re.IGNORECASE,
        )
        text = re.sub(r"[^a-zA-Z0-9\s-]", " ", text)
        cleaned = " ".join(text.split()).strip()
        return cleaned or "documentary landscape nature"

    def _build_query_candidates(
        self,
        query: str,
        fallback_queries: Optional[List[str]] = None,
        include_broad: bool = True,
    ) -> List[str]:
        candidates: List[str] = []
        seen: Set[str] = set()

        def _add(q: str) -> None:
            sq = self.sanitize_query(q)
            key = sq.lower()
            if sq and key not in seen:
                seen.add(key)
                candidates.append(sq)

        _add(query)
        words = self.sanitize_query(query).split()
        if len(words) > 3:
            _add(" ".join(words[:3]))
            _add(" ".join(words[-3:]))

        for fb in fallback_queries or []:
            _add(str(fb))

        if include_broad:
            for bf in BROAD_FALLBACK_QUERIES[:3]:
                _add(bf)

        return candidates

    def _download_media(self, url: str, ext: str, label: str) -> Optional[str]:
        if not url or url in self.used_urls or url in self._failed_urls or requests is None:
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        safe_ext = ext if ext.startswith(".") else f".{ext}"
        out_path = self.cache_dir / f"{label}_{digest}{safe_ext}"
        if out_path.exists() and out_path.stat().st_size > 2048:
            self.used_urls.add(url)
            self.used_paths.add(str(out_path))
            return str(out_path)

        max_bytes = 35 * 1024 * 1024 if safe_ext == ".mp4" else 15 * 1024 * 1024
        try:
            resp = requests.get(
                url,
                timeout=self.timeout_seconds,
                headers={"User-Agent": "yt-auto20-documentary-bot/1.0"},
                stream=True,
            )
            if resp.status_code != 200:
                self._failed_urls.add(url)
                return None
            total_bytes = 0
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            break
            if total_bytes < 2048:
                out_path.unlink(missing_ok=True)
                self._failed_urls.add(url)
                return None
            self.used_urls.add(url)
            self.used_paths.add(str(out_path))
            return str(out_path)
        except Exception as exc:
            logger.debug("Download failed for %s (%s): %s", url, label, exc)
            out_path.unlink(missing_ok=True)
            self._failed_urls.add(url)
            return None

    def _search_pexels(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        api_key = (os.environ.get("PEXELS_API_KEY") or os.environ.get("PIXELS_API_KEY") or "").strip()
        if not api_key or requests is None:
            return []
        try:
            headers = {"Authorization": api_key}
            if media_type == "video":
                r = requests.get(
                    f"https://api.pexels.com/videos/search?query={quote(query)}&per_page={self.per_source_limit}&orientation=landscape",
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                if r.status_code != 200:
                    return []
                results: List[Tuple[str, str]] = []
                for vid in (r.json().get("videos") or []):
                    w = int(vid.get("width") or 0)
                    h = int(vid.get("height") or 0)
                    if self.prefer_landscape and w and h and w < h:
                        continue
                    files = vid.get("video_files") or []
                    best_url = ""
                    best_score = -1
                    for vf in files:
                        link = str(vf.get("link") or "")
                        vw = int(vf.get("width") or 0)
                        # Prefer HD (1280-1920px wide) to avoid huge 4K downloads in CI
                        score = vw if vw <= 1920 else 1920 - (vw - 1920)
                        if link and score > best_score:
                            best_score = score
                            best_url = link
                    if best_url:
                        self._remember_asset(
                            "pexels", best_url, vid.get("id"), vid.get("url"), "Pexels License",
                            "https://www.pexels.com/license/", "pexels",
                            creator=str(((vid.get("user") or {}).get("name") or "")),
                            attribution=str(((vid.get("user") or {}).get("url") or "")),
                        )
                        results.append((best_url, ".mp4"))
                return results
            else:
                r = requests.get(
                    f"https://api.pexels.com/v1/search?query={quote(query)}&per_page={self.per_source_limit}&orientation=landscape",
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                if r.status_code != 200:
                    return []
                results = []
                for ph in (r.json().get("photos") or []):
                    w = int(ph.get("width") or 0)
                    h = int(ph.get("height") or 0)
                    if self.prefer_landscape and w and h and w < h:
                        continue
                    src = ph.get("src") or {}
                    url = str(src.get("large2x") or src.get("large") or src.get("original") or "")
                    if url:
                        self._remember_asset(
                            "pexels", url, ph.get("id"), ph.get("url"), "Pexels License",
                            "https://www.pexels.com/license/", "pexels",
                            creator=str(ph.get("photographer") or ""),
                            attribution=str(ph.get("photographer_url") or ""),
                        )
                        results.append((url, ".jpg"))
                return results
        except Exception:
            return []

    def _search_pixabay(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        api_key = (os.environ.get("PIXABAY_API_KEY") or "").strip()
        if not api_key or requests is None:
            return []
        try:
            if media_type == "video":
                r = requests.get(
                    f"https://pixabay.com/api/videos/?key={quote(api_key)}&q={quote(query)}&per_page={self.per_source_limit}",
                    timeout=self.timeout_seconds,
                )
                if r.status_code != 200:
                    return []
                out: List[Tuple[str, str]] = []
                for hit in (r.json().get("hits") or []):
                    vids = hit.get("videos") or {}
                    for size_key in ("medium", "large", "small"):
                        info = vids.get(size_key) or {}
                        url = str(info.get("url") or "")
                        w = int(info.get("width") or 0)
                        h = int(info.get("height") or 0)
                        if url and (not self.prefer_landscape or not w or not h or w >= h):
                            self._remember_asset(
                                "pixabay", url, hit.get("id"), hit.get("pageURL"), "Pixabay Content License",
                                "https://pixabay.com/service/license-summary/", "pixabay",
                                creator=str(hit.get("user") or ""),
                            )
                            out.append((url, ".mp4"))
                            break
                return out
            else:
                r = requests.get(
                    f"https://pixabay.com/api/?key={quote(api_key)}&q={quote(query)}&image_type=photo&per_page={self.per_source_limit}",
                    timeout=self.timeout_seconds,
                )
                if r.status_code != 200:
                    return []
                out = []
                for hit in (r.json().get("hits") or []):
                    w = int(hit.get("imageWidth") or 0)
                    h = int(hit.get("imageHeight") or 0)
                    if self.prefer_landscape and w and h and w < h:
                        continue
                    url = str(hit.get("largeImageURL") or hit.get("webformatURL") or "")
                    if url:
                        self._remember_asset(
                            "pixabay", url, hit.get("id"), hit.get("pageURL"), "Pixabay Content License",
                            "https://pixabay.com/service/license-summary/", "pixabay",
                            creator=str(hit.get("user") or ""),
                        )
                        out.append((url, ".jpg"))
                return out
        except Exception:
            return []

    def _search_nasa(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        if requests is None or media_type != "image":
            return []
        try:
            r = requests.get(
                f"https://images-api.nasa.gov/search?q={quote(query)}&media_type=image",
                timeout=self.timeout_seconds,
            )
            if r.status_code != 200:
                return []
            items = (((r.json().get("collection") or {}).get("items")) or [])[: self.per_source_limit]
            out: List[Tuple[str, str]] = []
            for item in items:
                links = item.get("links") or []
                data_items = item.get("data") or []
                metadata = data_items[0] if data_items and isinstance(data_items[0], dict) else {}
                for lk in links:
                    href = str(lk.get("href") or "")
                    if href and href.lower().endswith((".jpg", ".jpeg", ".png")):
                        # NASA's API result alone does not prove a reusable license.
                        self._remember_asset(
                            "nasa", href, metadata.get("nasa_id"), metadata.get("nasa_id"),
                            str(metadata.get("license") or ""), str(metadata.get("license_url") or ""),
                            "public_domain" if "public domain" in str(metadata.get("license") or "").lower() else "unknown",
                            creator=str(metadata.get("photographer") or metadata.get("center") or ""),
                        )
                        out.append((href, ".jpg"))
                        break
            return out
        except Exception:
            return []

    def _search_wikimedia(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        if requests is None or media_type == "video":
            return []
        try:
            candidate_limit = min(50, max(20, self.per_source_limit * 5))
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": query,
                    "gsrlimit": candidate_limit,
                    "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata",
                },
                headers={"User-Agent": "yt-auto20-documentary-bot/1.0"},
                timeout=self.timeout_seconds,
            )
            if r.status_code != 200:
                return []
            pages = ((r.json().get("query") or {}).get("pages")) or {}
            out: List[Tuple[str, str]] = []
            for page in pages.values():
                if not isinstance(page, dict):
                    continue
                for info in (page.get("imageinfo") or []):
                    url = str(info.get("url") or "")
                    w = int(info.get("width") or 0)
                    h = int(info.get("height") or 0)
                    page_title = str(page.get("title") or "").strip()
                    if self.prefer_landscape and w and h and w < h:
                        continue
                    if url.startswith("https://") and page_title and url.lower().endswith((".jpg", ".jpeg", ".png")):
                        extmeta = info.get("extmetadata") or {}
                        def meta_text(key: str) -> str:
                            value = extmeta.get(key) or {}
                            raw = str(value.get("value") or "") if isinstance(value, dict) else str(value or "")
                            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)).strip()

                        license_name = meta_text("LicenseShortName")
                        license_url = meta_text("LicenseUrl")
                        license_name_normalized = license_name.strip().lower()
                        license_url_normalized = license_url.strip().lower()
                        family = "unknown"
                        if (
                            "creativecommons.org/publicdomain/zero" in license_url_normalized
                            or re.fullmatch(r"cc0(?:\s+\d+(?:\.\d+)?)?(?:\s+universal)?", license_name_normalized)
                        ):
                            family = "cc0"
                        elif (
                            "creativecommons.org/licenses/by-sa/" in license_url_normalized
                            or re.fullmatch(r"cc\s+by-sa(?:\s+\d+(?:\.\d+)?)?", license_name_normalized)
                        ):
                            family = "cc_by_sa"
                        elif (
                            "creativecommons.org/licenses/by/" in license_url_normalized
                            or re.fullmatch(r"cc\s+by(?:\s+\d+(?:\.\d+)?)?", license_name_normalized)
                        ):
                            family = "cc_by"
                        elif (
                            license_name_normalized in {"public domain", "public domain mark"}
                            or "creativecommons.org/publicdomain/mark" in license_url_normalized
                        ):
                            family = "public_domain"
                        if family not in {"cc0", "public_domain", "cc_by", "cc_by_sa"}:
                            continue
                        if not license_url.startswith("https://"):
                            continue
                        page_url = "https://commons.wikimedia.org/wiki/" + quote(page_title.replace(" ", "_"))
                        creator = meta_text("Artist") or meta_text("Credit")
                        if family in {"cc_by", "cc_by_sa"} and not creator:
                            continue
                        self._remember_asset(
                            "wikimedia", url, page.get("pageid"), page_url, license_name,
                            license_url, family, creator=creator, attribution=meta_text("AttributionRequired"),
                        )
                        out.append((url, ".jpg"))
                        break
            return out
        except Exception:
            return []

    def _search_source(self, source: str, query: str, media_type: str) -> List[Tuple[str, str]]:
        cache_key = (source, media_type, query.lower())
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        if source == "pexels":
            res = self._search_pexels(query, media_type)
        elif source == "pixabay":
            res = self._search_pixabay(query, media_type)
        elif source == "nasa":
            res = self._search_nasa(query, media_type)
        elif source == "wikimedia":
            res = self._search_wikimedia(query, media_type)
        else:
            res = []

        self._query_cache[cache_key] = res
        return res

    def fetch_media(
        self,
        query: str,
        media_type: str = "image",
        fallback_queries: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Fetch a local image or video path matching the query and its fallbacks."""
        candidates = self._build_query_candidates(query, fallback_queries=fallback_queries)
        for q in candidates:
            for src in self.sources:
                cache_key = (src, media_type, self.sanitize_query(q).lower())
                already_cached = cache_key in self._query_cache
                hits = self._search_source(src, q, media_type)
                if not already_cached:
                    logger.info("Source '%s' returned %d valid %s items for '%s'", src, len(hits), media_type, q)
                for url, ext in hits:
                    if url in self.used_urls or url in self._failed_urls:
                        continue
                    local_file = self._download_media(url, ext=ext, label=src)
                    if local_file:
                        if self.search_all_sources_first_match:
                            logger.info("First match placed from '%s': %s", src, local_file)
                        return local_file
        return None

    def fetch_media_with_provenance(
        self,
        query: str,
        media_type: str = "image",
        fallback_queries: Optional[List[str]] = None,
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Fetch only media with an allowlisted, recorded license and return its provenance."""
        candidates = self._build_query_candidates(query, fallback_queries=fallback_queries, include_broad=False)
        allowed = {"pexels", "pixabay", "cc0", "public_domain", "cc_by", "cc_by_sa"}
        source_counts = {source: 0 for source in self.sources}
        for q in candidates:
            for source in self.sources:
                cache_key = (source, media_type, self.sanitize_query(q).lower())
                hits = self._search_source(source, q, media_type)
                source_counts[source] = source_counts.get(source, 0) + len(hits)
                for url, ext in hits:
                    if url in self.used_urls or url in self._failed_urls:
                        continue
                    metadata = dict(self._asset_metadata.get(url) or {})
                    family = str(metadata.get("license_family") or "unknown").lower()
                    if (
                        family not in allowed
                        or not str(metadata.get("source_url") or "").startswith("https://")
                        or not str(metadata.get("license_url") or "").startswith("https://")
                    ):
                        logger.warning("Skipping asset with unknown or unsupported rights metadata from %s", source)
                        continue
                    local_path = self._download_media(url, ext=ext, label=source)
                    if not local_path:
                        continue
                    digest = hashlib.sha256(Path(local_path).read_bytes()).hexdigest()
                    metadata.update({
                        "local_path": local_path,
                        "sha256": digest,
                        "scene_id": "",
                        "rights_status": "license_recorded",
                        "media_type": "video" if str(ext).lower() in {".mp4", ".mov", ".webm", ".mkv"} else "image",
                        "search_query": q,
                    })
                    logger.info("Selected verified %s asset from %s for query '%s'", media_type, source, q)
                    return local_path, metadata
        logger.warning(
            "No verified %s asset for query '%s'; candidate counts by source: %s",
            media_type, query, source_counts,
        )
        return None
