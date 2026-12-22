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


_CC_NAMES = {
    "cc0": "CC0 1.0",
    "public_domain": "Public Domain Mark 1.0",
    "cc_by": "CC BY",
    "cc_by_sa": "CC BY-SA",
}


def _cc_family(code: str = "", url: str = "") -> str:
    """Map a license code or URL to an allowlisted family; NC/ND and unknown licenses return 'unknown'."""
    c = str(code or "").strip().lower().replace("_", "-")
    u = str(url or "").strip().lower()
    if c in {"cc0", "zero"} or "creativecommons.org/publicdomain/zero" in u:
        return "cc0"
    if (
        c in {"pdm", "publicdomain", "public-domain"}
        or "creativecommons.org/publicdomain/mark" in u
        or "creativecommons.org/licenses/publicdomain" in u  # legacy PD dedication used by Internet Archive/Prelinger
    ):
        return "public_domain"
    if c in {"by-sa", "cc-by-sa"} or "creativecommons.org/licenses/by-sa/" in u:
        return "cc_by_sa"
    if c in {"by", "cc-by"} or "creativecommons.org/licenses/by/" in u:
        return "cc_by"
    return "unknown"


def _cc_license_url(family: str, version: str = "4.0") -> str:
    return {
        "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
        "public_domain": "https://creativecommons.org/publicdomain/mark/1.0/",
        "cc_by": f"https://creativecommons.org/licenses/by/{version}/",
        "cc_by_sa": f"https://creativecommons.org/licenses/by-sa/{version}/",
    }.get(family, "")


def _https(url: Any) -> str:
    text = str(url or "").strip()
    return "https://" + text[len("http://"):] if text.lower().startswith("http://") else text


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
            for s in (f_cfg.get("sources") or ["pixabay", "pexels", "nasa", "wikimedia", "internet_archive", "inaturalist", "openverse"])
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
        self._source_failures: Dict[str, int] = {}
        self._disabled_sources: Set[str] = set()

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

    def _get_json(self, url: str, params: Optional[Dict[str, Any]], source: str) -> Optional[Any]:
        """GET JSON from a keyless provider; log why it failed and stop using a provider that keeps failing."""
        if requests is None or source in self._disabled_sources:
            return None
        try:
            r = requests.get(
                url,
                params=params,
                headers={"User-Agent": "yt-auto20-documentary-bot/1.0"},
                timeout=self.timeout_seconds,
            )
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.json()
            self._source_failures[source] = 0
            return data
        except Exception as exc:
            count = self._source_failures.get(source, 0) + 1
            self._source_failures[source] = count
            logger.warning("Footage source '%s' request failed (%d/3): %s", source, count, str(exc)[:160])
            if count >= 3:
                self._disabled_sources.add(source)
                logger.warning("Footage source '%s' disabled for the rest of this run", source)
            return None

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

        is_video_ext = safe_ext.lower() in {".mp4", ".webm", ".mov"}
        max_bytes = 35 * 1024 * 1024 if is_video_ext else 15 * 1024 * 1024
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
            try:
                declared = int((resp.headers or {}).get("Content-Length") or 0)
            except (TypeError, ValueError):
                declared = 0
            if declared > max_bytes:
                self._failed_urls.add(url)
                return None
            total_bytes = 0
            too_big = False
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            too_big = True
                            break
            if too_big:  # a truncated video/image is corrupt, so reject it instead of using it
                out_path.unlink(missing_ok=True)
                self._failed_urls.add(url)
                return None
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
        """NASA Image and Video Library (no key). NASA-credited media is generally not copyrighted."""
        mt = "video" if media_type == "video" else "image"
        data = self._get_json("https://images-api.nasa.gov/search", {"q": query, "media_type": mt}, "nasa")
        items = ((((data or {}).get("collection") or {}).get("items")) or [])[: self.per_source_limit * 4]
        prefs = (
            ("~large.mp4", "~medium.mp4", "~orig.mp4", "~small.mp4", "~mobile.mp4")
            if mt == "video"
            else ("~large.jpg", "~medium.jpg", "~orig.jpg", "~large.png", "~orig.png")
        )
        out: List[Tuple[str, str]] = []
        for item in items:
            if len(out) >= self.per_source_limit:
                break
            if not isinstance(item, dict):
                continue
            data_items = item.get("data") or []
            meta = data_items[0] if data_items and isinstance(data_items[0], dict) else {}
            # Only NASA-credited items: third-party material can appear in the library.
            if not str(meta.get("center") or "").strip():
                continue
            manifest_url = _https(item.get("href"))
            if not manifest_url.startswith("https://"):
                continue
            files = self._get_json(manifest_url, None, "nasa")
            urls = [_https(u) for u in files] if isinstance(files, list) else []
            chosen = ""
            for suffix in prefs:
                chosen = next((u for u in urls if u.lower().endswith(suffix)), "")
                if chosen:
                    break
            if not chosen:
                continue
            nasa_id = str(meta.get("nasa_id") or "")
            self._remember_asset(
                "nasa", chosen, nasa_id, f"https://images.nasa.gov/details/{quote(nasa_id)}",
                "Public Domain (NASA media usage guidelines)",
                "https://www.nasa.gov/nasa-brand-center/images-and-media/", "public_domain",
                creator=str(meta.get("photographer") or meta.get("secondary_creator") or meta.get("center") or "NASA"),
            )
            out.append((chosen, ".mp4" if mt == "video" else ".jpg"))
        return out

    def _search_wikimedia(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        if requests is None or "wikimedia" in self._disabled_sources:
            return []
        want_video = media_type == "video"
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": f"{query} filetype:video" if want_video else query,
                    "gsrlimit": self.per_source_limit,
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
                    if self.prefer_landscape and w and h and w < h:
                        continue
                    if want_video and (w and w < self.min_width):
                        continue
                    if url.lower().endswith((".webm",) if want_video else (".jpg", ".jpeg", ".png")):
                        extmeta = info.get("extmetadata") or {}
                        def meta_text(key: str) -> str:
                            value = extmeta.get(key) or {}
                            raw = str(value.get("value") or "") if isinstance(value, dict) else str(value or "")
                            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)).strip()

                        license_name = meta_text("LicenseShortName")
                        license_url = meta_text("LicenseUrl")
                        license_blob = f"{license_name} {license_url}".lower()
                        family = "unknown"
                        if "creativecommons.org/publicdomain/zero" in license_blob or "cc0" in license_name.lower():
                            family = "cc0"
                        elif "creativecommons.org/licenses/by-sa/" in license_blob or "cc by-sa" in license_name.lower():
                            family = "cc_by_sa"
                        elif "creativecommons.org/licenses/by/" in license_blob or "cc by " in license_name.lower():
                            family = "cc_by"
                        elif "public domain" in license_name.lower() or "creativecommons.org/publicdomain/mark" in license_blob:
                            family = "public_domain"
                        page_url = "https://commons.wikimedia.org/wiki/" + quote(str(page.get("title") or "").replace(" ", "_"))
                        creator = meta_text("Artist") or meta_text("Credit")
                        self._remember_asset(
                            "wikimedia", url, page.get("pageid"), page_url, license_name,
                            license_url, family, creator=creator, attribution=meta_text("AttributionRequired"),
                        )
                        out.append((url, ".webm" if want_video else ".jpg"))
                        break
            return out
        except Exception:
            return []

    # ------------------------------------------------------------------ keyless providers
    def _search_internet_archive(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        """Internet Archive moving images that carry an explicit Creative Commons / public-domain license URL."""
        if media_type != "video":
            return []
        base = f"({query}) AND mediatype:(movies)"
        params = {
            "fl[]": ["identifier", "title", "creator", "licenseurl"],
            "rows": self.per_source_limit * 8,
            "sort[]": "downloads desc",
            "output": "json",
        }
        data = self._get_json("https://archive.org/advancedsearch.php", {**params, "q": base + " AND licenseurl:[* TO *]"}, "internet_archive")
        docs = ((data or {}).get("response") or {}).get("docs") or []
        if not docs:
            data = self._get_json("https://archive.org/advancedsearch.php", {**params, "q": base}, "internet_archive")
            docs = ((data or {}).get("response") or {}).get("docs") or []
        max_bytes = 35 * 1024 * 1024
        out: List[Tuple[str, str]] = []
        for doc in docs:
            if len(out) >= self.per_source_limit:
                break
            if not isinstance(doc, dict):
                continue
            lic = _https(doc.get("licenseurl") if not isinstance(doc.get("licenseurl"), list) else (doc.get("licenseurl") or [""])[0])
            family = _cc_family(url=lic)
            ident = str(doc.get("identifier") or "").strip()
            creator = doc.get("creator")
            creator = ", ".join(str(c) for c in creator) if isinstance(creator, list) else str(creator or "")
            if not ident or family == "unknown" or not lic.startswith("https://"):
                continue
            if family in {"cc_by", "cc_by_sa"} and not creator.strip():
                continue
            meta = self._get_json(f"https://archive.org/metadata/{quote(ident)}", None, "internet_archive")
            best_name, best_size = "", 0
            for f in ((meta or {}).get("files") or []):
                name = str(f.get("name") or "") if isinstance(f, dict) else ""
                try:
                    size = int(f.get("size") or 0) if isinstance(f, dict) else 0
                except (TypeError, ValueError):
                    size = 0
                if name.lower().endswith(".mp4") and 0 < size <= max_bytes and size > best_size:
                    best_name, best_size = name, size
            if not best_name:
                continue
            url = f"https://archive.org/download/{quote(ident)}/{quote(best_name)}"
            self._remember_asset(
                "internet_archive", url, ident, f"https://archive.org/details/{quote(ident)}",
                _CC_NAMES[family], lic, family, creator=creator,
            )
            out.append((url, ".mp4"))
        return out

    def _search_openverse(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        """Openverse (no key): CC0 / public domain / CC BY / CC BY-SA images from many collections."""
        if media_type == "video":
            return []
        data = self._get_json(
            "https://api.openverse.org/v1/images/",
            {"q": query, "license": "cc0,pdm,by,by-sa", "page_size": self.per_source_limit * 4, "aspect_ratio": "wide"},
            "openverse",
        )
        out: List[Tuple[str, str]] = []
        for item in ((data or {}).get("results") or []):
            if len(out) >= self.per_source_limit:
                break
            if not isinstance(item, dict):
                continue
            url = _https(item.get("url"))
            lic_url = _https(item.get("license_url"))
            family = _cc_family(code=str(item.get("license") or ""), url=lic_url)
            creator = str(item.get("creator") or "").strip()
            width = int(item.get("width") or 0)
            landing = _https(item.get("foreign_landing_url"))
            if family == "unknown" or not url.startswith("https://") or not landing.startswith("https://"):
                continue
            if not lic_url.startswith("https://"):
                lic_url = _cc_license_url(family, str(item.get("license_version") or "4.0"))
            if width < self.min_width or url.lower().split("?")[0].rsplit(".", 1)[-1] not in {"jpg", "jpeg", "png"}:
                continue
            if family in {"cc_by", "cc_by_sa"} and not creator:
                continue
            self._remember_asset(
                "openverse", url, item.get("id"), landing,
                _CC_NAMES[family], lic_url, family, creator=creator,
                attribution=str(item.get("attribution") or ""),
            )
            out.append((url, ".jpg"))
        return out

    def _search_inaturalist(self, query: str, media_type: str) -> List[Tuple[str, str]]:
        """iNaturalist research-grade wildlife photos with an open license (no key)."""
        if media_type == "video":
            return []
        lic = "cc0,cc-by,cc-by-sa"
        data = self._get_json(
            "https://api.inaturalist.org/v1/observations",
            {"q": query, "photos": "true", "license": lic, "photo_license": lic,
             "quality_grade": "research", "order_by": "votes", "per_page": self.per_source_limit * 4},
            "inaturalist",
        )
        out: List[Tuple[str, str]] = []
        for obs in ((data or {}).get("results") or []):
            if len(out) >= self.per_source_limit:
                break
            for photo in (obs.get("photos") or []) if isinstance(obs, dict) else []:
                code = str(photo.get("license_code") or "").lower()
                family = _cc_family(code=code)
                src = _https(photo.get("url"))
                dims = photo.get("original_dimensions") or {}
                if family == "unknown" or "/square." not in src:
                    continue
                if dims and int(dims.get("width") or 0) < self.min_width:
                    continue
                url = src.replace("/square.", "/original.")
                if url.lower().rsplit(".", 1)[-1] not in {"jpg", "jpeg", "png"}:
                    continue
                creator = str(((obs.get("user") or {}).get("login")) or photo.get("attribution") or "").strip()
                if family in {"cc_by", "cc_by_sa"} and not creator:
                    continue
                self._remember_asset(
                    "inaturalist", url, photo.get("id"), _https(obs.get("uri")),
                    _CC_NAMES[family], _cc_license_url(family), family,
                    creator=creator, attribution=str(photo.get("attribution") or ""),
                )
                out.append((url, ".jpg"))
                break
        return out

    def _search_source(self, source: str, query: str, media_type: str) -> List[Tuple[str, str]]:
        cache_key = (source, media_type, query.lower())
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        if source in self._disabled_sources:
            return []
        if source == "pexels":
            res = self._search_pexels(query, media_type)
        elif source == "pixabay":
            res = self._search_pixabay(query, media_type)
        elif source == "nasa":
            res = self._search_nasa(query, media_type)
        elif source == "wikimedia":
            res = self._search_wikimedia(query, media_type)
        elif source == "internet_archive":
            res = self._search_internet_archive(query, media_type)
        elif source == "openverse":
            res = self._search_openverse(query, media_type)
        elif source == "inaturalist":
            res = self._search_inaturalist(query, media_type)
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
        for q in candidates:
            for source in self.sources:
                cache_key = (source, media_type, self.sanitize_query(q).lower())
                hits = self._search_source(source, q, media_type)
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
                    return local_path, metadata
        return None