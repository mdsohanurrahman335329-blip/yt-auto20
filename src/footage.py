from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FootageItem:
    source: str
    media_type: str  # "video" or "image"
    title: str
    url: str
    width: int = 0
    height: int = 0
    duration: float = 0.0
    license_info: str = "free_or_public_domain"
    local_path: Optional[str] = None


class FootageFetcher:
    """
    Searches configured free footage/image sources concurrently with smart
    query fallback, media validation, and local caching.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        footage_cfg = cfg.get("footage", {}) or {}

        self.min_width: int = int(footage_cfg.get("min_width", 1280))
        self.min_height: int = int(footage_cfg.get("min_height", 720))
        self.per_source_limit: int = int(footage_cfg.get("per_source_limit", 5))
        self.timeout_sec: int = int(footage_cfg.get("timeout_seconds", 20))
        self.prefer_landscape: bool = bool(footage_cfg.get("prefer_landscape", True))
        self.search_all_first_match: bool = bool(
            footage_cfg.get("search_all_sources_first_match", True)
        )

        work_dir = (cfg.get("project", {}) or {}).get("work_dir", "/tmp/docu_work")
        self.cache_dir = Path(work_dir) / "footage_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "cache_index.json"
        self.cache_index: Dict[str, Any] = self._load_cache_index()

        self.pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
        self.pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip()

        configured_order = footage_cfg.get(
            "sources",
            ["pexels", "pixabay", "nasa", "wikimedia", "internet_archive"],
        )

        self._adapters: Dict[str, Callable[[str, str], List[FootageItem]]] = {
            "pexels": self._search_pexels,
            "pixabay": self._search_pixabay,
            "nasa": self._search_nasa,
            "wikimedia": self._search_wikimedia,
            "internet_archive": self._search_internet_archive,
        }
        self.source_order: List[str] = [
            s for s in configured_order if s in self._adapters
        ]

    def register_source(
        self,
        name: str,
        handler: Callable[[str, str], List[FootageItem]],
        position: Optional[int] = None,
    ) -> None:
        """Register any additional free footage provider dynamically."""
        self._adapters[name] = handler
        if name not in self.source_order:
            if position is None:
                self.source_order.append(name)
            else:
                self.source_order.insert(max(0, position), name)

    def _load_cache_index(self) -> Dict[str, Any]:
        if self.index_path.exists():
            try:
                return json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache_index(self) -> None:
        self.index_path.write_text(
            json.dumps(self.cache_index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _http_get_json(
        self, url: str, headers: Optional[Dict[str, str]] = None
    ) -> Optional[Dict[str, Any]]:
        req_headers = {
            "User-Agent": "YTAuto20DocuBot/1.3 (Educational Documentary Pipeline)",
            "Accept": "application/json",
        }
        if headers:
            req_headers.update(headers)

        req = urllib.request.Request(url, headers=req_headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except Exception as exc:
            logger.warning("HTTP JSON request failed (%s): %s", url, exc)
            return None

    def _is_acceptable(self, item: FootageItem) -> bool:
        if not item.url:
            return False
        if item.width > 0 and item.height > 0:
            if item.width < self.min_width or item.height < self.min_height:
                return False
            if self.prefer_landscape and item.width < item.height:
                return False
        if item.media_type == "video" and item.duration > 0 and item.duration < 2.0:
            return False
        return True

    @staticmethod
    def _simplify_query(query: str) -> str:
        stop_words = {
            "high", "resolution", "3d", "render", "rendering", "parallax", "montage",
            "visual", "visualization", "scene", "clip", "footage", "video", "image",
            "adjustable", "sliders", "with", "and", "the", "of", "in", "for", "on", "to",
        }
        tokens = [
            w for w in re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
            if w not in stop_words and len(w) > 2
        ]
        if not tokens:
            return " ".join((query or "").split()[:4]).strip()
        return " ".join(tokens[:4])

    def search_all(self, query: str, media_type: str = "video") -> List[FootageItem]:
        """Search all configured free sources simultaneously."""
        clean_query = query.strip()
        if not clean_query or not self.source_order:
            return []

        all_items: List[FootageItem] = []
        max_workers = max(1, len(self.source_order))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_source = {
                pool.submit(self._adapters[src], clean_query, media_type): src
                for src in self.source_order
                if src in self._adapters
            }
            for future in as_completed(future_to_source):
                src = future_to_source[future]
                try:
                    found = future.result()
                    valid = [item for item in found if self._is_acceptable(item)]
                    logger.info(
                        "Source '%s' returned %d valid %s items for '%s'",
                        src,
                        len(valid),
                        media_type,
                        clean_query,
                    )
                    all_items.extend(valid)
                except Exception as exc:
                    logger.warning("Source '%s' failed for '%s': %s", src, clean_query, exc)

        # Prefer longer clips for video so multi-second documentary scenes feel smooth
        if media_type == "video" and all_items:
            all_items.sort(key=lambda x: (-float(x.duration or 0.0), -(x.width * x.height)))

        return all_items

    def download(self, item: FootageItem) -> Optional[FootageItem]:
        """Download media item to local cache if not already cached."""
        if not item.url:
            return None

        cache_key = hashlib.sha256(f"{item.source}:{item.url}".encode("utf-8")).hexdigest()[:16]
        cached_entry = self.cache_index.get(cache_key)
        min_bytes = 25000 if item.media_type == "video" else 4000

        if cached_entry:
            cached_path = Path(cached_entry.get("local_path", ""))
            if cached_path.exists() and cached_path.stat().st_size >= min_bytes:
                item.local_path = str(cached_path)
                return item

        ext = ".mp4" if item.media_type == "video" else ".jpg"
        lower_url = item.url.lower().split("?")[0]
        for candidate_ext in (".mp4", ".webm", ".mov", ".jpg", ".jpeg", ".png", ".webp"):
            if lower_url.endswith(candidate_ext):
                ext = candidate_ext
                break

        dest_path = self.cache_dir / f"{item.source}_{cache_key}{ext}"
        req = urllib.request.Request(
            item.url,
            headers={"User-Agent": "YTAuto20DocuBot/1.3 (Educational Documentary Pipeline)"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout_sec, 35)) as resp:
                data = resp.read()
                if not data or len(data) < min_bytes:
                    return None
                # Guard against HTML error pages saved as media
                head_snip = data[:256].lstrip().lower()
                if head_snip.startswith(b"<!doctype html") or head_snip.startswith(b"<html"):
                    return None
                dest_path.write_bytes(data)

            item.local_path = str(dest_path)
            self.cache_index[cache_key] = {
                "source": item.source,
                "url": item.url,
                "local_path": str(dest_path),
            }
            self._save_cache_index()
            return item
        except Exception as exc:
            logger.warning("Download failed for %s: %s", item.url, exc)
            if dest_path.exists():
                try:
                    dest_path.unlink()
                except Exception:
                    pass
            return None

    def fetch_first_match(self, query: str, media_type: str = "video") -> Optional[FootageItem]:
        """
        Search all sources at once and download/return the first usable match
        that succeeds; if initial query yields nothing, retry with simplified keywords.
        """
        queries_to_try = [query.strip()]
        simplified = self._simplify_query(query)
        if simplified and simplified.lower() != query.strip().lower():
            queries_to_try.append(simplified)

        for q in queries_to_try:
            candidates = self.search_all(query=q, media_type=media_type)
            for item in candidates:
                downloaded = self.download(item)
                if downloaded and downloaded.local_path:
                    logger.info(
                        "First match placed from '%s': %s",
                        downloaded.source,
                        downloaded.local_path,
                    )
                    return downloaded
        return None

    # --- Free Source Adapters ---

    def _search_pexels(self, query: str, media_type: str) -> List[FootageItem]:
        if not self.pexels_key:
            return []
        q = urllib.parse.quote(query)
        endpoint = (
            f"https://api.pexels.com/videos/search?query={q}&per_page={self.per_source_limit}"
            if media_type == "video"
            else f"https://api.pexels.com/v1/search?query={q}&per_page={self.per_source_limit}"
        )
        data = self._http_get_json(endpoint, headers={"Authorization": self.pexels_key})
        if not data:
            return []

        items: List[FootageItem] = []
        if media_type == "video":
            for vid in data.get("videos", []):
                files = vid.get("video_files", [])
                best = None
                for vf in files:
                    w = int(vf.get("width") or 0)
                    h = int(vf.get("height") or 0)
                    if w >= self.min_width and h >= self.min_height and vf.get("link"):
                        best = vf
                        break
                if not best and files:
                    best = files[0]
                if best and best.get("link"):
                    items.append(
                        FootageItem(
                            source="pexels",
                            media_type="video",
                            title=str(vid.get("id", "pexels_video")),
                            url=best["link"],
                            width=int(best.get("width") or vid.get("width") or 0),
                            height=int(best.get("height") or vid.get("height") or 0),
                            duration=float(vid.get("duration") or 0.0),
                            license_info="Pexels License",
                        )
                    )
        else:
            for photo in data.get("photos", []):
                src = photo.get("src", {})
                url = src.get("large2x") or src.get("large") or src.get("original") or ""
                if url:
                    items.append(
                        FootageItem(
                            source="pexels",
                            media_type="image",
                            title=photo.get("alt") or str(photo.get("id", "pexels_photo")),
                            url=url,
                            width=int(photo.get("width") or 0),
                            height=int(photo.get("height") or 0),
                            license_info="Pexels License",
                        )
                    )
        return items

    def _search_pixabay(self, query: str, media_type: str) -> List[FootageItem]:
        if not self.pixabay_key:
            return []
        q = urllib.parse.quote(query)
        base = "https://pixabay.com/api/videos/" if media_type == "video" else "https://pixabay.com/api/"
        url = f"{base}?key={self.pixabay_key}&q={q}&per_page={self.per_source_limit}"
        data = self._http_get_json(url)
        if not data:
            return []

        items: List[FootageItem] = []
        for hit in data.get("hits", []):
            if media_type == "video":
                vids = hit.get("videos", {})
                chosen = vids.get("large") or vids.get("medium") or vids.get("small") or {}
                if chosen.get("url"):
                    items.append(
                        FootageItem(
                            source="pixabay",
                            media_type="video",
                            title=hit.get("tags") or str(hit.get("id", "pixabay_video")),
                            url=chosen["url"],
                            width=int(chosen.get("width") or 0),
                            height=int(chosen.get("height") or 0),
                            duration=float(hit.get("duration") or 0.0),
                            license_info="Pixabay Content License",
                        )
                    )
            else:
                url_img = hit.get("largeImageURL") or hit.get("webformatURL") or ""
                if url_img:
                    items.append(
                        FootageItem(
                            source="pixabay",
                            media_type="image",
                            title=hit.get("tags") or str(hit.get("id", "pixabay_image")),
                            url=url_img,
                            width=int(hit.get("imageWidth") or 0),
                            height=int(hit.get("imageHeight") or 0),
                            license_info="Pixabay Content License",
                        )
                    )
        return items

    def _search_nasa(self, query: str, media_type: str) -> List[FootageItem]:
        q = urllib.parse.quote(query)
        nasa_type = "video" if media_type == "video" else "image"
        url = f"https://images-api.nasa.gov/search?q={q}&media_type={nasa_type}"
        data = self._http_get_json(url)
        if not data:
            return []

        items: List[FootageItem] = []
        collection_items = data.get("collection", {}).get("items", [])[: self.per_source_limit]
        for entry in collection_items:
            meta_list = entry.get("data", [])
            meta = meta_list[0] if meta_list else {}
            title = meta.get("title") or "NASA Media"
            links = entry.get("links", [])
            media_url = ""
            for lk in links:
                href = lk.get("href", "")
                if media_type == "image" and href.lower().endswith((".jpg", ".jpeg", ".png")):
                    media_url = href
                    break
                if media_type == "video" and href.lower().endswith(".mp4"):
                    media_url = href
                    break
            if not media_url and media_type == "image" and links:
                media_url = links[0].get("href", "")
            if media_url:
                items.append(
                    FootageItem(
                        source="nasa",
                        media_type=media_type,
                        title=title,
                        url=media_url,
                        license_info="NASA Public Domain / Guidelines",
                    )
                )
        return items

    def _search_wikimedia(self, query: str, media_type: str) -> List[FootageItem]:
        q = urllib.parse.quote(query)
        url = (
            "https://commons.wikimedia.org/w/api.php?"
            f"action=query&generator=search&gsrnamespace=6&gsrsearch={q}"
            f"&gsrlimit={self.per_source_limit}&prop=imageinfo&iiprop=url|size|mime&format=json"
        )
        data = self._http_get_json(url)
        if not data:
            return []

        pages = data.get("query", {}).get("pages", {})
        items: List[FootageItem] = []
        for _, page in pages.items():
            title = page.get("title", "Wikimedia File")
            for info in page.get("imageinfo", []):
                mime = (info.get("mime") or "").lower()
                file_url = info.get("url") or ""
                if media_type == "video" and not mime.startswith("video/"):
                    continue
                if media_type == "image" and not mime.startswith("image/"):
                    continue
                if file_url:
                    items.append(
                        FootageItem(
                            source="wikimedia",
                            media_type=media_type,
                            title=title,
                            url=file_url,
                            width=int(info.get("width") or 0),
                            height=int(info.get("height") or 0),
                            license_info="Wikimedia Commons (Verify per-file license)",
                        )
                    )
        return items

    def _search_internet_archive(self, query: str, media_type: str) -> List[FootageItem]:
        q_term = urllib.parse.quote(query)
        med = "movies" if media_type == "video" else "image"
        url = (
            "https://archive.org/advancedsearch.php?"
            f"q={q_term}+AND+mediatype%3A{med}&fl[]=identifier&fl[]=title"
            f"&rows={self.per_source_limit}&page=1&output=json"
        )
        data = self._http_get_json(url)
        if not data:
            return []

        docs = data.get("response", {}).get("docs", [])
        items: List[FootageItem] = []
        for doc in docs:
            ident = doc.get("identifier")
            if not ident:
                continue
            title = doc.get("title") or ident
            meta_url = f"https://archive.org/metadata/{urllib.parse.quote(ident)}/files"
            files_data = self._http_get_json(meta_url)
            if not files_data:
                continue
            for f_info in files_data.get("result", []):
                fname = f_info.get("name") or ""
                lower_name = fname.lower()
                if media_type == "video" and lower_name.endswith(".mp4"):
                    direct_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
                    items.append(
                        FootageItem(
                            source="internet_archive",
                            media_type="video",
                            title=title,
                            url=direct_url,
                            width=int(f_info.get("width") or 0),
                            height=int(f_info.get("height") or 0),
                            license_info="Internet Archive (Verify item license)",
                        )
                    )
                    break
                if media_type == "image" and lower_name.endswith((".jpg", ".jpeg", ".png")):
                    direct_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
                    items.append(
                        FootageItem(
                            source="internet_archive",
                            media_type="image",
                            title=title,
                            url=direct_url,
                            width=int(f_info.get("width") or 0),
                            height=int(f_info.get("height") or 0),
                            license_info="Internet Archive (Verify item license)",
                        )
                    )
                    break
        return items
