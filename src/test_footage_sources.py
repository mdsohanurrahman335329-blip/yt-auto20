"""Offline tests for the keyless footage providers (HTTP is mocked; no network needed)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import src.footage as footage_mod
from src.content_quality import validate_rights_manifest
from src.footage import FootageFetcher, _cc_family


class FakeResp:
    def __init__(self, payload=None, status=200, content=b"", headers=None):
        self._payload = payload
        self.status_code = status
        self._content = content
        self.headers = headers or {}

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=65536):
        yield self._content


def make_fetcher(tmp_path, monkeypatch, router):
    def fake_get(url, params=None, headers=None, timeout=None, stream=False):
        return router(url, params or {}, stream)

    monkeypatch.setattr(footage_mod.requests, "get", fake_get)
    return FootageFetcher({"project": {"work_dir": str(tmp_path)}, "footage": {"per_source_limit": 2}})


def _manifest_ok(fetcher, local_path, meta, scene="1"):
    digest = hashlib.sha256(Path(local_path).read_bytes()).hexdigest()
    asset = dict(meta, local_path=local_path, sha256=digest, scene_id=scene,
                 rights_status="license_recorded", media_type="video")
    return validate_rights_manifest({"assets": [asset]}, plan=None)


def test_cc_family_mapping_blocks_noncommercial():
    assert _cc_family(code="by") == "cc_by"
    assert _cc_family(code="by-sa") == "cc_by_sa"
    assert _cc_family(code="cc0") == "cc0"
    assert _cc_family(code="pdm") == "public_domain"
    assert _cc_family(code="by-nc") == "unknown"
    assert _cc_family(code="by-nd") == "unknown"
    assert _cc_family(url="http://creativecommons.org/licenses/by-nc-sa/4.0/") == "unknown"
    assert _cc_family(url="https://creativecommons.org/licenses/by/4.0/") == "cc_by"


def test_nasa_video_uses_manifest_and_records_public_domain(tmp_path, monkeypatch):
    big = b"x" * 5000

    def router(url, params, stream):
        if url.startswith("https://images-api.nasa.gov/search"):
            return FakeResp({"collection": {"items": [
                {"href": "http://images-assets.nasa.gov/video/A/collection.json",
                 "data": [{"nasa_id": "A", "center": "JSC", "title": "t"}]},
                {"href": "http://images-assets.nasa.gov/video/B/collection.json",
                 "data": [{"nasa_id": "B", "center": ""}]},   # no NASA center -> skipped
            ]}})
        if url.endswith("collection.json"):
            return FakeResp(["http://images-assets.nasa.gov/video/A/A~orig.mp4",
                             "http://images-assets.nasa.gov/video/A/A~medium.mp4",
                             "http://images-assets.nasa.gov/video/A/A~large.mp4"])
        return FakeResp(content=big, headers={"Content-Length": str(len(big))})

    f = make_fetcher(tmp_path, monkeypatch, router)
    f.sources = ["nasa"]
    got = f.fetch_media_with_provenance("moon landing", media_type="video")
    assert got, "NASA video should be returned"
    path, meta = got
    assert path.endswith(".mp4")
    assert "http://images-assets.nasa.gov/video/A/A~large.mp4".replace("http://", "https://") in f.used_urls
    assert meta["license_family"] == "public_domain"
    assert meta["asset_id"] == "A"
    assert _manifest_ok(f, path, meta)["ok"], _manifest_ok(f, path, meta)


def test_internet_archive_picks_licensed_mp4_under_size_cap(tmp_path, monkeypatch):
    data = b"v" * 6000

    def router(url, params, stream):
        if "advancedsearch.php" in url:
            return FakeResp({"response": {"docs": [
                {"identifier": "nolic", "title": "x"},
                {"identifier": "nc", "licenseurl": "http://creativecommons.org/licenses/by-nc/4.0/", "creator": "n"},
                {"identifier": "good", "licenseurl": "http://creativecommons.org/publicdomain/zero/1.0/", "creator": "me"},
            ]}})
        if "/metadata/good" in url:
            return FakeResp({"files": [
                {"name": "big.mp4", "size": str(99 * 1024 * 1024)},
                {"name": "small.mp4", "size": "6000"},
                {"name": "x.ogv", "size": "100"},
            ]})
        return FakeResp(content=data)

    f = make_fetcher(tmp_path, monkeypatch, router)
    f.sources = ["internet_archive"]
    path, meta = f.fetch_media_with_provenance("wolves", media_type="video")
    assert meta["license_family"] == "cc0" and meta["asset_id"] == "good"
    assert "https://archive.org/download/good/small.mp4" in f.used_urls
    assert _manifest_ok(f, path, meta)["ok"]


def test_openverse_requires_creator_for_cc_by_and_min_width(tmp_path, monkeypatch):
    img = b"i" * 4000

    def router(url, params, stream):
        if "openverse" in url:
            return FakeResp({"results": [
                {"id": "1", "url": "https://x/a.jpg", "license": "by", "license_version": "2.0",
                 "license_url": "https://creativecommons.org/licenses/by/2.0/", "creator": "",
                 "foreign_landing_url": "https://flickr/1", "width": 3000},
                {"id": "2", "url": "https://x/b.jpg", "license": "by", "license_version": "2.0",
                 "license_url": "https://creativecommons.org/licenses/by/2.0/", "creator": "Ann",
                 "foreign_landing_url": "https://flickr/2", "width": 400},
                {"id": "3", "url": "https://x/c.jpg", "license": "by", "license_version": "2.0",
                 "license_url": "https://creativecommons.org/licenses/by/2.0/", "creator": "Ann",
                 "foreign_landing_url": "https://flickr/3", "width": 3000},
            ]})
        return FakeResp(content=img)

    f = make_fetcher(tmp_path, monkeypatch, router)
    f.sources = ["openverse"]
    path, meta = f.fetch_media_with_provenance("river", media_type="image")
    assert meta["asset_id"] == "3" and meta["creator"] == "Ann"
    assert f.fetch_media_with_provenance("river", media_type="video") is None
    ok = _manifest_ok(f, path, dict(meta, media_type="image"))
    assert ok["ok"], ok


def test_inaturalist_upgrades_photo_and_skips_nc(tmp_path, monkeypatch):
    img = b"p" * 4000

    def router(url, params, stream):
        if "inaturalist" in url:
            return FakeResp({"results": [{
                "uri": "https://www.inaturalist.org/observations/9", "user": {"login": "bob"},
                "photos": [
                    {"id": 1, "license_code": "cc-by-nc", "url": "https://s/photos/1/square.jpg"},
                    {"id": 2, "license_code": "cc-by", "url": "https://s/photos/2/square.jpg",
                     "attribution": "(c) bob"},
                ]}]})
        assert "/original." in url
        return FakeResp(content=img)

    f = make_fetcher(tmp_path, monkeypatch, router)
    f.sources = ["inaturalist"]
    path, meta = f.fetch_media_with_provenance("gray wolf", media_type="image")
    assert meta["asset_id"] == "2" and meta["license_family"] == "cc_by"
    assert _manifest_ok(f, path, dict(meta, media_type="image"))["ok"]


def test_oversized_download_is_rejected_not_truncated(tmp_path, monkeypatch):
    def router(url, params, stream):
        return FakeResp(content=b"z" * 100, headers={"Content-Length": str(50 * 1024 * 1024)})

    f = make_fetcher(tmp_path, monkeypatch, router)
    assert f._download_media("https://x/huge.mp4", ".mp4", "t") is None


def test_failing_source_is_disabled_after_three_errors(tmp_path, monkeypatch):
    calls = {"n": 0}

    def router(url, params, stream):
        calls["n"] += 1
        return FakeResp(status=503)

    f = make_fetcher(tmp_path, monkeypatch, router)
    for q in ("a", "b", "c", "d", "e"):
        f._search_openverse(q, "image")
    assert calls["n"] == 3 and "openverse" in f._disabled_sources