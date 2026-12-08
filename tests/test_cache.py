import pytest

from modules.cache import CacheCorruptionError, DiskCache


def test_cache_reuses_values_across_instances(tmp_path):
    DiskCache(tmp_path, {"model": "v1"}).put("generation", {"q": "q"}, {"answer": "да"})
    assert DiskCache(tmp_path, {"model": "v1"}).get("generation", {"q": "q"}) == {
        "answer": "да"
    }
    assert DiskCache(tmp_path, {"model": "v2"}).get("generation", {"q": "q"}) is None


@pytest.mark.parametrize(
    "changed",
    [
        {"question": "other", "docs": ["D1", "D2"], "answer": "yes", "prompt": "p"},
        {"question": "q", "docs": ["D2", "D1"], "answer": "yes", "prompt": "p"},
        {"question": "q", "docs": ["D1", "changed"], "answer": "yes", "prompt": "p"},
        {"question": "q", "docs": ["D1", "D2"], "answer": "no", "prompt": "p"},
        {"question": "q", "docs": ["D1", "D2"], "answer": "yes", "prompt": "new"},
    ],
)
def test_cache_identity_includes_all_payload_fields_and_list_order(tmp_path, changed):
    cache = DiskCache(tmp_path, {"revision": "abc", "dtype": "float32"})
    cache.put(
        "score",
        {"question": "q", "docs": ["D1", "D2"], "answer": "yes", "prompt": "p"},
        -12.0,
    )
    assert cache.get("score", changed) is None
    assert cache.get("other", changed) is None


def test_kind_cannot_escape_cache_directory_and_write_is_complete(tmp_path):
    root = tmp_path / "cache"
    cache = DiskCache(root, {})
    cache.put("../../escape", {"a": 1}, [1, 2])
    assert cache.get("../../escape", {"a": 1}) == [1, 2]
    assert len(list(root.rglob("*.json"))) == 1
    assert not list(tmp_path.glob("escape*"))
    assert not list(root.rglob("*.tmp"))


def test_corrupt_cache_is_an_explicit_error(tmp_path):
    cache = DiskCache(tmp_path, {})
    cache.put("score", {}, -1)
    path = next(tmp_path.rglob("*.json"))
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CacheCorruptionError):
        cache.get("score", {})
