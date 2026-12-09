import hashlib
import json

import pytest

from scripts.import_indiccorp_sample import (
    DATASET_REVISION,
    import_sample,
    reservoir_sample,
)


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def raise_for_status(self):
        return None
    def iter_lines(self):
        yield from self.lines


class FakeClient:
    def __init__(self, files):
        self.files = files
        self.calls = []
    def stream(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        filename = url.rsplit("/", 1)[-1]
        if filename not in self.files:
            raise RuntimeError(f"unexpected file: {filename}")
        return FakeResponse(self.files[filename])
    def close(self):
        pass


def rows(prefix, count):
    return [(f"{prefix} document number {i} has enough characters for corpus sampling and review.".encode("utf-8"))
            for i in range(count)]


def test_reservoir_is_deterministic_and_respects_both_bounds():
    source = rows("Hindi", 20)
    first, stats = reservoir_sample(iter(source), max_scan_lines=12, max_documents=4, seed=91)
    second, _ = reservoir_sample(iter(source), max_scan_lines=12, max_documents=4, seed=91)
    assert first == second
    assert len(first) == 4
    assert stats["scanned_lines"] == 12
    assert stats["accepted_unique_lines"] == 12
    assert len(stats["scanned_line_stream_sha256"]) == 64


def test_reservoir_does_not_consume_records_beyond_scan_limit():
    consumed = []
    def source():
        for item in rows("Bounded", 20):
            consumed.append(item)
            yield item
    reservoir_sample(source(), max_scan_lines=6, max_documents=3, seed=5)
    assert len(consumed) == 6


def test_importer_uses_pinned_revision_streams_hindi_shards_and_english(tmp_path):
    client = FakeClient({
        "hi-1.txt": rows("Hindi shard one", 7),
        "hi-2.txt": rows("Hindi shard two", 7),
        "hi-3.txt": rows("Hindi shard three", 7),
        "en.txt": rows("English", 7),
    })
    manifest = import_sample(
        tmp_path / "raw", client=client,
        max_scan_lines_per_shard=5, max_documents_per_language=5, seed=3,
    )
    assert manifest["dataset_revision"] == DATASET_REVISION
    assert manifest["document_counts"] == {"hindi": 5, "english": 5}
    assert len(client.calls) == 4
    assert all(DATASET_REVISION in call[1] for call in client.calls)
    assert manifest["rights_status"].startswith("NOT_ATTESTED")
    assert manifest["training_approval"] == "NOT_APPROVED"
    stored = json.loads((tmp_path / "raw/source_sample_manifest.json").read_text(encoding="utf-8"))
    assert stored["document_counts"] == manifest["document_counts"]
    for entry in manifest["imported"]:
        content = (tmp_path / "raw" / entry["file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry["file_sha256"]


def test_importer_rejects_unpinned_revision_and_nonempty_output(tmp_path):
    client = FakeClient({})
    with pytest.raises(ValueError, match="full 40-character"):
        import_sample(tmp_path / "raw", revision="main", client=client)
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        import_sample(existing, client=client)


def test_hinglish_requires_explicit_local_source_and_is_separately_manifested(tmp_path):
    with pytest.raises(ValueError, match="requires --hinglish-file"):
        import_sample(tmp_path / "missing", languages=("hinglish",), client=FakeClient({}))
    source = tmp_path / "hinglish.txt"
    source.write_bytes(b"Yeh ek Hinglish sentence hai jo corpus ke liye kaafi lamba hai.\n"
                       b"This is another Hinglish sentence jo kaafi lamba hai.\n")
    manifest = import_sample(
        tmp_path / "raw", languages=("hinglish",), hinglish_file=source,
        max_scan_lines_per_shard=10, max_documents_per_language=10,
        client=FakeClient({}),
    )
    assert manifest["document_counts"] == {"hinglish": 2}
    record = manifest["imported"][0]["sources"][0]
    assert record["rights_status"] == "requires_user_review_and_attestation"
    assert record["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["training_approval"] == "NOT_APPROVED"


def test_malformed_utf8_and_short_lines_are_rejected(tmp_path):
    source = [b"\xff\xfe\n", b"tiny\n"] + rows("Valid document", 3)
    docs, stats = reservoir_sample(iter(source), max_scan_lines=10, max_documents=10, seed=1)
    assert len(docs) == 3
    assert stats["rejected_lines"] == 2
