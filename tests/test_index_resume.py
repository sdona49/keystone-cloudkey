"""An interrupted word index build continues where it stopped."""

import numpy as np
import pytest

from keystone.ram_tags import RamTagVocabulary
from keystone.semantic_search import SemanticTagIndex


class CountingEmbedder:
    model_name = "clip"
    dimensions = 8

    def __init__(self, fail_after=None):
        self.seen, self.fail_after = [], fail_after

    async def embed_texts_batch(self, texts, *, batch_size=128):
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise RuntimeError("power cut")
        self.seen.extend(texts)
        return [[float(len(t)), *(float(ord(c) % 7) + 1 for c in (t + "abcdefg")[:7])] for t in texts]


async def _interrupted(tmp_path):
    first = CountingEmbedder(fail_after=600)
    index = SemanticTagIndex(RamTagVocabulary(), first, cache_dir=tmp_path)
    with pytest.raises(RuntimeError):
        await index.prepare()
    (partial,) = tmp_path.glob("*.partial")
    return first, partial


async def test_build_resumes_after_an_interruption(tmp_path):
    first, partial = await _interrupted(tmp_path)
    # A power cut can also leave half a row and blocks of zeros behind.
    with partial.open("ab") as f:
        f.write(b"\0" * 16 * 3 + b"\1" * 5)

    second = CountingEmbedder()
    index = SemanticTagIndex(RamTagVocabulary(), second, cache_dir=tmp_path)
    assert await index.prepare()
    tags = sorted(index.vocab.tags)
    assert second.seen[: len(tags) - len(first.seen)] == tags[len(first.seen) :]
    assert not list(tmp_path.glob("*.partial"))

    whole = SemanticTagIndex(RamTagVocabulary(), CountingEmbedder())
    await whole.prepare()
    np.testing.assert_allclose(index._raw_mat, whole._raw_mat, atol=1e-3)


async def test_unwritable_cache_does_not_stop_the_build(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    index = SemanticTagIndex(RamTagVocabulary(), CountingEmbedder(), cache_dir=blocked)
    assert await index.prepare()


def test_failed_write_leaves_a_gap_that_is_rebuilt(tmp_path):
    index = SemanticTagIndex(RamTagVocabulary(), CountingEmbedder(), cache_dir=tmp_path)
    path, rows = tmp_path / "x.partial", np.ones((4, 8), dtype=np.float32)
    index._save_partial_sync(path, 0, rows)
    index._save_partial_sync(path, 8, rows)  # the write of rows 4-7 failed
    assert len(index._load_partial_sync(path, 100)) == 4
    assert path.stat().st_size == 4 * 8 * 2
