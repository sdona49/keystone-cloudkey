"""Install-time: place the prebuilt tag index under this host's cache name and build the prototype cache."""
import asyncio, shutil, sys
from pathlib import Path
from keystone.config import load_config
from keystone.embedder import ClipOnnxEmbedder
from keystone.ram_tags import RamTagVocabulary
from keystone.semantic_search import SemanticTagIndex
async def main():
    cfg = load_config("/etc/keystone/config.yaml"); e = ClipOnnxEmbedder(cfg.embeddings)
    index = SemanticTagIndex(RamTagVocabulary(), e, cache_dir=Path(cfg.embeddings.model_dir))
    shutil.copy("/var/lib/keystone/tags.npz", index._cache_path(sorted(index.vocab.tags)))
    await index.prepare(); print(index.status(), e._vision_sess and e._vision_sess.get_providers())
asyncio.run(main())
