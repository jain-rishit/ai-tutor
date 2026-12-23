"""One immutable JSON / NumPy pair per upload, published with a directory rename."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from . import config as C
from . import llm


@dataclass
class Topic:
    chunks: list[dict]
    vectors: np.ndarray
    sound: bool


def model_key():
    return "fake" if C.FAKE_MODELS else C.EMBED_MODEL


def save(topic: Topic) -> str:
    topic_id = uuid4().hex
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=C.DATA_DIR) as temp:
        path = Path(temp)
        metadata = {"model": model_key(), "chunks": topic.chunks, "sound": topic.sound}
        (path / "chunks.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf8"
        )
        np.save(path / "vectors.npy", topic.vectors, allow_pickle=False)
        path.rename(C.DATA_DIR / topic_id)
    return topic_id


def load(topic_id: str) -> Topic:
    if not re.fullmatch(r"[a-zA-Z0-9]{1,64}", topic_id):
        raise ValueError("Invalid topicId.")
    folder = C.DATA_DIR / topic_id
    metadata = json.loads((folder / "chunks.json").read_text(encoding="utf8"))
    if metadata["model"] != model_key():
        raise llm.ModelError("The embedding model changed. Upload the chapter again.")
    vectors = np.load(folder / "vectors.npy", allow_pickle=False)
    return Topic(metadata["chunks"], vectors, metadata["sound"])
