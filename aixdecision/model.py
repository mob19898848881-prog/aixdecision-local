# SPDX-License-Identifier: Apache-2.0
"""Load the frozen aiXdecision-261115 inference settings and check model files."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    path: Path
    letter_ids: tuple[int, ...]
    temperatures: dict[str, float]
    group_size: int
    finalists_per_group: int
    residual: float
    max_positions: int
    weight_sha256_verified: bool


def load_profile(path: Path, verify_weights: bool) -> Profile:
    manifest = json.loads(Path(__file__).with_name("MODEL_FILES.json").read_text())
    for name, expected in manifest["files"].items():
        artifact = path / name
        if artifact.stat().st_size != expected["bytes"]:
            raise ValueError(f"Size mismatch for {name}")
        if name == "model.safetensors" and not verify_weights:
            continue
        with artifact.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected["sha256"]:
            raise ValueError(f"SHA256 mismatch for {name}")

    model = json.loads((path / "config.json").read_text())
    if model["jev_prompt_attention"] != "bidirectional":
        raise ValueError("Expected the aiXdecision bidirectional prompt configuration")
    return Profile(
        name=manifest["model_name"],
        path=path,
        letter_ids=tuple(range(32, 58)),  # DecisionService checks A–Z against the tokenizer at startup.
        temperatures={"predicate": 1.5, "choice": 1.3, "score": 1.3},
        group_size=25,
        finalists_per_group=3,
        residual=0.001,
        max_positions=model["text_config"]["max_position_embeddings"],
        weight_sha256_verified=verify_weights,
    )
