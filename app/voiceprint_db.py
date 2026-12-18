"""Local persistent voiceprint database using Alibaba 3D-Speaker ERes2Net embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


MAX_SAMPLES_PER_PROFILE = 8


@dataclass
class VoiceprintProfile:
    """Stored voiceprint identity for a known person."""

    name: str
    centroid: list[float]
    samples: list[list[float]] = field(default_factory=list)
    updated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    note: str = ""

    @property
    def sample_count(self) -> int:
        return max(1, len(self.samples))

    def centroid_array(self) -> np.ndarray:
        arr = np.asarray(self.centroid, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-8 else arr

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "centroid": self.centroid,
            "samples": self.samples,
            "updated_at": self.updated_at,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VoiceprintProfile":
        return cls(
            name=str(data.get("name", "")).strip(),
            centroid=[float(x) for x in data.get("centroid", [])],
            samples=[[float(x) for x in s] for s in data.get("samples", [])],
            updated_at=str(data.get("updated_at", "")),
            note=str(data.get("note", "")),
        )


def _normalize(vec: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < 1e-8 or not np.isfinite(n):
        raise ValueError("无效的声纹向量")
    return arr / n


class VoiceprintDB:
    """Manages local known-speaker voiceprints for automatic real-name recognition."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.profiles: list[VoiceprintProfile] = []
        self.load()

    def load(self) -> None:
        if not self.db_path.exists():
            self.profiles = []
            return
        try:
            raw = json.loads(self.db_path.read_text(encoding="utf-8"))
            self.profiles = [
                VoiceprintProfile.from_dict(p)
                for p in raw.get("profiles", [])
                if p.get("name") and p.get("centroid")
            ]
        except Exception:
            self.profiles = []

    def save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"profiles": [p.to_dict() for p in self.profiles]}
        self.db_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def count(self) -> int:
        return len(self.profiles)

    def get(self, name: str) -> VoiceprintProfile | None:
        clean = name.strip()
        for p in self.profiles:
            if p.name == clean:
                return p
        return None

    def enroll_embedding(
        self,
        name: str,
        embedding: np.ndarray | list[float],
        note: str = "",
    ) -> VoiceprintProfile:
        """Enroll or update a speaker profile by appending a normalized voiceprint vector."""
        clean = name.strip()
        if not clean:
            raise ValueError("发言人名称不能为空")
        vec = _normalize(embedding)
        vec_list = [round(float(x), 6) for x in vec.tolist()]

        existing = self.get(clean)
        if existing is not None:
            samples = list(existing.samples) if existing.samples else [existing.centroid]
            # Avoid adding nearly identical duplicate sample (e.g. re-clicking save on same meeting)
            is_dup = any(float(np.dot(_normalize(s), vec)) > 0.985 for s in samples)
            if not is_dup:
                samples.append(vec_list)
                if len(samples) > MAX_SAMPLES_PER_PROFILE:
                    samples = samples[-MAX_SAMPLES_PER_PROFILE:]
            mean_vec = _normalize(np.mean([_normalize(s) for s in samples], axis=0))
            existing.samples = samples
            existing.centroid = [round(float(x), 6) for x in mean_vec.tolist()]
            existing.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if note:
                existing.note = note
            self.save()
            return existing

        profile = VoiceprintProfile(
            name=clean,
            centroid=vec_list,
            samples=[vec_list],
            note=note,
        )
        self.profiles.append(profile)
        self.save()
        return profile

    def rename_profile(self, old_name: str, new_name: str) -> bool:
        clean_new = new_name.strip()
        if not clean_new or old_name == clean_new:
            return False
        src = self.get(old_name)
        if src is None:
            return False
        dst = self.get(clean_new)
        if dst is not None:
            # Merge samples into target profile
            for sample in src.samples or [src.centroid]:
                self.enroll_embedding(clean_new, sample)
            self.delete_profile(old_name)
            return True
        src.name = clean_new
        src.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.save()
        return True

    def delete_profile(self, name: str) -> bool:
        before = len(self.profiles)
        self.profiles = [p for p in self.profiles if p.name != name]
        if len(self.profiles) != before:
            self.save()
            return True
        return False

    def match_clusters(
        self,
        cluster_centroids: dict[int, np.ndarray],
        threshold: float = 0.48,
    ) -> dict[int, tuple[str, float]]:
        """Greedily match meeting speaker clusters 1-to-1 against known voiceprints.

        Uses highest-similarity-first 1-to-1 assignment so two distinct speakers in
        the same meeting will not both be assigned the same known person's name.
        """
        if not self.profiles or not cluster_centroids:
            return {}

        candidates: list[tuple[float, int, str]] = []
        for cid, vec in cluster_centroids.items():
            try:
                norm_vec = _normalize(vec)
            except ValueError:
                continue
            for prof in self.profiles:
                p_vec = prof.centroid_array()
                if p_vec.shape != norm_vec.shape:
                    continue
                # Score against centroid and best individual sample for robustness
                sim_c = float(np.dot(norm_vec, p_vec))
                best_s = sim_c
                if prof.samples:
                    for s in prof.samples:
                        sv = _normalize(s)
                        if sv.shape == norm_vec.shape:
                            best_s = max(best_s, float(np.dot(norm_vec, sv)))
                score = 0.65 * sim_c + 0.35 * best_s
                if score >= threshold:
                    candidates.append((score, cid, prof.name))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched: dict[int, tuple[str, float]] = {}
        used_names: set[str] = set()
        for score, cid, name in candidates:
            if cid in matched or name in used_names:
                continue
            matched[cid] = (name, round(score, 3))
            used_names.add(name)
        return matched
