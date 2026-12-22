"""Custom hotwords glossary and deterministic ASR homophone correction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.storage import atomic_text


DEFAULT_REPLACEMENTS: dict[str, str] = {
    "会议既要": "会议纪要",
    "会议机要": "会议纪要",
    "纪要文档": "纪要文档",
}


@dataclass
class Glossary:
    """Stores domain hotwords/proper nouns and exact ASR typo replacement rules."""

    terms: list[str] = field(default_factory=list)
    replacements: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_REPLACEMENTS))

    @classmethod
    def load(cls, path: str | Path) -> "Glossary":
        p = Path(path)
        if not p.exists():
            g = cls()
            g.save(p)
            return g
        try:
            raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
            terms = [str(t).strip() for t in raw.get("terms", []) if str(t).strip()]
            reps = {
                str(k).strip(): str(v).strip()
                for k, v in raw.get("replacements", {}).items()
                if str(k).strip() and str(v).strip()
            }
            return cls(terms=terms, replacements=reps)
        except Exception:
            return cls()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "terms": self.terms,
            "replacements": self.replacements,
        }
        atomic_text(p,json.dumps(payload, ensure_ascii=False, indent=2))

    def apply_to_text(self, text: str) -> str:
        """Apply explicit typo replacement rules (longest key first) to recognized text."""
        if not text or not self.replacements:
            return text
        out = text
        # Longest keys first to avoid partial shadowing
        for wrong in sorted(self.replacements.keys(), key=len, reverse=True):
            right = self.replacements[wrong]
            if wrong == right:
                continue
            # Case-insensitive replacement for ASCII terms, exact for Chinese
            if wrong.isascii():
                out = re.sub(re.escape(wrong), right, out, flags=re.IGNORECASE)
            else:
                out = out.replace(wrong, right)
        return out

    def format_for_prompt(self) -> str:
        """Build a concise glossary instruction block to inject into LLM prompts."""
        lines: list[str] = []
        if self.terms:
            lines.append("专有名词/人名/项目热词：" + "、".join(self.terms))
        if self.replacements:
            pairs = [
                f"「{k}」→「{v}」"
                for k, v in self.replacements.items()
                if k != v
            ]
            if pairs:
                lines.append("常见同音误识别纠错参考：" + "；".join(pairs))
        if not lines:
            return ""
        return (
            "【热词与专有名词参考（若逐字稿中存在同音/谐音误识别，请自动修正为以下规范写法）】\n"
            + "\n".join(lines)
            + "\n"
        )
