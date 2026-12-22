"""Data models for recordings, transcripts, meetings, and templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class AudioDeviceInfo:
    """Represents a Windows audio input or WASAPI loopback device."""

    index: int
    name: str
    is_loopback: bool
    channels: int
    default_sample_rate: int
    host_api: str = "WASAPI"

    @property
    def display_name(self) -> str:
        tag = "[系统回环]" if self.is_loopback else "[麦克风]"
        return f"{tag} {self.name}"


@dataclass
class TranscriptSegment:
    """A single speaker-attributed speech segment."""

    start: float
    end: float
    speaker: str
    text: str
    track: str = "mixed"  # "mic", "system", "mixed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            speaker=str(data.get("speaker", "发言人A")),
            text=str(data.get("text", "")),
            track=str(data.get("track", "mixed")),
        )


@dataclass
class MeetingRecord:
    """Persistent record of a meeting session."""

    meeting_id: str
    title: str
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    duration_seconds: float = 0.0
    source_mode: str = "dual"  # "dual", "mic", "system", "import"
    mic_audio_path: str = ""
    system_audio_path: str = ""
    mixed_audio_path: str = ""
    segments: list[TranscriptSegment] = field(default_factory=list)
    speaker_aliases: dict[str, str] = field(default_factory=dict)
    speaker_embeddings: dict[str, list[float]] = field(default_factory=dict)
    minutes_markdown: str = ""
    qa_history: list[dict[str, str]] = field(default_factory=list)
    template_id: str = "standard"
    llm_model_used: str = ""
    notes: str = ""
    markers: list[float] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    versions: list[dict] = field(default_factory=list)
    draft: bool = False
    tasks_initialized: bool = False
    # Research roles use stable speaker keys, never display names or voiceprints.
    project: str = ""
    advisors: list[str] = field(default_factory=list)

    @property
    def is_research(self) -> bool:
        return self.template_id == "research"

    def advisor_keys(self) -> list[str]:
        return [key for key in self.unique_speakers() if key in self.advisors] if self.is_research else []

    def advisor_names(self) -> list[str]:
        return [self.resolved_speaker(key) for key in self.advisor_keys()]

    def resolved_speaker(self, raw_speaker: str) -> str:
        """Return renamed speaker alias if set, otherwise raw speaker name."""
        alias = self.speaker_aliases.get(raw_speaker, "").strip()
        return alias if alias else raw_speaker

    def unique_speakers(self) -> list[str]:
        """Return ordered unique raw speaker labels."""
        seen: list[str] = []
        for seg in self.segments:
            if seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen

    def format_transcript_text(self, include_timestamps: bool = True, *, include_roles: bool = False) -> str:
        """Render full speaker-labeled transcript text."""
        lines: list[str] = []
        for seg in self.segments:
            speaker = self.resolved_speaker(seg.speaker)
            if include_roles and self.is_research and seg.speaker in self.advisors:
                speaker += "（导师）"
            if include_timestamps:
                ts = f"{format_timestamp(seg.start)} - {format_timestamp(seg.end)}"
                lines.append(f"[{ts}] {speaker}：{seg.text}")
            else:
                lines.append(f"{speaker}：{seg.text}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id,
            "title": self.title,
            "created_at": self.created_at,
            "duration_seconds": self.duration_seconds,
            "source_mode": self.source_mode,
            "mic_audio_path": self.mic_audio_path,
            "system_audio_path": self.system_audio_path,
            "mixed_audio_path": self.mixed_audio_path,
            "segments": [s.to_dict() for s in self.segments],
            "speaker_aliases": self.speaker_aliases,
            "speaker_embeddings": self.speaker_embeddings,
            "minutes_markdown": self.minutes_markdown,
            "qa_history": self.qa_history,
            "template_id": self.template_id,
            "llm_model_used": self.llm_model_used,
            "notes": self.notes,
            "markers": self.markers,
            "tasks": self.tasks,
            "versions": self.versions,
            "draft": self.draft,
            "tasks_initialized": self.tasks_initialized,
            "project": self.project,
            "advisors": list(self.advisors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeetingRecord":
        raw_embs = data.get("speaker_embeddings", {})
        embs = {
            str(k): [float(x) for x in v]
            for k, v in raw_embs.items()
            if isinstance(v, list) and v
        }
        raw_qa = data.get("qa_history", [])
        qa = [
            {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
            for m in raw_qa
            if isinstance(m, dict) and m.get("role") and m.get("content")
        ]
        return cls(
            meeting_id=str(data.get("meeting_id", "")),
            title=str(data.get("title", "未命名会议")),
            created_at=str(data.get("created_at", "")),
            duration_seconds=float(data.get("duration_seconds", 0.0)),
            source_mode=str(data.get("source_mode", "dual")),
            mic_audio_path=str(data.get("mic_audio_path", "")),
            system_audio_path=str(data.get("system_audio_path", "")),
            mixed_audio_path=str(data.get("mixed_audio_path", "")),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
            speaker_aliases=dict(data.get("speaker_aliases", {})),
            speaker_embeddings=embs,
            minutes_markdown=str(data.get("minutes_markdown", "")),
            qa_history=qa,
            template_id=str(data.get("template_id", "standard")),
            llm_model_used=str(data.get("llm_model_used", "")),
            notes=str(data.get("notes", "")),
            markers=[float(x) for x in data.get("markers", []) if isinstance(x, (int, float)) and 0 <= x < 1e9],
            tasks=[t for t in data.get("tasks", []) if isinstance(t, dict) and t.get("text")],
            versions=[v for v in data.get("versions", []) if isinstance(v, dict) and "md" in v][-10:],
            draft=bool(data.get("draft", False)),
            tasks_initialized=bool(data.get("tasks_initialized", False)),
            project=str(data.get("project") or "").strip(),
            advisors=[s for s in data["advisors"] if isinstance(s,str) and s]
            if isinstance(data.get("advisors"), list) else [],
        )


@dataclass
class SummaryTemplate:
    """Meeting minutes prompt template."""

    id: str
    name: str
    description: str
    system_prompt: str
    user_prompt_template: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"
