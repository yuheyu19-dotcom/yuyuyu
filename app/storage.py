"""Local file storage for meeting recordings, transcripts, and minutes."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from app.models import MeetingRecord


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class MeetingStorage:
    """Manages persistent local folders for each meeting session."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_meeting_folder(self, title: str | None = None) -> tuple[str, Path, str]:
        """Allocate a new unique meeting_id and folder."""
        now = datetime.now()
        stamp = now.strftime("%Y%m%d_%H%M%S")
        clean_title = (title or "").strip() or f"会议记录_{now.strftime('%m%d_%H%M')}"
        safe_slug = re.sub(r'[\\/:*?"<>|\s]+', "_", clean_title)[:32].strip("_") or "meeting"
        meeting_id = f"{stamp}_{safe_slug}"
        folder = self.base_dir / meeting_id
        suffix = 1
        while folder.exists():
            meeting_id = f"{stamp}_{safe_slug}_{suffix}"
            folder = self.base_dir / meeting_id
            suffix += 1
        folder.mkdir(parents=True, exist_ok=True)
        return meeting_id, folder, clean_title

    def meeting_dir(self, meeting_id: str) -> Path:
        if not meeting_id or Path(meeting_id).name != meeting_id or meeting_id in {".", ".."}:
            raise ValueError("会议编号无效")
        return self.base_dir / meeting_id

    def save_meeting(self, record: MeetingRecord, *, sync_all=False) -> Path:
        folder = self.meeting_dir(record.meeting_id)
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "meeting.json"
        previous = self.load_meeting(record.meeting_id)
        if (
            previous
            and previous.minutes_markdown.strip()
            and previous.minutes_markdown != record.minutes_markdown
        ):
            record.versions = (
                previous.versions
                + [
                    {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "md": previous.minutes_markdown,
                        "model": previous.llm_model_used,
                        "template_id": previous.template_id,
                        "project": previous.project,
                        "advisors": previous.advisors,

                    }
                ]
            )[-10:]
        atomic_text(meta_path, json.dumps(record.to_dict(), ensure_ascii=False, indent=2))
        for name, text in (
            ("transcript.txt", record.format_transcript_text()),
            ("minutes.md", record.minutes_markdown),
        ):
            if text.strip():
                # Avoid rewriting a long transcript or locked sidecar on a task-only change.
                if not sync_all and previous and (folder / name).is_file():
                    old = (
                        previous.format_transcript_text()
                        if name == "transcript.txt"
                        else previous.minutes_markdown
                    )
                    if old == text:
                        continue
                atomic_text(folder / name, text)
            elif sync_all or (
                previous and (previous.segments if name == "transcript.txt" else previous.minutes_markdown)
            ):
                (folder / name).unlink(missing_ok=True)
        return meta_path

    def load_meeting(self, meeting_id: str) -> MeetingRecord | None:
        meta_path = self.meeting_dir(meeting_id) / "meeting.json"
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            data["meeting_id"] = meeting_id
            return MeetingRecord.from_dict(data)
        except Exception:
            return None

    def list_meetings(self) -> list[MeetingRecord]:
        """Return all stored meetings sorted newest-first."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        records: list[MeetingRecord] = []
        for entry in sorted(self.base_dir.iterdir(), reverse=True):
            if not entry.is_dir() or entry.is_symlink():
                continue
            meta_path = entry / "meeting.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                data["meeting_id"] = entry.name
                records.append(MeetingRecord.from_dict(data))
            except Exception:
                continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def delete_meeting(self, meeting_id: str) -> None:
        folder = self.meeting_dir(meeting_id)
        if folder.exists() and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)

    def delete_meeting_audio(self, record: MeetingRecord) -> int:
        """Delete raw audio files for a meeting while preserving documents, transcript & voiceprints."""
        freed_bytes = 0
        folder = self.meeting_dir(record.meeting_id)
        candidates: set[Path] = set()
        for raw_path in (record.mic_audio_path, record.system_audio_path, record.mixed_audio_path):
            if raw_path:
                p = Path(raw_path)
                # Only delete files residing inside this meeting folder (safety guard)
                try:
                    if p.exists() and p.is_file() and p.resolve().is_relative_to(folder.resolve()):
                        candidates.add(p)
                except Exception:
                    continue

        for p in candidates:
            try:
                freed_bytes += p.stat().st_size
                p.unlink(missing_ok=True)
            except Exception:
                continue

        record.mic_audio_path = ""
        record.system_audio_path = ""
        record.mixed_audio_path = ""
        self.save_meeting(record)
        return freed_bytes
