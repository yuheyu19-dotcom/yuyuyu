"""Local file storage for meeting recordings, transcripts, and minutes."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from app.models import MeetingRecord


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
        return self.base_dir / meeting_id

    def save_meeting(self, record: MeetingRecord) -> Path:
        folder = self.meeting_dir(record.meeting_id)
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "meeting.json"
        meta_path.write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Also keep human-readable transcript & minutes synced inside the meeting folder
        if record.segments:
            (folder / "transcript.txt").write_text(
                record.format_transcript_text(include_timestamps=True),
                encoding="utf-8",
            )
        if record.minutes_markdown.strip():
            (folder / "minutes.md").write_text(
                record.minutes_markdown,
                encoding="utf-8",
            )
        return meta_path

    def load_meeting(self, meeting_id: str) -> MeetingRecord | None:
        meta_path = self.meeting_dir(meeting_id) / "meeting.json"
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return MeetingRecord.from_dict(data)
        except Exception:
            return None

    def list_meetings(self) -> list[MeetingRecord]:
        """Return all stored meetings sorted newest-first."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        records: list[MeetingRecord] = []
        for entry in sorted(self.base_dir.iterdir(), reverse=True):
            if not entry.is_dir():
                continue
            meta_path = entry / "meeting.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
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
                    if p.exists() and p.is_file() and str(p.resolve()).startswith(str(folder.resolve())):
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
