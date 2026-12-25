"""Local file storage for meeting recordings, transcripts, and minutes."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta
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

    def resolve_meeting_audio(self, record: MeetingRecord) -> Path | None:
        """Return an existing playable audio file path for a meeting, if kept inside its folder."""
        folder = self.meeting_dir(record.meeting_id)
        for raw_path in (record.mixed_audio_path, record.mic_audio_path, record.system_audio_path):
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.is_absolute():
                p = folder / p
            try:
                if p.exists() and p.is_file() and p.resolve().is_relative_to(folder.resolve()):
                    return p
            except Exception:
                continue
        return None

    def cleanup_expired_audio(self, keep_days: int) -> int:
        """Delete kept compressed audio files older than keep_days (when keep_days > 0). Returns deleted count."""
        if keep_days <= 0:
            return 0
        cutoff = datetime.now() - timedelta(days=keep_days)
        cleaned = 0
        for rec in self.list_meetings():
            audio_file = self.resolve_meeting_audio(rec)
            if audio_file is None:
                continue
            try:
                ref_time = datetime.strptime(rec.created_at[:19], "%Y-%m-%d %H:%M:%S")
            except (ValueError, TypeError):
                try:
                    ref_time = datetime.fromtimestamp(audio_file.stat().st_mtime)
                except OSError:
                    continue
            if ref_time < cutoff:
                self.delete_meeting_audio(rec)
                cleaned += 1
        return cleaned

    def export_backup_zip(
        self,
        zip_path: str | Path,
        extra_files: dict[str, Path] | None = None,
        include_audio: bool = False,
    ) -> tuple[int, int]:
        """Export meetings (with captures) and optional shared JSON files to a ZIP archive.

        Never includes config.json or API keys. Returns (meeting_count, total_file_count).
        """
        target = Path(zip_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        audio_exts = {".wav", ".m4a", ".mp3", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mkv", ".webm"}
        meetings = 0
        files = 0
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            manifest = {
                "format": "local-meeting-minutes-backup-v1",
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "include_audio": bool(include_audio),
            }
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for entry in sorted(self.base_dir.iterdir()):
                if not entry.is_dir() or entry.is_symlink() or not (entry / "meeting.json").is_file():
                    continue
                meetings += 1
                for sub in sorted(entry.rglob("*")):
                    if not sub.is_file() or sub.is_symlink():
                        continue
                    if not include_audio and sub.suffix.lower() in audio_exts:
                        continue
                    rel = sub.relative_to(self.base_dir).as_posix()
                    zf.write(sub, arcname=f"meetings/{rel}")
                    files += 1
            for arc_name, src_path in (extra_files or {}).items():
                if src_path and src_path.is_file():
                    safe_name = Path(arc_name).name
                    if safe_name.lower() == "config.json":
                        continue
                    zf.write(src_path, arcname=f"shared/{safe_name}")
                    files += 1
        return meetings, files

    def import_backup_zip(
        self,
        zip_path: str | Path,
        extra_targets: dict[str, Path] | None = None,
    ) -> dict[str, int]:
        """Safely restore meetings and shared data from a backup ZIP without overwriting existing meetings."""
        src = Path(zip_path)
        if not src.is_file():
            raise FileNotFoundError(f"找不到备份文件：{src}")
        stats = {"meetings_added": 0, "meetings_skipped": 0, "shared_restored": 0}
        self.base_dir.mkdir(parents=True, exist_ok=True)
        resolved_base = self.base_dir.resolve()
        extra_map = {Path(k).name: v for k, v in (extra_targets or {}).items()}
        existing_ids = {p.name for p in self.base_dir.iterdir() if p.is_dir()}
        added_ids: set[str] = set()
        skipped_ids: set[str] = set()

        with zipfile.ZipFile(src, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                raw_name = info.filename.replace("\\", "/")
                parts = [p for p in raw_name.split("/") if p]
                if not parts or any(p in (".", "..") for p in parts) or ":" in raw_name:
                    continue
                if parts[0] == "meetings" and len(parts) >= 3:
                    mid = parts[1]
                    if mid in existing_ids:
                        skipped_ids.add(mid)
                        continue
                    rel_parts = parts[2:]
                    dest = (self.base_dir / mid / Path(*rel_parts)).resolve()
                    if not dest.is_relative_to(resolved_base):
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(info))
                    added_ids.add(mid)
                elif parts[0] == "shared" and len(parts) == 2:
                    fname = parts[1]
                    target_path = extra_map.get(fname)
                    if target_path is None:
                        continue
                    data = zf.read(info)
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    if fname == "glossary.json" and target_path.exists():
                        # Merge glossary terms and replacements instead of clobbering
                        try:
                            cur = json.loads(target_path.read_text(encoding="utf-8"))
                            inc = json.loads(data.decode("utf-8"))
                            terms = list(dict.fromkeys([*(cur.get("terms") or []), *(inc.get("terms") or [])]))
                            reps = dict(inc.get("replacements") or {})
                            reps.update(cur.get("replacements") or {})
                            atomic_text(
                                target_path,
                                json.dumps({"terms": terms, "replacements": reps}, ensure_ascii=False, indent=2),
                            )
                            stats["shared_restored"] += 1
                            continue
                        except Exception:
                            pass
                    if not target_path.exists():
                        target_path.write_bytes(data)
                        stats["shared_restored"] += 1
        stats["meetings_added"] = len(added_ids)
        stats["meetings_skipped"] = len(skipped_ids)
        return stats
