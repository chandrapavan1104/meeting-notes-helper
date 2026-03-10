"""Meeting storage: filesystem CRUD for meeting folders, transcripts, summaries."""
from __future__ import annotations

import json
import os
import re
import threading
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:30]


@dataclass
class Meeting:
    id: str
    title: str
    start_time: datetime
    folder: Path
    audio_devices: dict
    end_time: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    summary_file: Optional[Path] = None

    @property
    def transcript_file(self) -> Path:
        return self.folder / "transcript.md"

    @property
    def wav_file(self) -> Path:
        return self.folder / "recording.wav"

    @property
    def meta_file(self) -> Path:
        return self.folder / "meta.json"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": self.duration_seconds,
            "folder": str(self.folder),
            "audio_devices": self.audio_devices,
            "summary_file": str(self.summary_file) if self.summary_file else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Meeting":
        return cls(
            id=data["id"],
            title=data["title"],
            start_time=datetime.fromisoformat(data["start_time"]),
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
            duration_seconds=data.get("duration_seconds"),
            folder=Path(data["folder"]),
            audio_devices=data.get("audio_devices", {}),
            summary_file=Path(data["summary_file"]) if data.get("summary_file") else None,
        )


class MeetingStorage:
    def __init__(self, base_dir: str | Path = "~/meeting-notes"):
        self.base_dir = Path(base_dir).expanduser()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.Lock] = {}

    def _get_lock(self, meeting_id: str) -> threading.Lock:
        if meeting_id not in self._locks:
            self._locks[meeting_id] = threading.Lock()
        return self._locks[meeting_id]

    def create_meeting(self, title: str, audio_devices: dict) -> Meeting:
        now = datetime.now()
        meeting_id = now.strftime("%Y%m%d_%H%M%S")
        slug = _slugify(title)
        folder_name = f"{meeting_id}_{slug}" if slug else meeting_id
        folder = self.base_dir / folder_name
        folder.mkdir(parents=True, exist_ok=True)

        meeting = Meeting(
            id=meeting_id,
            title=title,
            start_time=now,
            folder=folder,
            audio_devices=audio_devices,
        )
        self._write_meta(meeting)
        return meeting

    def _write_meta(self, meeting: Meeting) -> None:
        meta_path = meeting.meta_file
        tmp_fd, tmp_path = tempfile.mkstemp(dir=meeting.folder, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w") as f:
                json.dump(meeting.to_dict(), f, indent=2)
            os.rename(tmp_path, meta_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def save_transcript_line(self, meeting: Meeting, line: str) -> None:
        with self._get_lock(meeting.id):
            with open(meeting.transcript_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def finalize_meeting(self, meeting: Meeting, end_time: datetime) -> None:
        meeting.end_time = end_time
        meeting.duration_seconds = (end_time - meeting.start_time).total_seconds()

        # Prepend header to transcript atomically
        header = self._build_transcript_header(meeting)
        transcript_path = meeting.transcript_file
        existing_body = ""
        if transcript_path.exists():
            existing_body = transcript_path.read_text(encoding="utf-8")

        tmp_fd, tmp_path = tempfile.mkstemp(dir=meeting.folder, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                f.write(header)
                if existing_body:
                    f.write("\n")
                    f.write(existing_body)
            os.rename(tmp_path, transcript_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        self._write_meta(meeting)

    def _build_transcript_header(self, meeting: Meeting) -> str:
        duration_str = ""
        if meeting.duration_seconds is not None:
            mins = int(meeting.duration_seconds // 60)
            secs = int(meeting.duration_seconds % 60)
            duration_str = f"{mins}m {secs}s"

        lines = [
            f"# Meeting Transcript",
            f"**Title:** {meeting.title}",
            f"**Date:** {meeting.start_time.strftime('%Y-%m-%d')}",
            f"**Started:** {meeting.start_time.strftime('%H:%M:%S')}",
        ]
        if meeting.end_time:
            lines.append(f"**Ended:** {meeting.end_time.strftime('%H:%M:%S')}")
        if duration_str:
            lines.append(f"**Duration:** {duration_str}")
        lines.append("")
        lines.append("---")
        lines.append("")
        return "\n".join(lines)

    def save_summary(self, meeting: Meeting, summary_markdown: str) -> Path:
        summary_path = meeting.folder / "summary.md"
        summary_path.write_text(summary_markdown, encoding="utf-8")
        meeting.summary_file = summary_path
        self._write_meta(meeting)
        return summary_path

    def get_latest_meeting(self) -> Optional[Meeting]:
        meetings = self.list_meetings(limit=1)
        return meetings[0] if meetings else None

    def list_meetings(self, limit: int = 20) -> list[Meeting]:
        meetings = []
        for folder in sorted(self.base_dir.iterdir(), reverse=True):
            if not folder.is_dir():
                continue
            meta_path = folder / "meta.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                meetings.append(Meeting.from_dict(data))
            except (json.JSONDecodeError, KeyError):
                continue
            if len(meetings) >= limit:
                break
        return meetings

    def get_meeting(self, meeting_id: str) -> Optional[Meeting]:
        for folder in self.base_dir.iterdir():
            if not folder.is_dir():
                continue
            if not folder.name.startswith(meeting_id):
                continue
            meta_path = folder / "meta.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                return Meeting.from_dict(data)
            except (json.JSONDecodeError, KeyError):
                continue
        return None

    def read_transcript(self, meeting: Meeting) -> str:
        if not meeting.transcript_file.exists():
            return ""
        return meeting.transcript_file.read_text(encoding="utf-8")

    def read_summary(self, meeting: Meeting) -> Optional[str]:
        summary_path = meeting.folder / "summary.md"
        if not summary_path.exists():
            return None
        return summary_path.read_text(encoding="utf-8")
