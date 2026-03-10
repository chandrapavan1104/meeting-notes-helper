"""Click CLI — entry point for the `notes` command."""
from __future__ import annotations

import json
import os
import signal
import sys
import time
import threading
from datetime import datetime
from pathlib import Path

import click
from dotenv import load_dotenv

load_dotenv()

PID_FILE = Path("/tmp/meeting-notes.pid")
STATE_FILE = Path("/tmp/meeting-notes-state.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stale_pid_cleanup() -> None:
    """Remove PID/state files if the recorded process is no longer running."""
    if not PID_FILE.exists():
        return
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)  # 0 = just check existence
    except ProcessLookupError:
        PID_FILE.unlink(missing_ok=True)
        STATE_FILE.unlink(missing_ok=True)
    except ValueError:
        PID_FILE.unlink(missing_ok=True)
        STATE_FILE.unlink(missing_ok=True)


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """Meeting Notes Helper — capture, transcribe, summarize."""
    pass


# ---------------------------------------------------------------------------
# notes start
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--title", "-t", default=None, help="Meeting title")
@click.option(
    "--blackhole-device", default="BlackHole 2ch", show_default=True,
    help="Name of BlackHole audio device",
)
@click.option("--mic-device", default=None, help="Microphone device name (default: system default)")
@click.option(
    "--model", default="base.en", show_default=True,
    type=click.Choice(["tiny.en", "base.en", "small.en", "medium.en", "large-v3"]),
    help="Whisper model size",
)
@click.option("--no-system-audio", is_flag=True, help="Mic only — no BlackHole required")
@click.option("--list-devices", is_flag=True, help="Print audio devices and exit")
def start(title, blackhole_device, mic_device, model, no_system_audio, list_devices):
    """Start recording a meeting. Run 'notes stop' (or Ctrl+C) to stop."""
    from .audio import AudioCapture, DeviceNotFoundError
    from .storage import MeetingStorage
    from .transcribe import WhisperTranscriber

    if list_devices:
        devices = AudioCapture.list_devices()
        click.echo("Available audio input devices:")
        for d in devices:
            if d["max_input_channels"] > 0:
                click.echo(f"  [{d['index']:2d}] {d['name']}  (ch={d['max_input_channels']})")
        return

    _stale_pid_cleanup()
    if PID_FILE.exists():
        click.echo("ERROR: A recording is already in progress. Run 'notes stop' first.", err=True)
        sys.exit(1)

    if title is None:
        title = f"Meeting {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    storage = MeetingStorage(
        base_dir=os.environ.get("MEETING_NOTES_DIR", "~/meeting-notes")
    )

    audio_devices = {
        "system": blackhole_device if not no_system_audio else None,
        "mic": mic_device or "default",
    }
    meeting = storage.create_meeting(title=title, audio_devices=audio_devices)

    click.echo(f"  Title : {title}")
    click.echo(f"  Folder: {meeting.folder}")
    click.echo(f"  Model : {model}")
    if not no_system_audio:
        click.echo(f"  Audio : {blackhole_device} + mic")
    else:
        click.echo("  Audio : mic only")
    click.echo("  Press Ctrl+C or run 'notes stop' to stop.\n")

    # Write IPC files
    PID_FILE.write_text(str(os.getpid()))
    STATE_FILE.write_text(json.dumps({
        "meeting_id": meeting.id,
        "folder": str(meeting.folder),
        "model": model,
    }))

    capture = AudioCapture(
        blackhole_device=None if no_system_audio else blackhole_device,
        mic_device=mic_device,
    )

    stop_event = threading.Event()

    def handle_stop(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    # Start audio capture
    try:
        capture.start(meeting.wav_file)
    except DeviceNotFoundError as e:
        click.echo(f"\nERROR: {e}", err=True)
        PID_FILE.unlink(missing_ok=True)
        STATE_FILE.unlink(missing_ok=True)
        sys.exit(1)
    except PermissionError as e:
        click.echo(f"\nERROR: {e}", err=True)
        PID_FILE.unlink(missing_ok=True)
        STATE_FILE.unlink(missing_ok=True)
        sys.exit(1)

    start_time = time.time()

    # Live timer loop
    try:
        while not stop_event.is_set():
            elapsed = time.time() - start_time
            click.echo(
                f"\r  Recording... [{_fmt_duration(elapsed)}]  (Ctrl+C or 'notes stop' to finish)",
                nl=False,
            )
            time.sleep(1.0)
    except Exception:
        pass

    click.echo()  # newline after timer
    click.echo("  Stopping audio capture...")
    capture.stop()

    end_time = datetime.now()
    storage.finalize_meeting(meeting, end_time)

    duration = (end_time - meeting.start_time).total_seconds()
    click.echo(f"  Duration: {_fmt_duration(duration)}")
    click.echo(f"  Audio saved to: {meeting.wav_file}")
    click.echo()

    # Transcribe
    click.echo("  Transcribing (this may take a minute)...")
    transcriber = WhisperTranscriber(
        model_size=os.environ.get("WHISPER_MODEL", model)
    )
    transcriber.load()

    if meeting.wav_file.exists() and meeting.wav_file.stat().st_size > 1000:
        segments = transcriber.transcribe_file(str(meeting.wav_file))
        for seg in segments:
            line = seg.to_markdown_line()
            storage.save_transcript_line(meeting, line)
            click.echo(f"  {line}")
    else:
        click.echo("  Warning: audio file is empty or missing — nothing to transcribe.", err=True)
        segments = []

    # Re-finalize to prepend header (transcript now has content)
    storage.finalize_meeting(meeting, end_time)

    # Clean up IPC
    PID_FILE.unlink(missing_ok=True)
    STATE_FILE.unlink(missing_ok=True)

    click.echo()
    click.echo(f"  Transcript saved: {meeting.transcript_file}")
    click.echo(f"  Lines: {len(segments)}")

    # Auto-generate and save summary if API key is available
    if segments and os.environ.get("OPENAI_API_KEY"):
        click.echo()
        click.echo("  Generating summary...")
        try:
            from .summarize import GPTSummarizer
            summarizer = GPTSummarizer()
            duration_minutes = (end_time - meeting.start_time).total_seconds() / 60
            transcript_body = storage.read_transcript(meeting)
            if "---\n" in transcript_body:
                transcript_body = transcript_body.split("---\n", 1)[-1].strip()
            summary_text = summarizer.summarize(
                transcript=transcript_body,
                title=meeting.title,
                duration_minutes=duration_minutes,
            )
            summary_path = storage.save_summary(meeting, summary_text)
            click.echo(f"  Summary saved: {summary_path}")
            click.echo()
            click.echo(summary_text)
        except Exception as e:
            click.echo(f"  Warning: summary failed ({e}). Run 'notes summary' manually.", err=True)
    elif not os.environ.get("OPENAI_API_KEY"):
        click.echo()
        click.echo("  Tip: set OPENAI_API_KEY in .env to auto-generate summaries.")


# ---------------------------------------------------------------------------
# notes stop
# ---------------------------------------------------------------------------

@cli.command()
def stop():
    """Stop the current recording."""
    _stale_pid_cleanup()
    if not PID_FILE.exists():
        click.echo("No recording in progress.", err=True)
        sys.exit(1)
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        click.echo(f"Stopping recording (PID {pid})...")
    except ProcessLookupError:
        click.echo("Recording process not found. Stale PID file removed.", err=True)
        PID_FILE.unlink(missing_ok=True)
        STATE_FILE.unlink(missing_ok=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# notes summary
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--id", "meeting_id", default=None, help="Meeting ID (default: most recent)")
@click.option("--print-only", is_flag=True, help="Print to terminal without saving")
def summary(meeting_id, print_only):
    """Generate an AI summary of a meeting using GPT."""
    from .storage import MeetingStorage
    from .summarize import GPTSummarizer

    storage = MeetingStorage(
        base_dir=os.environ.get("MEETING_NOTES_DIR", "~/meeting-notes")
    )

    if meeting_id:
        meeting = storage.get_meeting(meeting_id)
        if meeting is None:
            click.echo(f"Meeting '{meeting_id}' not found.", err=True)
            sys.exit(1)
    else:
        meeting = storage.get_latest_meeting()
        if meeting is None:
            click.echo("No meetings found. Run 'notes start' first.", err=True)
            sys.exit(1)

    transcript = storage.read_transcript(meeting)
    body = transcript
    # Strip the markdown header (everything before the first --- separator)
    if "---\n" in transcript:
        body = transcript.split("---\n", 1)[-1].strip()

    if not body:
        click.echo("Transcript is empty — nothing to summarize.", err=True)
        sys.exit(1)

    click.echo(f"Summarizing: {meeting.title}")
    click.echo("Calling OpenAI API...")

    try:
        summarizer = GPTSummarizer()
    except EnvironmentError as e:
        click.echo(f"ERROR: {e}", err=True)
        sys.exit(1)

    duration_minutes = None
    if meeting.duration_seconds:
        duration_minutes = meeting.duration_seconds / 60

    try:
        summary_text = summarizer.summarize(
            transcript=body,
            title=meeting.title,
            duration_minutes=duration_minutes,
        )
    except ConnectionError as e:
        click.echo(f"ERROR: {e}", err=True)
        sys.exit(1)

    click.echo()
    click.echo(summary_text)

    if not print_only:
        path = storage.save_summary(meeting, summary_text)
        click.echo()
        click.echo(f"Summary saved: {path}")


# ---------------------------------------------------------------------------
# notes list
# ---------------------------------------------------------------------------

@cli.command("help")
def help_command():
    """Show all available commands and usage examples."""
    click.echo("""
Meeting Notes Helper — capture, transcribe, and summarize meetings

COMMANDS
  notes start               Start recording (system audio + mic)
  notes start -t "Title"    Start with a custom title
  notes start --no-system-audio   Mic only (no BlackHole needed)
  notes start --model small.en    Use a larger Whisper model
  notes start --list-devices      Show available audio devices

  notes stop                Stop recording, transcribe, and auto-save summary

  notes summary             Re-generate summary for the latest meeting
  notes summary --id <id>   Generate summary for a specific meeting
  notes summary --print-only  Print summary without saving

  notes list                List recent meetings (shows transcript + summary status)
  notes list -n 20          Show last 20 meetings

  notes show                Show latest transcript
  notes show <id>           Show transcript for a specific meeting
  notes show --summary      Show latest summary
  notes show <id> --summary Show summary for a specific meeting

  notes help                Show this help message

QUICK ALIAS (add to ~/.zshrc)
  alias n="notes"

  n start -t "Standup"      Start recording
  n stop                    Stop and auto-summarize
  n list                    Browse meetings
  n show --summary          View latest summary

FILES
  Meetings are saved to:    ~/meeting-notes/<id>_<title>/
    transcript.md           Timestamped transcript
    summary.md              AI-generated summary
    recording.wav           Raw audio
    meta.json               Meeting metadata

SETUP
  Required (one-time):
    brew install --cask blackhole-2ch   (then reboot)
    Audio MIDI Setup → Multi-Output Device (BlackHole 2ch + Speakers)
    System Settings → Sound → Output → select Multi-Output Device
    Add OPENAI_API_KEY to .env
""")


@cli.command("list")
@click.option("--limit", "-n", default=10, show_default=True, help="Number of meetings to show")
def list_meetings(limit):
    """List recent meetings."""
    from .storage import MeetingStorage

    storage = MeetingStorage(
        base_dir=os.environ.get("MEETING_NOTES_DIR", "~/meeting-notes")
    )
    meetings = storage.list_meetings(limit=limit)

    if not meetings:
        click.echo("No meetings found.")
        return

    click.echo(f"{'ID':<18}  {'Title':<35}  {'Date':<19}  {'Duration':<10}  Summary")
    click.echo("-" * 95)
    for m in meetings:
        dur = _fmt_duration(m.duration_seconds) if m.duration_seconds else "-"
        has_summary = "yes" if (m.folder / "summary.md").exists() else "-"
        date_str = m.start_time.strftime("%Y-%m-%d %H:%M")
        click.echo(f"{m.id:<18}  {m.title[:35]:<35}  {date_str:<19}  {dur:<10}  {has_summary}")


# ---------------------------------------------------------------------------
# notes show
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("meeting_id", required=False)
@click.option("--summary", "show_summary", is_flag=True, help="Show summary instead of transcript")
def show(meeting_id, show_summary):
    """Show the transcript (or summary) of a meeting."""
    from .storage import MeetingStorage

    storage = MeetingStorage(
        base_dir=os.environ.get("MEETING_NOTES_DIR", "~/meeting-notes")
    )

    if meeting_id:
        meeting = storage.get_meeting(meeting_id)
        if meeting is None:
            click.echo(f"Meeting '{meeting_id}' not found.", err=True)
            sys.exit(1)
    else:
        meeting = storage.get_latest_meeting()
        if meeting is None:
            click.echo("No meetings found.", err=True)
            sys.exit(1)

    if show_summary:
        content = storage.read_summary(meeting)
        if content is None:
            click.echo(
                f"No summary for '{meeting.title}'. Run 'notes summary' first.", err=True
            )
            sys.exit(1)
    else:
        content = storage.read_transcript(meeting)
        if not content:
            click.echo(f"No transcript for '{meeting.title}' yet.", err=True)
            sys.exit(1)

    click.echo(content)
