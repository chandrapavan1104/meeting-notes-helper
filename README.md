# Meeting Notes Helper

A macOS CLI tool that silently captures meeting audio (system + microphone), transcribes it locally with Whisper, and generates an AI summary using GPT-4o. Works with Zoom, Microsoft Teams, Google Meet — no platform APIs, no bots, no recording notifications.

---

## How it works

```
System Audio (BlackHole) ──┐
                            ├──► mix ──► WAV ──► Whisper (local) ──► transcript.md
Microphone ────────────────┘                                              │
                                                                          ▼
                                                                   GPT-4o ──► summary.md
```

- Audio is captured at the OS level — completely platform-agnostic
- Transcription runs **locally** via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (no data leaves your machine)
- Summary is generated via OpenAI GPT-4o after the meeting ends

---

## Installation

### 1. Prerequisites

```bash
# Install BlackHole (virtual audio driver)
brew install --cask blackhole-2ch
```

> **Reboot your Mac after this step.**

### 2. Configure Audio MIDI Setup (one-time)

This lets you hear audio normally while the tool captures it simultaneously.

1. Open **Audio MIDI Setup** (Spotlight → "Audio MIDI Setup")
2. Click **+** (bottom-left) → **Create Multi-Output Device**
3. Check both: **BlackHole 2ch** and **MacBook Air Speakers** (or your headphones)
4. Open **System Settings → Sound → Output** → select the Multi-Output Device

### 3. Install the tool

```bash
git clone https://github.com/chandrapavan1104/meeting-notes-helper.git
cd meeting-notes-helper

pip install -e .
```

### 4. Set your OpenAI API key

```bash
cp .env.example .env
# Edit .env and add your key:
# OPENAI_API_KEY=sk-...
```

Get your API key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).

### 5. Add the quick alias (optional but recommended)

```bash
echo 'export PATH="/Library/Frameworks/Python.framework/Versions/3.11/bin:$PATH"' >> ~/.zshrc
echo 'alias n="notes"' >> ~/.zshrc
source ~/.zshrc
```

---

## Usage

```bash
n start                        # start recording
n start -t "Weekly Standup"    # start with a title
n stop                         # stop → auto-transcribe → auto-summarize

n list                         # browse past meetings
n show                         # view latest transcript
n show --summary               # view latest summary
n summary                      # re-generate summary for latest meeting

n help                         # show all commands
```

### Example session

```
$ n start -t "Q1 Planning"
  Title : Q1 Planning
  Audio : BlackHole 2ch + mic
  Press Ctrl+C or run 'notes stop' to stop.

  Recording... [00:04:37]  (Ctrl+C or 'notes stop' to finish)
  Stopping audio capture...
  Duration: 04:37
  Transcribing (this may take a minute)...
  [00:00:03] Hey everyone, let's get started.
  [00:00:12] Alice: I think we should prioritize the mobile app for Q1.
  [00:00:28] Bob: Agreed. I'll have the spec ready by Friday.
  ...
  Generating summary...

# Meeting Summary
**Title:** Q1 Planning
**Duration:** 5 minutes

## Overview
The team aligned on Q1 priorities, focusing on the mobile app.

## Action Items
- [ ] **Bob** Draft mobile spec by Friday

## Decisions Made
- Mobile app is the top Q1 priority
```

---

## Commands reference

| Command | Description |
|---|---|
| `notes start` | Start recording (system audio + mic) |
| `notes start -t "Title"` | Start with a custom title |
| `notes start --no-system-audio` | Mic only (no BlackHole needed) |
| `notes start --model small.en` | Use a larger Whisper model for better accuracy |
| `notes start --list-devices` | Show available audio input devices |
| `notes stop` | Stop recording, transcribe, auto-summarize |
| `notes summary` | Re-generate summary for the latest meeting |
| `notes summary --id <id>` | Generate summary for a specific meeting |
| `notes list` | List recent meetings |
| `notes show` | Show latest transcript |
| `notes show --summary` | Show latest summary |
| `notes help` | Show full command reference |

---

## Whisper models

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `tiny.en` | ~75 MB | fastest | good |
| `base.en` | ~150 MB | fast | **default** |
| `small.en` | ~500 MB | moderate | better |
| `medium.en` | ~1.5 GB | slow | best local |

Models are downloaded automatically on first use and cached in `~/.cache/huggingface/hub/`.

---

## File storage

Each meeting is saved to `~/meeting-notes/<id>_<title>/`:

```
~/meeting-notes/
└── 20260309_160729_q1-planning/
    ├── transcript.md     # timestamped transcript
    ├── summary.md        # AI-generated summary
    ├── recording.wav     # raw audio
    └── meta.json         # metadata (title, times, duration)
```

---

## Requirements

- macOS 12+
- Python 3.11+
- [BlackHole 2ch](https://existential.audio/blackhole/) (free, open source)
- OpenAI API key (for summaries)

---

## Dependencies

| Package | Purpose |
|---|---|
| `faster-whisper` | Local speech-to-text (runs on CPU) |
| `sounddevice` | Audio capture (BlackHole + mic) |
| `soundfile` | WAV file writing |
| `openai` | GPT-4o summarization |
| `click` | CLI framework |
| `numpy` | Audio mixing |
| `python-dotenv` | `.env` config loading |
