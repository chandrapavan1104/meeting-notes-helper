"""Local Whisper transcription via faster-whisper."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class TranscriptSegment:
    start: float  # absolute seconds from meeting start
    end: float
    text: str

    def to_markdown_line(self) -> str:
        h = int(self.start // 3600)
        m = int((self.start % 3600) // 60)
        s = int(self.start % 60)
        return f"[{h:02d}:{m:02d}:{s:02d}] {self.text.strip()}"


# Segments that are likely Whisper hallucinations on silence
_HALLUCINATION_BLOCKLIST = {
    "you", ".", "thank you.", "thanks.", "thank you", "thanks",
    "you.", "bye.", "bye", "okay.", "okay", "um", "uh", "hmm",
}


class WhisperTranscriber:
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        print(f"Loading Whisper model '{self.model_size}' (first run may download ~150MB)...",
              file=sys.stderr, flush=True)
        from faster_whisper import WhisperModel
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        print("Whisper model ready.", file=sys.stderr, flush=True)

    def transcribe_file(self, wav_path: str) -> list[TranscriptSegment]:
        self.load()
        segments_gen, _info = self._model.transcribe(
            wav_path,
            beam_size=self.beam_size,
            language=self.language,
            vad_filter=self.vad_filter,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=False,
        )
        results = []
        for seg in segments_gen:
            text = seg.text.strip()
            if not text:
                continue
            if text.lower() in _HALLUCINATION_BLOCKLIST:
                continue
            results.append(TranscriptSegment(
                start=seg.start,
                end=seg.end,
                text=text,
            ))
        return results
