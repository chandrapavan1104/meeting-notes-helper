"""Dual-stream audio capture: BlackHole (system) + microphone, mixed to WAV."""
from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
BLOCK_SIZE = 1600        # 100ms at 16kHz
MIXER_INTERVAL = 0.1    # seconds between mixer loop iterations
SILENCE_WARN_SECONDS = 10  # warn if BlackHole is silent for this long


class DeviceNotFoundError(Exception):
    pass


class AudioCapture:
    def __init__(
        self,
        blackhole_device: Optional[str] = "BlackHole 2ch",
        mic_device: Optional[str] = None,
        sample_rate: int = SAMPLE_RATE,
        system_gain: float = 0.6,
        mic_gain: float = 0.4,
    ):
        self.blackhole_device = blackhole_device
        self.mic_device = mic_device
        self.sample_rate = sample_rate
        self.system_gain = system_gain
        self.mic_gain = mic_gain

        self._bh_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._mic_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stop_event = threading.Event()
        self._mixer_thread: Optional[threading.Thread] = None
        self._bh_stream: Optional[sd.InputStream] = None
        self._mic_stream: Optional[sd.InputStream] = None
        self._sf_file: Optional[sf.SoundFile] = None
        self._sf_lock = threading.Lock()

        # Stats for silence detection
        self._bh_energy_sum: float = 0.0
        self._bh_energy_samples: int = 0
        self._silence_warned: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def list_devices() -> list[dict]:
        devices = sd.query_devices()
        result = []
        for i, d in enumerate(devices):
            result.append({
                "index": i,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "default_samplerate": d["default_samplerate"],
            })
        return result

    @staticmethod
    def find_device_index(name_substring: str) -> Optional[int]:
        devices = sd.query_devices()
        name_lower = name_substring.lower()
        for i, d in enumerate(devices):
            if name_lower in d["name"].lower() and d["max_input_channels"] > 0:
                return i
        return None

    def start(self, output_wav_path: str | Path) -> None:
        self._stop_event.clear()

        # Open output WAV file
        self._sf_file = sf.SoundFile(
            str(output_wav_path),
            mode="w",
            samplerate=self.sample_rate,
            channels=1,
            subtype="FLOAT",
        )

        # Start BlackHole stream (system audio)
        if self.blackhole_device is not None:
            bh_index = self.find_device_index(self.blackhole_device)
            if bh_index is None:
                self._sf_file.close()
                raise DeviceNotFoundError(
                    f"BlackHole device '{self.blackhole_device}' not found.\n"
                    "Install it: brew install --cask blackhole-2ch\n"
                    "Then reboot and configure Audio MIDI Setup.\n"
                    "Or use --no-system-audio to capture mic only."
                )
            try:
                bh_info = sd.query_devices(bh_index)
                bh_channels = min(bh_info["max_input_channels"], 2)
                self._bh_stream = sd.InputStream(
                    device=bh_index,
                    channels=bh_channels,
                    samplerate=self.sample_rate,
                    dtype="float32",
                    blocksize=BLOCK_SIZE,
                    callback=self._bh_callback,
                )
                self._bh_stream.start()
            except Exception as e:
                self._sf_file.close()
                raise DeviceNotFoundError(
                    f"Failed to open BlackHole stream: {e}\n"
                    "Try --no-system-audio to use mic only."
                ) from e

        # Start mic stream
        mic_index = None
        if self.mic_device:
            mic_index = self.find_device_index(self.mic_device)
        try:
            self._mic_stream = sd.InputStream(
                device=mic_index,
                channels=1,
                samplerate=self.sample_rate,
                dtype="float32",
                blocksize=BLOCK_SIZE,
                callback=self._mic_callback,
            )
            self._mic_stream.start()
        except Exception as e:
            if "Permission" in str(e) or "PermissionError" in str(type(e)):
                self._sf_file.close()
                raise PermissionError(
                    "Microphone access denied.\n"
                    "Go to System Settings → Privacy & Security → Microphone\n"
                    "and enable access for Terminal (or your shell)."
                ) from e
            # Try fallback sample rate
            try:
                self._mic_stream = sd.InputStream(
                    device=mic_index,
                    channels=1,
                    samplerate=44100,
                    dtype="float32",
                    blocksize=BLOCK_SIZE * 3,
                    callback=self._mic_callback_44k,
                )
                self._mic_stream.start()
                print(
                    "Warning: mic using 44100Hz fallback (will be resampled).",
                    file=sys.stderr,
                )
            except Exception as e2:
                self._sf_file.close()
                raise RuntimeError(f"Failed to open mic stream: {e2}") from e2

        # Start mixer thread
        self._mixer_thread = threading.Thread(
            target=self._mixer_loop, daemon=True, name="audio-mixer"
        )
        self._mixer_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._mixer_thread:
            self._mixer_thread.join(timeout=5.0)
        if self._bh_stream:
            self._bh_stream.stop()
            self._bh_stream.close()
            self._bh_stream = None
        if self._mic_stream:
            self._mic_stream.stop()
            self._mic_stream.close()
            self._mic_stream = None
        with self._sf_lock:
            if self._sf_file:
                self._sf_file.close()
                self._sf_file = None

    # ------------------------------------------------------------------
    # sounddevice callbacks (run in audio thread — keep minimal)
    # ------------------------------------------------------------------

    def _bh_callback(self, indata: np.ndarray, frames: int, time, status):
        if status.input_overflow:
            print("Warning: BlackHole buffer overflow", file=sys.stderr)
        try:
            self._bh_queue.put_nowait(indata.copy())
        except queue.Full:
            pass  # drop oldest — queue full means we can't keep up

    def _mic_callback(self, indata: np.ndarray, frames: int, time, status):
        if status.input_overflow:
            print("Warning: mic buffer overflow", file=sys.stderr)
        try:
            self._mic_queue.put_nowait(indata.copy())
        except queue.Full:
            pass

    def _mic_callback_44k(self, indata: np.ndarray, frames: int, time, status):
        """Downsample from 44100 to 16000 before queuing."""
        from scipy.signal import resample_poly
        import math
        data = indata.copy()
        gcd = math.gcd(16000, 44100)
        up = 16000 // gcd
        down = 44100 // gcd
        resampled = resample_poly(data, up, down).astype(np.float32)
        try:
            self._mic_queue.put_nowait(resampled)
        except queue.Full:
            pass

    # ------------------------------------------------------------------
    # Mixer loop (runs in dedicated thread)
    # ------------------------------------------------------------------

    def _mixer_loop(self) -> None:
        bh_buf: list[np.ndarray] = []
        mic_buf: list[np.ndarray] = []
        silence_samples: int = 0
        silence_warn_threshold = SILENCE_WARN_SECONDS * self.sample_rate

        while not self._stop_event.is_set():
            # Drain queues
            try:
                while True:
                    bh_buf.append(self._bh_queue.get_nowait())
            except queue.Empty:
                pass
            try:
                while True:
                    mic_buf.append(self._mic_queue.get_nowait())
            except queue.Empty:
                pass

            # Only mix when both buffers have data (or fall back to single source)
            has_bh = len(bh_buf) > 0
            has_mic = len(mic_buf) > 0

            if not has_bh and not has_mic:
                import time as _time
                _time.sleep(MIXER_INTERVAL)
                continue

            # Build numpy arrays from buffers
            if has_bh:
                bh_arr = np.concatenate(bh_buf, axis=0)
                bh_buf.clear()
                # To mono
                if bh_arr.ndim > 1 and bh_arr.shape[1] > 1:
                    bh_mono = bh_arr.mean(axis=1)
                else:
                    bh_mono = bh_arr.reshape(-1)
            else:
                bh_mono = None

            if has_mic:
                mic_arr = np.concatenate(mic_buf, axis=0)
                mic_buf.clear()
                mic_mono = mic_arr.reshape(-1)
            else:
                mic_mono = None

            # Align lengths and mix
            if bh_mono is not None and mic_mono is not None:
                n = min(len(bh_mono), len(mic_mono))
                mixed = self.system_gain * bh_mono[:n] + self.mic_gain * mic_mono[:n]

                # Silence detection on BlackHole
                bh_energy = float(np.abs(bh_mono[:n]).mean())
                self._bh_energy_sum += bh_energy
                self._bh_energy_samples += 1
                if bh_energy < 1e-5:
                    silence_samples += n
                    if (
                        not self._silence_warned
                        and silence_samples > silence_warn_threshold
                    ):
                        print(
                            "\nWarning: System audio (BlackHole) appears silent. "
                            "Is 'Meeting Capture' set as your audio output in System Settings?",
                            file=sys.stderr,
                        )
                        self._silence_warned = True
                else:
                    silence_samples = 0
            elif bh_mono is not None:
                mixed = bh_mono
                print("Warning: No mic data — using system audio only.", file=sys.stderr, flush=True)
            else:
                mixed = mic_mono  # type: ignore[assignment]
                # mic_mono is not None here (we checked has_mic above)

            # Normalize
            peak = float(np.abs(mixed).max())
            if peak > 1e-6:
                mixed = mixed * (0.9 / peak)

            # Write to WAV
            with self._sf_lock:
                if self._sf_file and not self._sf_file.closed:
                    self._sf_file.write(mixed.astype(np.float32))

            import time as _time
            _time.sleep(MIXER_INTERVAL)

        # Drain remaining frames after stop
        try:
            while True:
                bh_buf.append(self._bh_queue.get_nowait())
        except queue.Empty:
            pass
        try:
            while True:
                mic_buf.append(self._mic_queue.get_nowait())
        except queue.Empty:
            pass

        if bh_buf or mic_buf:
            segments = []
            if bh_buf:
                bh_arr = np.concatenate(bh_buf, axis=0)
                if bh_arr.ndim > 1 and bh_arr.shape[1] > 1:
                    segments.append(self.system_gain * bh_arr.mean(axis=1))
                else:
                    segments.append(self.system_gain * bh_arr.reshape(-1))
            if mic_buf:
                mic_arr = np.concatenate(mic_buf, axis=0)
                segments.append(self.mic_gain * mic_arr.reshape(-1))

            if len(segments) == 2:
                n = min(len(segments[0]), len(segments[1]))
                final = segments[0][:n] + segments[1][:n]
            else:
                final = segments[0]

            peak = float(np.abs(final).max())
            if peak > 1e-6:
                final = final * (0.9 / peak)

            with self._sf_lock:
                if self._sf_file and not self._sf_file.closed:
                    self._sf_file.write(final.astype(np.float32))
