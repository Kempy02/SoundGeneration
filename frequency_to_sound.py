"""
frequency_to_sound
===================

A small utility for synthesising and playing tones, chords, and melodies from
either raw frequency definitions or standard 12-TET note/chord definitions.

Dependencies
------------
- numpy
- sounddevice



The script can be imported as a module or executed directly. When run from the
command line, the following sub-commands are available:

1. `play-frequency` - play a single raw frequency for a specified duration.
2. `play-chord` - play multiple raw frequencies simultaneously to form a chord.
3. `play-standard` - use standard 12-TET note/chord definitions (with optional octave shifts).
4. `play-melody` - perform a sequence of tones/chords loaded from a JSON file (can leverage standard mode and octave shifting).

Example melody file (melody.json)
---------------------------------
{
  "tempo": 120,
  "default_waveform": "sine",
  "default_volume": 0.8,
  "notes": [
    {"frequencies": [440.0], "beats": 1},
    {"frequencies": [554.37, 659.25], "beats": 1, "waveform": "triangle"},
    {"rest": true, "beats": 0.5},
    {"frequencies": [659.25], "beats": 2, "waveform": "sawtooth", "volume": 0.6}
  ]
}

Save the JSON, then run:
python frequency_to_sound.py play-melody --file melody.json

python frequency_to_sound.py play-melody --file default_standard_melody.json --use-standard

python frequency_to_sound.py play-melody --file melody6.json --use-standard --octave-shift -1

python frequency_to_sound.py play-melody --file melody6.json --use-standard

python frequency_to_sound.py play-melody --file melody5.json --use-standard --wavetable-file wavetables/curve.wav --octave-shift -1
"""

from __future__ import annotations

import argparse
import json
import wave
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import sounddevice as sd
from tuning_config import TuningConfig, default_twelve_tet_config


DEFAULT_SAMPLE_RATE = 44100
DEFAULT_VOLUME = 0.8
DEFAULT_WAVEFORM = "sine"
DEFAULT_STANDARD_OCTAVE = 4
ENVELOPE_FRACTION = 0.1  # 10% fade-in/out to reduce audio pops
STANDARD_TUNING = default_twelve_tet_config()
WAVETABLE_CACHE_SIZE = 16


@lru_cache(maxsize=WAVETABLE_CACHE_SIZE)
def _load_wavetable_cached(path_str: str) -> np.ndarray:
    """Read and normalise a mono 16-bit wavetable file."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Wavetable file '{path}' does not exist.")

    with wave.open(str(path), "rb") as wav_handle:
        if wav_handle.getnchannels() != 1:
            raise ValueError("Wavetable files must be mono.")
        sample_width = wav_handle.getsampwidth()
        if sample_width != 2:
            raise ValueError(
                f"Unsupported wavetable sample width ({sample_width * 8} bit). Expected 16-bit PCM."
            )
        frame_count = wav_handle.getnframes()
        raw_bytes = wav_handle.readframes(frame_count)

    if not raw_bytes:
        raise ValueError(f"Wavetable file '{path}' is empty.")

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    samples -= float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        raise ValueError(f"Wavetable file '{path}' contains only silence.")
    samples /= peak
    return samples


def _resolve_wavetable_data(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None:
        return None
    resolved = path if path.is_absolute() else path.resolve()
    return _load_wavetable_cached(str(resolved))


def _prepare_wavetable_argument(path: Optional[Path], waveform: Waveform) -> Optional[np.ndarray]:
    if waveform == Waveform.WAVETABLE:
        if path is None:
            raise ValueError("Waveform 'wavetable' requires a --wavetable-file path.")
        return _resolve_wavetable_data(path)
    if path is not None:
        return _resolve_wavetable_data(path)
    return None


class Waveform(str, Enum):
    SINE = "sine"
    SQUARE = "square"
    TRIANGLE = "triangle"
    SAWTOOTH = "sawtooth"
    WAVETABLE = "wavetable"

    @classmethod
    def list(cls) -> List[str]:
        return [wf.value for wf in cls]


@dataclass(frozen=True)
class ChordEvent:
    """Single entry in a melody: either a rest or a chord/note."""

    frequencies: Optional[Sequence[float]] = None
    duration_seconds: float = 0.0
    waveform: Waveform = Waveform.SINE
    volume: float = DEFAULT_VOLUME
    wavetable: Optional[np.ndarray] = None

    @property
    def is_rest(self) -> bool:
        return not self.frequencies


def _time_axis(duration: float, sample_rate: int) -> np.ndarray:
    """Return a time axis vector covering the requested duration."""
    return np.linspace(0, duration, int(sample_rate * duration), endpoint=False)


def _generate_wavetable_wave(
    frequency: float,
    duration: float,
    sample_rate: int,
    wavetable: np.ndarray,
) -> np.ndarray:
    """Render a tone by scanning through an arbitrary wavetable."""
    sample_total = int(sample_rate * duration)
    if sample_total <= 0:
        return np.zeros(0, dtype=np.float32)
    table_len = wavetable.size
    if table_len == 0:
        raise ValueError("Wavetable must contain at least one sample.")

    phase_increment = frequency * table_len / sample_rate
    phase = (np.arange(sample_total, dtype=np.float32) * phase_increment) % table_len
    base_idx = np.floor(phase).astype(int)
    next_idx = (base_idx + 1) % table_len
    frac = phase - base_idx
    samples = wavetable[base_idx] + (wavetable[next_idx] - wavetable[base_idx]) * frac
    return samples.astype(np.float32)


def _generate_wave(
    frequency: float,
    duration: float,
    sample_rate: int,
    waveform: Waveform,
    wavetable: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a single-frequency waveform."""
    t = _time_axis(duration, sample_rate)
    angular = 2 * np.pi * frequency * t

    if waveform == Waveform.SINE:
        return np.sin(angular)
    if waveform == Waveform.SQUARE:
        return np.sign(np.sin(angular))
    if waveform == Waveform.TRIANGLE:
        return (2 / np.pi) * np.arcsin(np.sin(angular))
    if waveform == Waveform.SAWTOOTH:
        return 2 * (frequency * t - np.floor(0.5 + frequency * t))
    if waveform == Waveform.WAVETABLE:
        if wavetable is None:
            raise ValueError("Wavetable waveform requires wavetable data.")
        return _generate_wavetable_wave(frequency, duration, sample_rate, wavetable)
    raise ValueError(f"Unsupported waveform: {waveform}")


def _apply_envelope(samples: np.ndarray, envelope_fraction: float) -> np.ndarray:
    """Apply linear fade-in/out to reduce clicks at note boundaries."""
    total_samples = len(samples)
    fade_len = max(1, int(total_samples * envelope_fraction))
    if fade_len == 1:
        return samples

    # fade = np.linspace(0.0, 1.0, fade_len, endpoint=True)
    # using a cosine-based fade for smoother transition
    fade = 0.5 * (1 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_len)))
    envelope = np.ones_like(samples)
    envelope[:fade_len] = fade
    envelope[-fade_len:] = fade[::-1]
    return samples * envelope


def synthesise_chord(
    frequencies: Sequence[float],
    duration: float,
    waveform: Waveform = Waveform.SINE,
    volume: float = DEFAULT_VOLUME,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    wavetable: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Generate audio samples for a chord built from the provided frequencies.
    Non-conventional frequencies (arbitrary floats) are supported.
    """
    if not frequencies:
        raise ValueError("Chord synthesis requires at least one frequency")

    if volume < 0.0:
        raise ValueError("Volume must be non-negative.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    waves = [
        _generate_wave(freq, duration, sample_rate, waveform, wavetable)
        for freq in frequencies
    ]
    chord = np.sum(waves, axis=0) / len(waves)
    chord = _apply_envelope(chord, ENVELOPE_FRACTION)

    scaled = np.clip(chord * volume, -1.0, 1.0)
    return scaled.astype(np.float32)


def play_samples(samples: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Play a numpy array of audio samples."""
    sd.play(samples, samplerate=sample_rate, blocking=True)


def play_frequency(
    frequency: float,
    duration: float,
    waveform: Waveform = Waveform.SINE,
    volume: float = DEFAULT_VOLUME,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    wavetable: Optional[np.ndarray] = None,
) -> None:
    samples = synthesise_chord(
        frequencies=[frequency],
        duration=duration,
        waveform=waveform,
        volume=volume,
        sample_rate=sample_rate,
        wavetable=wavetable,
    )
    play_samples(samples, sample_rate)


def play_chord(
    frequencies: Sequence[float],
    duration: float,
    waveform: Waveform = Waveform.SINE,
    volume: float = DEFAULT_VOLUME,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    wavetable: Optional[np.ndarray] = None,
) -> None:
    samples = synthesise_chord(
        frequencies=frequencies,
        duration=duration,
        waveform=waveform,
        volume=volume,
        sample_rate=sample_rate,
        wavetable=wavetable,
    )
    play_samples(samples, sample_rate)


def _apply_octave_shift(frequencies: Sequence[float], octave_shift: int) -> List[float]:
    """Scale frequencies by powers of two for octave adjustments."""
    if octave_shift == 0:
        return list(frequencies)
    multiplier = 2.0 ** octave_shift
    return [freq * multiplier for freq in frequencies]


def play_standard_input(
    notes: Optional[Sequence[str]],
    chord_symbol: Optional[str],
    duration: float,
    waveform: Waveform = Waveform.SINE,
    volume: float = DEFAULT_VOLUME,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    tuning_config: TuningConfig = STANDARD_TUNING,
    default_octave: int = DEFAULT_STANDARD_OCTAVE,
    octave_shift: int = 0,
    wavetable: Optional[np.ndarray] = None,
) -> None:
    """
    Play notes defined using the standard tuning configuration.

    Provide either an explicit list of note names or a chord symbol.
    """
    base_frequencies = tuning_config.resolve_standard_input(
        notes=notes,
        chord_symbol=chord_symbol,
        default_octave=default_octave,
    )
    frequencies = _apply_octave_shift(base_frequencies, octave_shift)
    play_chord(
        frequencies=frequencies,
        duration=duration,
        waveform=waveform,
        volume=volume,
        sample_rate=sample_rate,
        wavetable=wavetable,
    )


def _beats_to_seconds(beats: float, tempo_bpm: float) -> float:
    return 60.0 * beats / tempo_bpm


def _normalise_event_dict(
    event: dict,
    default_waveform: Waveform,
    default_volume: float,
    default_duration: float,
    tempo_bpm: float,
    tuning_config: Optional[TuningConfig],
    default_octave: int,
    octave_shift: int,
    default_wavetable: Optional[np.ndarray],
    asset_root: Path,
) -> ChordEvent:
    if event.get("rest"):
        beats = float(event.get("beats", default_duration))
        duration = _beats_to_seconds(beats, tempo_bpm)
        return ChordEvent(frequencies=None, duration_seconds=duration)

    raw_freqs = event.get("frequencies")
    note_names = event.get("notes")
    chord_symbol = event.get("chord")
    wavetable_file = event.get("wavetable_file")

    freqs: Optional[List[float]] = None
    if raw_freqs is not None:
        base_freqs = [float(freq) for freq in raw_freqs]
        freqs = _apply_octave_shift(base_freqs, octave_shift)
    elif tuning_config and (note_names or chord_symbol):
        event_octave = int(event.get("default_octave", default_octave))
        parsed_notes = [str(token) for token in note_names] if note_names else None
        base_freqs = tuning_config.resolve_standard_input(
            notes=parsed_notes,
            chord_symbol=chord_symbol,
            default_octave=event_octave,
        )
        freqs = _apply_octave_shift(base_freqs, octave_shift)

    if not freqs:
        raise ValueError(
            "Melody event must include 'frequencies' or provide 'notes'/'chord' when standard tuning is enabled."
        )

    beats = float(event.get("beats", default_duration))
    duration = _beats_to_seconds(beats, tempo_bpm)

    waveform_token = event.get("waveform")
    if waveform_token is None and wavetable_file:
        waveform_token = Waveform.WAVETABLE.value
    waveform_value = waveform_token or default_waveform.value
    try:
        waveform = Waveform(waveform_value.lower())
    except ValueError as exc:
        raise ValueError(f"Unknown waveform '{waveform_value}' in melody specification.") from exc

    volume = float(event.get("volume", default_volume))
    event_wavetable: Optional[np.ndarray] = default_wavetable

    if wavetable_file:
        wavetable_path = Path(str(wavetable_file))
        if not wavetable_path.is_absolute():
            wavetable_path = asset_root / wavetable_path
        event_wavetable = _resolve_wavetable_data(wavetable_path)

    if waveform != Waveform.WAVETABLE:
        event_wavetable = None
    elif event_wavetable is None:
        raise ValueError(
            "Wavetable waveform selected but no wavetable data provided (event or CLI)."
        )

    return ChordEvent(
        frequencies=freqs,
        duration_seconds=duration,
        waveform=waveform,
        volume=volume,
        wavetable=event_wavetable,
    )


def load_melody(
    path: Path,
    tuning_config: Optional[TuningConfig] = None,
    default_octave: int = DEFAULT_STANDARD_OCTAVE,
    octave_shift: int = 0,
    wavetable: Optional[np.ndarray] = None,
) -> List[ChordEvent]:
    """
    Load melody events from a JSON file.

    Expected structure:
    {
        "tempo": 120,
        "default_waveform": "sine",
        "default_volume": 0.8,
        "default_beats": 1,
        "default_octave": 4,
        "notes": [
            {"frequencies": [440], "beats": 1, "waveform": "sawtooth", "volume": 0.5},
            {"notes": ["C4", "E4", "G4"], "beats": 1},
            {"chord": "Am7", "beats": 2},
            {"chord": "Fmaj7", "beats": 1, "waveform": "wavetable", "wavetable_file": "custom.wav"},
            {"rest": true, "beats": 0.5},
            ...
        ]
    }
    """
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    tempo = float(payload.get("tempo", 120.0))
    default_waveform_value = payload.get("default_waveform", DEFAULT_WAVEFORM)
    default_volume = float(payload.get("default_volume", DEFAULT_VOLUME))
    default_beats = float(payload.get("default_beats", 1.0))
    melody_default_octave = int(payload.get("default_octave", default_octave))

    try:
        default_waveform = Waveform(default_waveform_value.lower())
    except ValueError as exc:
        raise ValueError(f"Unknown default waveform '{default_waveform_value}'.") from exc

    notes = payload.get("notes")
    if not notes:
        raise ValueError("Melody specification must include a non-empty 'notes' list.")

    asset_root = path.parent

    events = [
        _normalise_event_dict(
            event=event,
            default_waveform=default_waveform,
            default_volume=default_volume,
            default_duration=default_beats,
            tempo_bpm=tempo,
            tuning_config=tuning_config,
            default_octave=melody_default_octave,
            octave_shift=octave_shift,
            default_wavetable=wavetable,
            asset_root=asset_root,
        )
        for event in notes
    ]
    return events


def play_melody(events: Iterable[ChordEvent], sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Play a sequence of chord events."""
    for event in events:
        if event.is_rest:
            sd.sleep(int(event.duration_seconds * 1000))
            continue

        samples = synthesise_chord(
            frequencies=event.frequencies,
            duration=event.duration_seconds,
            waveform=event.waveform,
            volume=event.volume,
            sample_rate=sample_rate,
            wavetable=event.wavetable,
        )
        play_samples(samples, sample_rate)


def _parse_cli_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play tones, chords, and melodies generated from frequencies."
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Sampling rate in Hz (default: {DEFAULT_SAMPLE_RATE}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    freq_parser = subparsers.add_parser("play-frequency", help="Play a single frequency.")
    freq_parser.add_argument("frequency", type=float, help="Frequency in Hz.")
    freq_parser.add_argument(
        "--duration", type=float, default=1.0, help="Duration in seconds (default: 1.0)."
    )
    freq_parser.add_argument(
        "--waveform",
        type=str,
        default=DEFAULT_WAVEFORM,
        choices=Waveform.list(),
        help="Waveform type.",
    )
    freq_parser.add_argument(
        "--volume",
        type=float,
        default=DEFAULT_VOLUME,
        help="Volume scalar between 0.0 and 1.0 (default: 0.8).",
    )
    freq_parser.add_argument(
        "--wavetable-file",
        type=Path,
        help="Path to a mono 16-bit wavetable file (required when waveform=wavetable).",
    )

    chord_parser = subparsers.add_parser("play-chord", help="Play multiple frequencies together.")
    chord_parser.add_argument(
        "frequencies",
        type=float,
        nargs="+",
        help="Space-separated list of frequencies in Hz.",
    )
    chord_parser.add_argument(
        "--duration", type=float, default=1.5, help="Duration in seconds (default: 1.5)."
    )
    chord_parser.add_argument(
        "--waveform",
        type=str,
        default=DEFAULT_WAVEFORM,
        choices=Waveform.list(),
        help="Waveform type.",
    )
    chord_parser.add_argument(
        "--volume",
        type=float,
        default=DEFAULT_VOLUME,
        help="Volume scalar between 0.0 and 1.0 (default: 0.8).",
    )
    chord_parser.add_argument(
        "--wavetable-file",
        type=Path,
        help="Path to a mono 16-bit wavetable file (required when waveform=wavetable).",
    )

    standard_parser = subparsers.add_parser(
        "play-standard",
        help="Play notes/chords defined in the standard 12-TET tuning.",
    )
    standard_inputs = standard_parser.add_mutually_exclusive_group(required=True)
    standard_inputs.add_argument(
        "--chord",
        type=str,
        help="Chord symbol such as Cmaj7, F#m, or Bb7sus2.",
    )
    standard_inputs.add_argument(
        "--notes",
        nargs="+",
        help="Explicit note names such as C4 E4 G4.",
    )
    standard_parser.add_argument(
        "--duration", type=float, default=1.5, help="Duration in seconds (default: 1.5)."
    )
    standard_parser.add_argument(
        "--waveform",
        type=str,
        default=DEFAULT_WAVEFORM,
        choices=Waveform.list(),
        help="Waveform type.",
    )
    standard_parser.add_argument(
        "--volume",
        type=float,
        default=DEFAULT_VOLUME,
        help="Volume scalar between 0.0 and 1.0 (default: 0.8).",
    )
    standard_parser.add_argument(
        "--default-octave",
        type=int,
        default=DEFAULT_STANDARD_OCTAVE,
        help="Octave assumed when note tokens omit it (default: 4).",
    )
    standard_parser.add_argument(
        "--octave-shift",
        type=int,
        default=0,
        help="Number of octaves to shift all notes (positive or negative).",
    )
    standard_parser.add_argument(
        "--wavetable-file",
        type=Path,
        help="Path to a mono 16-bit wavetable file (required when waveform=wavetable).",
    )

    melody_parser = subparsers.add_parser(
        "play-melody",
        help="Play a melodic definition from a JSON file.",
    )
    melody_parser.add_argument(
        "--file",
        type=Path,
        required=True,
        help="Path to JSON melody specification.",
    )
    melody_parser.add_argument(
        "--use-standard",
        action="store_true",
        help="Enable 'notes'/'chord' entries that rely on the standard tuning config.",
    )
    melody_parser.add_argument(
        "--default-octave",
        type=int,
        default=DEFAULT_STANDARD_OCTAVE,
        help="Octave assumed when melody note tokens omit it (default: 4).",
    )
    melody_parser.add_argument(
        "--octave-shift",
        type=int,
        default=0,
        help="Shift every frequency by this many octaves (applied after lookup).",
    )
    melody_parser.add_argument(
        "--wavetable-file",
        type=Path,
        help="Default wavetable applied when events select the wavetable waveform.",
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_cli_arguments()
    sample_rate = args.sample_rate

    if args.command == "play-frequency":
        waveform = Waveform(args.waveform)
        wavetable = _prepare_wavetable_argument(args.wavetable_file, waveform)
        play_frequency(
            frequency=args.frequency,
            duration=args.duration,
            waveform=waveform,
            volume=args.volume,
            sample_rate=sample_rate,
            wavetable=wavetable,
        )
    elif args.command == "play-chord":
        waveform = Waveform(args.waveform)
        wavetable = _prepare_wavetable_argument(args.wavetable_file, waveform)
        play_chord(
            frequencies=args.frequencies,
            duration=args.duration,
            waveform=waveform,
            volume=args.volume,
            sample_rate=sample_rate,
            wavetable=wavetable,
        )
    elif args.command == "play-standard":
        waveform = Waveform(args.waveform)
        wavetable = _prepare_wavetable_argument(args.wavetable_file, waveform)
        play_standard_input(
            notes=args.notes,
            chord_symbol=args.chord,
            duration=args.duration,
            waveform=waveform,
            volume=args.volume,
            sample_rate=sample_rate,
            tuning_config=STANDARD_TUNING,
            default_octave=args.default_octave,
            octave_shift=args.octave_shift,
            wavetable=wavetable,
        )
    elif args.command == "play-melody":
        tuning = STANDARD_TUNING if args.use_standard else None
        default_wavetable = _resolve_wavetable_data(args.wavetable_file)
        events = load_melody(
            args.file,
            tuning_config=tuning,
            default_octave=args.default_octave,
            octave_shift=args.octave_shift,
            wavetable=default_wavetable,
        )
        play_melody(events, sample_rate=sample_rate)
    else:
        raise ValueError(f"Unsupported command {args.command}")


if __name__ == "__main__":
    main()
