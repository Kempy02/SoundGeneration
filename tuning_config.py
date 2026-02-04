"""
Standard tuning configuration utilities for the audio synthesizer.

This module centralizes note frequency definitions and chord composition
rules so the data can be updated without modifying the core synthesizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


NOTE_SEQUENCE: Tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

NOTE_BASE_SEMITONES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

NOTE_PATTERN = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)?$")
CHORD_PATTERN = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)?(.*)$")


DEFAULT_CHORD_RECIPES: Dict[str, List[int]] = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "power": [0, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "m7": [0, 3, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "add9": [0, 4, 7, 14],
    "min9": [0, 3, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14],
}


def _resolve_note_to_midi(note: str, default_octave: int | None) -> Tuple[str, int]:
    match = NOTE_PATTERN.fullmatch(note.strip())
    if not match:
        raise ValueError(f"Invalid note token '{note}'.")

    letter, accidental, octave = match.groups()
    accidental = (accidental or "").replace("♭", "b").replace("♯", "#").lower()
    canonical_accidental = "#" if accidental == "#" else "b" if accidental == "b" else ""

    if octave is None:
        if default_octave is None:
            raise ValueError(f"No octave supplied for note '{note}'.")
        octave_val = int(default_octave)
    else:
        octave_val = int(octave)

    base_letter = letter.upper()
    if base_letter not in NOTE_BASE_SEMITONES:
        raise ValueError(f"Unknown note letter '{letter}'.")

    semitone = NOTE_BASE_SEMITONES[base_letter]
    if canonical_accidental == "#":
        semitone += 1
    elif canonical_accidental == "b":
        semitone -= 1

    while semitone < 0:
        semitone += 12
        octave_val -= 1
    while semitone >= 12:
        semitone -= 12
        octave_val += 1

    midi_value = (octave_val + 1) * 12 + semitone
    canonical_name = midi_to_note_name(midi_value)
    return canonical_name, midi_value


def normalize_note_name(note: str, default_octave: int | None = None) -> str:
    """
    Normalise a textual note into the canonical sharp-based representation.

    Examples:
        "db4"  -> "C#4"
        "G"    -> "G4"  (if default_octave=4)
        "Bb3"  -> "A#3"
    """
    canonical, _ = _resolve_note_to_midi(note, default_octave)
    return canonical


def note_to_midi(note: str) -> int:
    """Convert canonical note notation (e.g., C#4) to a MIDI number."""
    _, midi_value = _resolve_note_to_midi(note, None)
    return midi_value


def midi_to_note_name(midi: int) -> str:
    """Convert a MIDI number back to canonical note notation."""
    octave = midi // 12 - 1
    base = NOTE_SEQUENCE[midi % 12]
    return f"{base}{octave}"


def midi_to_frequency(midi: int, reference_midi: int, reference_frequency: float) -> float:
    return reference_frequency * (2 ** ((midi - reference_midi) / 12))


def generate_note_frequencies(
    min_octave: int,
    max_octave: int,
    reference_note: str,
    reference_frequency: float,
) -> Dict[str, float]:
    """Generate a dictionary of note names to frequencies for a range of octaves."""
    reference_midi = note_to_midi(reference_note)
    freqs: Dict[str, float] = {}
    for octave in range(min_octave, max_octave + 1):
        for idx, base in enumerate(NOTE_SEQUENCE):
            midi = (octave + 1) * 12 + idx
            freqs[f"{base}{octave}"] = midi_to_frequency(midi, reference_midi, reference_frequency)
    return freqs


def parse_chord_symbol(symbol: str, default_octave: int = 4) -> Tuple[str, str]:
    """Split a chord symbol into (root_note, chord_recipe_key)."""
    text = symbol.strip().replace(" ", "")
    match = CHORD_PATTERN.fullmatch(text)
    if not match:
        raise ValueError(f"Invalid chord symbol '{symbol}'.")
    letter, accidental, octave, quality = match.groups()
    root = normalize_note_name(f"{letter}{accidental or ''}{octave or ''}", default_octave)
    quality_key = (quality or "maj").lower()
    return root, quality_key


@dataclass
class TuningConfig:
    """Holds note frequencies and chord definitions for a tuning system."""

    reference_note: str = "A4"
    reference_frequency: float = 440.0
    min_octave: int = 0
    max_octave: int = 8
    note_frequencies: Dict[str, float] = field(default_factory=dict)
    chord_recipes: Dict[str, Sequence[int]] = field(
        default_factory=lambda: dict(DEFAULT_CHORD_RECIPES)
    )

    def __post_init__(self) -> None:
        self.reference_note = normalize_note_name(self.reference_note)
        self.reference_midi = note_to_midi(self.reference_note)

        if not self.note_frequencies:
            self.note_frequencies = generate_note_frequencies(
                self.min_octave,
                self.max_octave,
                self.reference_note,
                self.reference_frequency,
            )

    def update_note(self, note: str, frequency: float) -> None:
        canonical = normalize_note_name(note)
        self.note_frequencies[canonical] = frequency

    def update_chord(self, name: str, intervals: Sequence[int]) -> None:
        self.chord_recipes[name.lower()] = list(intervals)

    def get_frequency(self, note: str, default_octave: int = 4) -> float:
        canonical = normalize_note_name(note, default_octave)
        if canonical not in self.note_frequencies:
            midi_value = note_to_midi(canonical)
            self.note_frequencies[canonical] = midi_to_frequency(
                midi_value, self.reference_midi, self.reference_frequency
            )
        return self.note_frequencies[canonical]

    def notes_to_frequencies(
        self,
        notes: Sequence[str],
        default_octave: int = 4,
    ) -> List[float]:
        if not notes:
            raise ValueError("At least one note must be supplied.")
        return [self.get_frequency(note, default_octave) for note in notes]

    def chord_to_frequencies(
        self,
        chord_symbol: str,
        default_octave: int = 4,
    ) -> List[float]:
        root_note, chord_key = parse_chord_symbol(chord_symbol, default_octave)
        if chord_key not in self.chord_recipes:
            raise KeyError(
                f"Chord quality '{chord_key}' is not defined in the tuning configuration."
            )
        root_midi = note_to_midi(root_note)
        intervals = self.chord_recipes[chord_key]
        return [
            midi_to_frequency(root_midi + interval, self.reference_midi, self.reference_frequency)
            for interval in intervals
        ]

    def resolve_standard_input(
        self,
        notes: Sequence[str] | None,
        chord_symbol: str | None,
        default_octave: int = 4,
    ) -> List[float]:
        if chord_symbol:
            return self.chord_to_frequencies(chord_symbol, default_octave)
        if notes:
            return self.notes_to_frequencies(notes, default_octave)
        raise ValueError("Either notes or a chord symbol must be provided.")


def default_twelve_tet_config() -> TuningConfig:
    """Factory for the default 12-TET tuning configuration."""
    return TuningConfig()
