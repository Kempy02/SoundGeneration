# frequency_to_sound

Small Python utility for synthesising and playing tones, chords, and melodies. It can read raw frequencies or standard 12-TET note/chord symbols, and it supports custom wavetables.

## Quick start
Note: Quick start guide is specific to mac

- Create the Conda env: `conda env create -f generate_sound_env.yml && conda activate generate-sound`
- Or install the core deps: `pip install numpy sounddevice`
- Run anything with: `python frequency_to_sound.py <command> [options]`

## Commands
- `play-frequency <hz>` - play one frequency. Example:  
  `python frequency_to_sound.py play-frequency 440 --duration 1.5 --waveform square --volume 0.6`
- `play-chord <hz ...>` - play multiple frequencies together. Example:  
  `python frequency_to_sound.py play-chord 440 554.37 659.25 --duration 2`
- `play-standard` - use note names or a chord symbol (12-TET). Examples:  
  `python frequency_to_sound.py play-standard --chord Cmaj7 --waveform triangle --duration 2`  
  `python frequency_to_sound.py play-standard --notes C4 E4 G4 --octave-shift -1`
- `play-melody` - load a JSON melody. Examples:  
  `python frequency_to_sound.py play-melody --file default_standard_melody.json --use-standard`  
  `python frequency_to_sound.py play-melody --file melody6.json --use-standard --wavetable-file wavetables/curve.wav --octave-shift -1`

Useful globals: `--sample-rate` (default 44100), `--waveform` one of `sine|square|triangle|sawtooth|wavetable`, `--wavetable-file` for mono 16-bit tables.

## Melody JSON format
A melody file specifies tempo plus per-event overrides.

```json
{
  "tempo": 96,
  "default_waveform": "sine",
  "default_volume": 0.85,
  "default_beats": 1,
  "notes": [
    { "chord": "Cmaj7", "beats": 2 },
    { "notes": ["E4", "G4", "B4"], "waveform": "triangle" },
    { "rest": true, "beats": 0.5 },
    { "frequencies": [659.25], "beats": 2, "waveform": "sawtooth", "volume": 0.6 }
  ]
}
```

Event keys:
- `frequencies`: list of Hz values (no `--use-standard` needed).
- `notes` or `chord`: note tokens or chord symbol; requires `--use-standard`. Optional `default_octave` and `--octave-shift` apply.
- `rest`: true to insert silence.
- Per-event overrides: `beats` (relative to `tempo`), `waveform`, `volume`, `wavetable`.

## Wavetables
- Use `--waveform wavetable --wavetable-file wavetables/curve.wav` to import a custom table.
- The `wavetable_curve_builder/` folder contains a standalone visual or tabular tool for designing wavetables; see its README if you want to generate new `.wav` tables.

## Troubleshooting
- Audio output uses `sounddevice` (PortAudio). On macOS, install PortAudio via Homebrew if you hit device errors: `brew install portaudio`, then reinstall `sounddevice`.
- If playback clips or clicks, lower `--volume` or increase `--duration` and rely on the built-in fade envelope.
