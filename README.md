# Duet With Your Past Self

A co-creative jam partner that plays like **you did a few weeks ago**. A player improvises on a
MIDI keyboard (or a laptop keyboard via MidiKeys) over two weeks. The
[Anticipatory Music Transformer](https://github.com/jthickstun/anticipation) is fine-tuned on only
their early (**Past**) sessions. While they play, it answers their phrases as "past you" and now
and then plays licks they used to play but have since dropped.

We measure (1) whether the model sounds more like the player's Past than their Present or a
generic model, and (2) in a user study, how jamming with your past self feels.

## Files

| File | What it does |
|---|---|
| `duet.py` | The system: config, MIDI I/O, recording, preprocessing, lick mining, fine-tuning, the constrained sampler, the real-time jam engine. |
| `evaluate.py` | Style similarity, classifiers, memorization, latency, questionnaire analysis. |
| `test_duet.py` | Sanity tests on synthetic data (no keyboard, no model download). |
| `config.yaml` | Every setting (paths, tempo, MIDI, sampling, jam, evaluation). |
| `questionnaire.md` | User-study procedure, questionnaire and CSV format. |

## Setup (macOS, Python ≥ 3.10)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 14 tests, ~30 s
```

The base model `stanford-crfm/music-small-800k` (~0.5 GB) downloads on first use.

**MIDI:** plug in a keyboard, or open **MidiKeys** with *Destination: Virtual source*. Check it with
`python duet.py ports --monitor`. The jam creates a virtual output port **"Duet AI"**. Open
GarageBand with a Software Instrument track to hear it (GarageBand plays every MIDI input).

## Workflow

```bash
python duet.py record --participant P01 --loop blues --bpm 90 --in MidiKeys   # Ctrl-C stops and saves
python duet.py preprocess --cutoff 2026-12-03                                 # Past = sessions before the cutoff
python duet.py licks --participant P01
python duet.py finetune --participant P01 --lora                              # or full fine-tuning without --lora
python duet.py generate --midi data/raw/P01/<take>.mid --start 30 --end 45 --model personal --participant P01 --out cont.mid
python duet.py jam --participant P01 --mode callresponse --model personal --in MidiKeys --gap-beats 2
python duet.py jam --participant P01 --fake-midi data/raw/P01/<take>.mid --model dummy --dry-run   # no keyboard needed

python evaluate.py style --participant P01
python evaluate.py classifier
python evaluate.py memorization --participant P01
python evaluate.py latency logs/*.jsonl --by mode,condition
python evaluate.py study results/questionnaire.csv
```

Add `--help` to any command for its options. Outputs: `data/` (recordings, processed sessions,
licks), `models/`, `logs/` (one `.jsonl` + two-track `.mid` per jam) and `results/`. All four are
gitignored; participant data never goes into git.

## How it works

- **Preprocessing:** applies the sustain pedal, drops notes under 30 ms and trims leading silence.
  It then splits Past/Present by date and holds out 10% of Past for validation. Training data is
  augmented by transposition (−5…+6 semitones). Sequences use the `anticipation/tokenize.py`
  format, except that chunks are cut at the 100 s time limit instead of being dropped, so sparse
  playing is kept.
- **Dropped licks:** 4–6-note motifs of (interval, IOI in 16ths) on the top line, scored by
  `drop_score = freq_past / (freq_present + eps)`.
- **Sampler:** follows `anticipation.sample.add_token`, with masks for instrument and pitch range
  and a KV cache. On an M-series Mac a 2-bar answer takes about 0.2–0.5 s.
- **Jam modes:**
  - **Call-and-response:** after `gap_beats` of silence the model answers for `response_bars`,
    starting on the next beat. It stops if you play again (`polite`).
  - **Simultaneous:** comps below middle C every `hop_beats`.
  - **Lick injection:** with probability `lick_prob`, a dropped lick is placed at the start of
    the AI's phrase.
  - **Keys:** **q** quit, **+/−** lick probability, **space** pause.
- **Blind conditions:** `--model personal|base|other:P03` is logged as the condition. The screen
  only shows `--partner-label`.

## Limitations

- The model has no velocity; AI notes copy the human's recent velocity.
- Human and AI notes are both piano (instrument 0) in the model's context.
- "Silence" in call-and-response means all keys are released; the sustain pedal is ignored.
