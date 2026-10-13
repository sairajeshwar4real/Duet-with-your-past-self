# Duet With Your Past Self

A musician improvises on a **MIDI keyboard** over ~4 weeks. A pretrained symbolic music
transformer (the [Anticipatory Music Transformer](https://github.com/jthickstun/anticipation))
is fine-tuned on only their **early ("Past") sessions**. When they play, the system jams
along as "last month's you": it answers their phrases, comps underneath them, and now and
then plays licks they used to play but have since dropped.

We then measure (1) objectively whether the model sounds more like their *past* self than
their *present* self or a generic model, and (2) in a small user study (4–6 people) whether
playing with your past self feels funny, uncomfortable, or something else.

Constraints: macOS on Apple Silicon (`mps`, with CPU fallback), Python 3.10+, fixed tempo
with a click track, MIDI keyboard input only.

---

## Setup

```bash
cd duet-past-self
python3 -m venv .venv                 # any Python >= 3.10 (developed on 3.13)
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt       # includes anticipation from GitHub:
                                      #   pip install git+https://github.com/jthickstun/anticipation.git
pytest                                # ~60 tests, no MIDI hardware or model download needed
```

The base checkpoint `stanford-crfm/music-small-800k` (GPT-2, ~128M parameters, ~0.5 GB)
downloads into the Hugging Face cache the first time a model is loaded. Optional: the
REMI fallback backend needs `pip install miditok`.

All settings live in **`config.yaml`** (paths, tempo, MIDI ports, sampling, jam and
evaluation parameters). Every command takes `--config PATH` and `--help`.

## Mac MIDI setup

1. **Keyboard**: plug in the USB keyboard and check it appears:
   `python -m duet.midi_io --list` (`--monitor` prints incoming notes).
2. **Hearing the AI**: by default `duet.jam` creates a **virtual MIDI port "Duet AI"**.
   Open **GarageBand**, create a *Software Instrument* track (e.g. a piano or Rhodes) and
   arm it for recording. GarageBand listens to *all* MIDI inputs, so it plays both your
   keyboard and the "Duet AI" port. To give the AI a different sound, use Logic/MainStage,
   or set `midi.ai_channel` and filter by channel in your DAW.
3. **Alternative: IAC Driver.** Open *Audio MIDI Setup* → *Window → Show MIDI Studio* →
   double-click **IAC Driver** → tick *Device is online*. Then pass `--out "IAC Driver Bus 1"`
   (or set `midi.output_port` in `config.yaml`).
4. **Click**: `--click` sends a metronome with a one-bar count-in on MIDI channel 10 (GM
   drums) to the same output, so GarageBand's drum kit or any GM synth on channel 10 plays it.
   Your backing loop (e.g. a 12-bar blues in GarageBand) should run at the same tempo.

## Workflow

| Step | Command | Output |
|------|---------|--------|
| 1. Record (×N over 4 weeks) | `python -m duet.record --participant P01 --loop blues --bpm 90 --click` | `data/raw/P01/2026-10-14_1530_blues.{mid,json}`, `data/raw/sessions.csv` |
| 2. Preprocess | `python -m duet.preprocess` (`--cutoff 2026-10-28` to split by date) | `data/processed/P01/{train,valid}.txt`, `sessions/*.json`, `split.json` |
| 3. Mine dropped licks | `python -m duet.licks --participant P01` | `data/licks/P01.json` + top-10 table |
| 4. Fine-tune | `python -m duet.finetune --participant P01` (or `--lora`) | `models/P01/` + `metrics.json`, `loss.png` |
| 5. Listen | `python -m duet.model --midi take.mid --start 20 --end 30 --model personal --participant P01 --out cont.mid` | continuation MIDI |
| 6. Jam | `python -m duet.jam --participant P01 --mode callresponse --click` | `logs/P01_…jsonl`, `logs/P01_…mid` |
| 7. Evaluate | see below | `results/` |
| 8. Study | `python -m duet.study.analyze results/questionnaire.csv` | `results/study/` |

### 1. Recording

```bash
python -m duet.record --participant P01 --loop blues --bpm 90 --click      # Ctrl-C to stop and save
python -m duet.record --participant P01 --loop modal --bpm 100 --in "Digital Piano"
```

Notes are recorded with velocity and sustain pedal (CC64), timestamped with
`time.perf_counter()`. With `--click`, file time 0 is the first downbeat after the count-in.
Takes are never overwritten.

### 2. Preprocessing

Cleaning: sustain pedal applied to note durations (re-strikes cut sustained notes), notes
shorter than 30 ms dropped, leading silence trimmed, everything merged into one piano part.
Splitting: **Past** = first half of the participant's recording days (or `--cutoff`),
**Present** = the rest; 10% of Past sessions are held out for validation. Training data is
augmented by transposition (−5…+6 semitones, pitches kept within 21–108).

Sequences follow `anticipation/tokenize.py`: each session is `[SEPARATOR]*3 + ops.pad(events)`,
sessions are concatenated, cut into 1023-token chunks, relativized with
`ops.translate(seq, -ops.min_time(seq))`, and prefixed with `AUTOREGRESS`. One deliberate
difference, `preprocess.time_split: true`: the reference drops any chunk spanning ≥ 100 s,
which throws away most *sparse* playing (below ~3.4 events/s, REST padding included). We
cut such chunks at the time limit instead and right-pad them with ignored labels during
training. On sparse synthetic data this kept 49 training sequences instead of 8. Set
`time_split: false` for the exact reference behaviour.

### 3. Dropped licks

The monophonic top line is extracted (onsets within 30 ms form a chord; its highest note is
kept). Motifs are 4–6-note runs of `(interval, IOI in 16ths)` at the session tempo, so they
are transposition- and tempo-invariant. Frequencies are per 1000 notes per period;
`drop_score = freq_past / (freq_present + eps)`, keeping motifs played ≥ 3 times in the Past.
Only *closed* motifs are kept: a motif is dropped if a longer motif containing it has the
same count. Each lick stores a playable example (relative pitches, onsets and durations in beats).

### 4. Fine-tuning

```bash
python -m duet.finetune --participant P01                  # full fine-tune, lr 1e-4
python -m duet.finetune --participant P01 --lora           # LoRA r=16 on attn.c_attn/attn.c_proj, lr 5e-4
python -m duet.finetune --participant P01 --mix-path data/base_style.txt --mix-ratio 0.25   # limit forgetting
```

The HF `Trainer` runs on `mps` (or CPU), with cosine LR, early stopping on validation loss
(patience 2) and the best checkpoint restored. LoRA adapters are merged into the base model
at load time.

### 5. Sampler

`duet.model.AnticipationBackend.continue_notes(history, start_s, end_s, top_p, instrument,
pitch_range, max_notes, time_budget_s, on_note, should_stop, seed)`:

* keeps the last `history_s` (20 s) of notes, relativizes time, pads with REST;
* samples following `anticipation.sample.add_token` (`safe_logits`, `future_logits`,
  `nucleus`), plus masks for the instrument and `pitch_range`;
* uses a **KV cache** within a call: the time offset stays fixed until the 1024-token context
  fills up, then the oldest events are trimmed and the cache is rebuilt. Cached and uncached
  sampling produce identical samples (tested);
* streams notes through `on_note` as soon as they are sampled, and stops at `end_s`,
  `max_notes`, `time_budget_s` or `should_stop()`.

Measured on an Apple Silicon Mac with the base model (warm): **~6 ms per forward pass on MPS**
(~9 ms on CPU). A 2-bar answer at 90 bpm (≈10 notes) takes ~0.2–0.3 s, and its first note
arrives within ~0.03–0.13 s. `anticipation.sample.generate` (no cache) took 2.1 s for a
comparable 8-s continuation, versus 1.2 s cold for ours.
Profile on your machine with `python -m duet.model … --profile`.

Backends: `model.backend: anticipation` (default), `remi` (fallback: small GPT-2 trained
from scratch on MAESTRO with MidiTok REMI tokens, see `duet/remi.py`), or `dummy`
(random walk, for development).

```bash
# REMI fallback: pretrain on MAESTRO, then personalise
python -m duet.finetune --backend remi --from-scratch --midi-dir data/maestro --out models/remi_base
python -m duet.finetune --backend remi --participant P01 --base-model models/remi_base
```

### 6. Jamming

```bash
python -m duet.jam --participant P01 --mode callresponse --model personal --click
python -m duet.jam --participant P01 --mode simultaneous --model base --partner-label "Partner B"
python -m duet.jam --participant P01 --model other:P03 --partner-label "Partner C"
# no keyboard? replay a recording as the "human"; --dry-run also skips MIDI output
python -m duet.jam --participant P01 --fake-midi data/raw/P01/2026-10-14_1530_blues.mid --model dummy --dry-run
```

Keys while jamming: **q** quit · **+ / −** lick probability · **space** pause the AI.

* **Call-and-response**: when you release all keys and stay silent for `gap_beats` (1),
  the model answers for `response_bars` (2) starting on the next beat, using the last 20 s
  (your notes and its own) as context. Notes are scheduled as they are sampled. With
  `polite: true` the answer stops as soon as you play again. An empty answer is resampled
  (`empty_retries`).
* **Simultaneous**: every `hop_beats` (2), the model generates `[next beat + lead,
  … + lookahead_beats]` in `pitch_range` (36–59, below middle C, i.e. comping), replacing
  the not-yet-played part of the previous plan. If generation misses its deadline, the hop
  is skipped (the previous plan keeps playing) and logged. Raise `lead_beats` if many hops
  miss; that buys time at the cost of a slower reaction.
* **Dropped-lick injection**: with probability `lick_prob`, a lick from
  `data/licks/P01.json` (sampled by `drop_score`) is transposed to start at your last pitch,
  placed at the start of the answer/window as AI notes, and the model continues from it.
* **Blind conditions**: `--model personal|base|other:P03` is written to the log as the
  condition; the screen only shows `--partner-label`, and model-loading messages are hidden
  (`--show-condition` to override).
* **Logs**: `logs/<P>_<time>_<mode>_<label>.jsonl` contains every human note, AI note
  (source: model or lick), generation (latency, first-note latency, stop reason), missed
  deadline, injection, polite stop and key press, plus session start/end. The matching
  `.mid` has two tracks: human and AI (as actually played).

### 7. Evaluation

```bash
python -m duet.evaluate.style --participant P01            # generates clips, then analyses
python -m duet.evaluate.classifier                          # all participants
python -m duet.evaluate.memorization --participant P01
python -m duet.evaluate.latency logs/*.jsonl --by mode,condition
```

* **style**: 20 prompts of 8 s from held-out sessions (Past-valid + Present), 8-s
  continuations from `personal` and `base`, plus the real continuation (`real`). Pitch-class,
  interval, IOI and density histograms are compared with real Past, real Present and other
  players (overlap area, KL), alongside real Past vs Present drift and a per-clip
  "overlap(Past) − overlap(Present)" score. Clips are saved as JSON and MIDI under
  `results/P01/generated/`.
* **classifier**: windowed (8-bar) features → logistic regression and random forest. Player
  ID is cross-validated with sessions as groups, then applied to generated clips (share
  labelled as the correct player, personal vs base). A per-participant **Past-vs-Present**
  classifier gives the share of generated clips labelled "Past".
* **memorization**: longest run of top-line intervals (and interval+rhythm) copied from the
  Past training sessions, and the share of generated 8-grams found in training. Real
  held-out continuations are the baseline for how much a player repeats themselves.
* **latency**: generation and first-note latency percentiles, missed-deadline rate, late notes.

### 8. User study

See [`duet/study/questionnaire.md`](duet/study/questionnaire.md): per-jam ratings (1–7)
of enjoyment, "felt like me", amusement and discomfort; the Creativity Support Index; and
the final "which partner was you?" question. Use a counterbalanced order of `personal`,
`base` and `other` under codes A/B/C. Then:

```bash
python -m duet.study.analyze results/questionnaire.csv
```

This produces per-condition descriptives, recognition accuracy with an exact binomial test
against chance, and exploratory Wilcoxon/Friedman tests. With 4–6 participants, report these
descriptively.

---

## Repository layout

```
duet-past-self/
  README.md  requirements.txt  config.yaml  pytest.ini
  duet/
    config.py          # config.yaml -> dataclasses
    midi_io.py         # list/open ports, virtual "Duet AI" port, mock port
    click.py           # beat grid, precise sleep, metronome (ch. 10) with count-in
    record.py          # session logger CLI
    tokens.py          # Note <-> anticipation events, transpose, windowing, MIDI I/O
    preprocess.py      # sustain, cleaning, Past/Present split, augmentation, sequences
    licks.py           # motif mining, drop_score, lick realization
    model.py           # backends, KV-cached constrained sampler, model loading, CLI
    remi.py            # REMI + small GPT-2 fallback backend
    finetune.py        # full / LoRA fine-tuning (and REMI training)
    jam.py             # real-time engine: buffer, scheduler, call-response, simultaneous
    evaluate/          # features, style, classifier, memorization, latency
    study/             # questionnaire.md, analyze.py
  tests/               # synthetic MIDI only; tiny random GPT-2 with the real VOCAB_SIZE
  data/ models/ logs/ results/   # gitignored
```

## Notes and limitations

* The model has no velocity: AI notes use the human's recent average velocity
  (`jam.ai_velocity` to fix it).
* History and AI notes are all instrument 0 (piano), so the model doesn't distinguish who
  played what. Simultaneous mode keeps them apart by register (`pitch_range`).
* In call-and-response, "silence" means all keys released. A held sustain pedal does not
  delay the answer.
* Participant data stays local (`data/`, `models/`, `logs/` and `results/` are gitignored).
