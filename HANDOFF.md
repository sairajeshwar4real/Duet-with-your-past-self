# HANDOFF: "Duet With Your Past Self" project state

Read this first when continuing work in a new session.

## Context
Research codebase built from the brief `../duet_claude_code_prompt.md` (read it for full requirements).
Repo: `duet-past-self/` inside ".../Leiden University/Year 1/Semester 1/CC" (the path contains spaces, so quote it).
Git repo, one commit per stage (Stage 0–8) plus an improvements commit. Git identity is already configured.
Commit trailer to use: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
User rule: ask before installing anything system-wide. Everything so far is in a project-local venv.

## Environment
- macOS, Apple Silicon, MPS available. Only Python is miniconda 3.13 → venv at `.venv` (gitignored).
- Always use `.venv/bin/python` (or `source .venv/bin/activate`).
- Installed in venv: torch 2.14, transformers 5.19, peft 0.21, mido, python-rtmidi, pretty_midi, numpy, scipy,
  scikit-learn, matplotlib, pandas, pyyaml, pytest, anticipation (from GitHub), miditok 3.1 + symusic 0.6.
- Checkpoint `stanford-crfm/music-small-800k` is cached in `~/.cache/huggingface`. Its "token_out_embeddings UNEXPECTED"
  load warning is harmless: that key is None and the config has `tie_word_embeddings: true`.
- transformers 5 API: `TrainingArguments` has no `warmup_ratio`; we pass `warmup_steps=<float ratio>`.
  Uses `eval_strategy` and `use_cpu`.
- zsh: don't put `--config PATH` inside one shell variable (zsh doesn't word-split); use `--config=PATH`.

## Tests
`.venv/bin/python -m pytest` → 61 passed, ~10 s. No hardware, no downloads.
Tiny random GPT-2 with the real `VOCAB_SIZE` (fixture `tiny_model_dir` in `tests/conftest.py`).
Synthetic MIDI helpers: `random_notes`, `write_session_midi`.

## Layout
All modules have argparse CLIs with `--help`, use `logging` (not prints), and read `config.yaml` via `duet/config.py`.

- `config.yaml` / `duet/config.py`: dataclasses per section (paths, tempo, midi, click, record, preprocess, licks,
  model (+remi), finetune, jam, evaluate). `cfg.path(name)` / `cfg.resolve(p)` resolve relative to the repo root.
- `duet/tokens.py`: `Note(onset_s, dur_s, pitch, velocity)` (frozen); `notes_to_events` / `events_to_notes`
  (10 ms ticks, dur clamped to [1, MAX_DUR-1]), transpose, window, relativize, clip_durations, check_model_range,
  read_midi_notes, write_midi (multi-track).
- `duet/midi_io.py`: list/open ports, virtual "Duet AI" output (verified working), `MockOutput` (records (time, msg)),
  `--list` / `--monitor`.
- `duet/click.py`: `sleep_until` (coarse sleep + 2 ms spin), `Grid` (bpm, next_beat, quantize),
  `Metronome` (ch 10, count-in placed before t0).
- `duet/record.py`: `Recorder` (rtmidi callback, perf_counter), `messages_to_midifile`, `save_session` →
  `data/raw/P01/<YYYY-MM-DD_HHMM>_<loop>.mid` + `.json` sidecar + `data/raw/sessions.csv`; never overwrites.
- `duet/preprocess.py`:
  - `apply_sustain`: CC64, with re-strikes cutting sustained notes.
  - Cleaning: drop notes with raw duration < 30 ms, trim leading silence, merge to instrument 0.
  - `discover_sessions`.
  - `split_sessions`: Past = the first ceil(half) of recording DAYS, or before a cutoff date. 10% of Past → valid (at least 1 if there are ≥ 2 Past sessions).
  - Transposition augmentation −5..+6, kept within 21–108, train only.
  - `build_sequences`.
  - Outputs: processed session JSONs at `data/processed/P/sessions/*.json` (period `past_train` / `past_valid` / `present`), `split.json`, `train.txt` / `valid.txt`. `load_processed_sessions` is used by every later stage.
  - **Deviation from the reference:** `time_split=True` (default) cuts chunks when the relativized time would reach MAX_TIME, instead of dropping them. The reference drops 1023-token chunks spanning ≥ 100 s, which loses sparse playing; on synthetic data this changed 8 → 49 train sequences. Short sequences (≥ 16 events) are allowed. `time_split=False` gives the exact reference behaviour (+ `tail_window`).
- `duet/licks.py`:
  - Mining:
    - `top_line`: onsets within 30 ms form a chord; keep the highest pitch.
    - Phrases split at gaps > 2 beats.
    - Motif = tuple of (interval, IOI in 16ths), 4–6 notes long.
    - Frequency per 1000 top-line notes; `drop_score = f_past / (f_present + eps)`; keep past_count ≥ 3.
    - Closed-motif filter (`closed_only`). Each lick stores a playable example.
  - Used by jam: `load_licks`, `choose_lick` (weighted by score), `realize_lick` (anchor pitch, octave-shift to fit range).
  - Output: `data/licks/P.json`.
- `duet/finetune.py`:
  - `pick_device`.
  - `SequenceDataset`: right-pads variable lengths, labels −100, attention_mask.
  - `mix_sequences`.
  - `apply_lora`: regex target `.*\.attn\.(c_attn|c_proj)$`, fan_in_fan_out; verified it hits attention only.
  - `finetune()`: HF Trainer, EarlyStopping only if a validation split exists. Saves to `models/P/` + `duet_meta.json` + `metrics.json` + `loss.png`.
  - `finetune_remi` + CLI flags `--backend remi --from-scratch --midi-dir`.
- `duet/model.py`:
  - `note_mask`.
  - `_Stepper`: KV cache via `past_key_values`; logits → float on CPU.
  - `sample_events`, following `add_token`:
    - `safe_logits` with idx = len(z+ctx+new) − 1.
    - `future_logits` on the time step; the note mask on the note step; then `nucleus`.
    - Fixed time offset. When the context is full, trim to `trim_to_tokens` and rebuild the cache.
    - Stops on end / max_notes / time_budget / should_stop; returns a stats dict.
  - Backends:
    - `Backend` ABC with `continue_notes(history, start_s, end_s, top_p, instrument, pitch_range, max_notes, time_budget_s, on_note, should_stop, seed, velocity)` and `last_stats`.
    - `AnticipationBackend`: history_s window, relativize, REST padding, absolute-time output, streaming via `on_note`.
    - `DummyBackend`: random walk, optional latency.
  - Loading: `resolve_model_spec` (personal | base | other:P03 | dummy | path), `load_lm` (merges LoRA adapters), `load_backend`.
  - CLI: continuation of a MIDI file; `--profile` compares with `anticipation.sample.generate`.
- `duet/remi.py`: REMI fallback (miditok, 8 positions/beat, no tempo/time-signature tokens). `RemiBackend` with
  bar/position tracking and pitch/start masks; `train_remi`. Not trained on MAESTRO (no data downloaded).
- `duet/jam.py`:
  - Components: `JsonlLogger`; `NoteBuffer` (finished and held human notes, AI notes, snapshot with provisional durations); `Scheduler` (heap, own thread, spin timing, `cancel_from(t, tag)`, re-trigger handling, performed log); `JamEngine`.
  - callresponse:
    - Triggers when all keys are released, after `gap_beats` of silence, if there are new human notes.
    - start = next beat after now + margin.
    - Notes are scheduled as they stream in; late notes are dropped and logged.
    - Polite stop cancels tag "response". Empty answers are resampled (`empty_retries`).
  - simultaneous:
    - Every hop_beats, the window [next_beat + (lead_beats − 1), + lookahead_beats] is generated in `pitch_range`.
    - Time budget = until the window start.
    - On a miss: skip the hop and log it. Otherwise cancel tag "comp" from the window start and reschedule.
  - Lick injection (`lick_prob`): the lick is placed at the window start and the model continues after it.
  - `FakePlayer` (`--fake-midi`, `--speed`).
  - `KeyboardControls` (q, +/−, space; cbreak mode; disabled if not a TTY).
  - `--dry-run` uses `MockOutput`.
  - Blind mode hides model-loading logs unless `--show-condition`.
  - Warm-up generation at startup.
  - Saves `logs/<P>_<ts>_<mode>_<label>.jsonl` and `.mid` (human + performed AI).
- `duet/evaluate/features.py`: histograms as raw counts: pitch_class (12), interval (25, top line, clipped ±12),
  ioi (17, 16ths), density (17, notes/bar in bins of 2). Plus normalize, pool, feature_vector (hists + 5 scalars =
  76 dims), windows.
- `duet/evaluate/style.py`: `overlap_area`, `kl_divergence`. `generate_clips` takes prompts from valid/present/both and saves
  `results/P/generated/<model>.json` + MIDI, including "real" continuations. `analyse` → `style.csv`, `style_clips.csv`
  (per-clip past-minus-present), figures.
- `duet/evaluate/classifier.py`: player ID (LR + RF, StratifiedGroupKFold by session) applied to generated clips;
  a per-participant Past-vs-Present classifier → share of clips labelled past. Writes `results/classifier*.csv` and a confusion-matrix PNG.
- `duet/evaluate/memorization.py`: `NgramIndex`, longest copied interval run (binary search), share of 8-grams found in
  training; interval and interval+IOI variants; "real" clips as the baseline.
- `duet/evaluate/latency.py`: parses jam JSONL; latency/first-note percentiles, missed rate, late notes, headroom;
  `--by mode,condition`.
- `duet/study/questionnaire.md`: 1–7 items (enjoyment, felt_like_me, amusement, discomfort), 12 CSI items on a 0–10 scale with optional weights, guessed_self, and a CSV template.
- `duet/study/analyze.py`: CSI formula, descriptives, recognition + binomial test, Wilcoxon/Friedman, plots → `results/study/`.
- `README.md`: setup, Mac MIDI (virtual port / IAC / GarageBand), full workflow, design notes, measured
  latencies, limitations.

## Verified results (real base model, Apple Silicon)
- Warm: ~6 ms/forward on MPS, ~9 ms on CPU. A 2-bar answer takes ≈ 0.2–0.3 s; the first note arrives in 0.03–0.13 s.
- Cached sampler 1.16 s vs `anticipation.sample.generate` 2.09 s (8 s continuation, cold).
- Dry-run jam with the real model: callresponse gave 6 answers with 0 late notes; simultaneous ran 12 hops with 2 missed
  (dense hops exceeded the 0.615 s budget at 90 bpm).
- A full end-to-end run on synthetic data with LoRA (3 steps) went through every CLI. The metrics are meaningless (synthetic
  data, no real training).

## Known caveats / not done
- No real keyboard or GarageBand test yet; MIDI was tested only via mock ports and `--fake-midi`.
- Call-and-response only answers after all keys are released and ≥ 1 beat of silence, so dense takes give
  `generations=0`. The sustain pedal is ignored for the silence check.
- The model has no velocity (the AI uses the human's recent mean). History and AI notes are both instrument 0.
- The REMI fallback is untrained, and no base-style data has been provided for `--mix-path`.
- No real participant data exists yet (`data/`, `models/`, `logs/`, `results/` are absent and gitignored).

## Suggested next steps
1. Record a test take with pauses (`python -m duet.record --participant P01 --loop blues --bpm 90 --click`),
   then dry-run the jam with `--fake-midi <that file>` (replace the placeholder; `<...>` breaks in zsh).
2. Test live with a keyboard + GarageBand; tune `gap_beats`, `lead_beats`, `top_p`.
3. After ≥ 2 weeks of data: preprocess → licks → finetune (compare full vs LoRA) → style/classifier/memorization.
4. Pilot the questionnaire; counterbalance the personal/base/other conditions.
