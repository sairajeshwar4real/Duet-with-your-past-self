# Duet With Your Past Self: Session Questionnaire

**Procedure (per participant, ~45 min).** After the 4-week recording period, the participant
jams with each partner in a counterbalanced (Latin-square) order. Each partner is shown only
as a code ("Partner A", "Partner B", "Partner C"); the experimenter's sheet maps codes to conditions:

| Condition  | `--model`     | What it is                                  |
|------------|---------------|---------------------------------------------|
| `personal` | `personal`    | fine-tuned on this participant's Past       |
| `base`     | `base`        | the pretrained model, no personalization    |
| `other`    | `other:PXX`   | fine-tuned on another participant's Past    |

Each jam lasts ~4 minutes (same loop and tempo in all conditions; mode as planned:
call-and-response first, simultaneous optional). Fill in **Part A** right after each jam and
**Part B** once at the end. Record answers in `results/questionnaire.csv` (one row per
participant × jam; template below).

---

## Part A: after each jam (Partner ___)

Rate how much you agree, **1 = strongly disagree … 7 = strongly agree**.

| Column         | Item                                                                  |
|----------------|-----------------------------------------------------------------------|
| `enjoyment`    | I enjoyed playing with this partner.                                  |
| `felt_like_me` | This partner played like me.                                          |
| `amusement`    | Playing with this partner was funny / amusing.                        |
| `discomfort`   | Playing with this partner felt uncomfortable or uncanny.              |

**Creativity Support Index** (Cherry & Latulipe, 2014), **0 = highly disagree … 10 = highly agree**
(the CSI's "system / tool" wording is replaced by "this partner"):

| Column           | Factor        | Item                                                                         |
|------------------|---------------|------------------------------------------------------------------------------|
| `csi_collab_1`   | Collaboration | This partner allowed me to work with others easily.                          |
| `csi_collab_2`   | Collaboration | It was really easy to share ideas and designs with this partner.             |
| `csi_enjoy_1`    | Enjoyment     | I would be happy to use this partner on a regular basis.                     |
| `csi_enjoy_2`    | Enjoyment     | I enjoyed using this partner.                                                |
| `csi_explore_1`  | Exploration   | It was easy for me to explore many different ideas, options, or outcomes.    |
| `csi_explore_2`  | Exploration   | This partner was helpful in allowing me to track different ideas.            |
| `csi_express_1`  | Expressiveness| I was able to be very creative while playing with this partner.              |
| `csi_express_2`  | Expressiveness| This partner allowed me to be very expressive.                               |
| `csi_immerse_1`  | Immersion     | My attention was fully tuned to the activity, and I forgot about the partner.|
| `csi_immerse_2`  | Immersion     | I became so absorbed in the activity that I forgot about the partner.        |
| `csi_effort_1`   | Results Worth Effort | I was satisfied with what I got out of the jam.                       |
| `csi_effort_2`   | Results Worth Effort | What I was able to produce was worth the effort.                      |

Open question (`comments`): *What, if anything, felt familiar? What was funny or strange?*

---

## Part B: once, after all jams

1. **`guessed_self`**: *One of the partners was trained on recordings of your own playing
   from the first weeks of this study. Which partner was "you"?* (A / B / C / don't know)
2. `guess_confidence`: How confident are you? (1 = guessing … 7 = certain)
3. *(optional)* CSI paired factor comparisons (15 pairs; for each pair, which factor matters
   more for jamming?). Record each factor's count (0–5) in `csi_w_collab`, `csi_w_enjoy`,
   `csi_w_explore`, `csi_w_express`, `csi_w_immerse`, `csi_w_effort`. Without them the
   analysis uses equal weights.
4. Semi-structured interview (record audio, with consent): *Did you hear licks you used to
   play? How did that feel? Funny, nostalgic, uncomfortable, something else?*

Repeat the Part B answers (`guessed_self`, `guess_confidence`, weights) on every row of that participant.

---

## CSV template (`results/questionnaire.csv`)

```csv
participant,jam_order,partner_code,condition,mode,enjoyment,felt_like_me,amusement,discomfort,csi_collab_1,csi_collab_2,csi_enjoy_1,csi_enjoy_2,csi_explore_1,csi_explore_2,csi_express_1,csi_express_2,csi_immerse_1,csi_immerse_2,csi_effort_1,csi_effort_2,guessed_self,guess_confidence,comments
P01,1,A,base,callresponse,5,2,4,2,6,5,6,7,6,5,6,6,7,6,6,6,C,5,"nice but generic"
P01,2,C,personal,callresponse,6,6,6,4,7,7,8,8,7,6,8,7,8,8,7,8,C,5,"it played my old blues run!"
```

Analyse with `python -m duet.study.analyze results/questionnaire.csv`.
