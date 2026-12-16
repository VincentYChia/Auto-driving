# Instructor cues v0: hand-annotated context for the 0.8B (from 2026-12-03)

**Decision** (`docs/training_data/README.md` D12, the researcher 2026-12-03): "feel free to change the training data.
It is important however to do so iteratively with good documentation. This should not yet be fully automated data
annotation yet, to do so we will probably use a larger model vision model honestly. But for now just annotate a couple
hundred or so yourself and we will use that."

**Why:** the context study (`docs/archive/CONTEXT_PLAN.md`, Results) showed that the default system ignores cue lines it was
never trained on. To use the reasoner's cues, the 0.8B must see them in training. v0 is the first, small, hand-made set.

## What a cue is
The reasoner is "a very chill hands off driving instructor" (the researcher, 2026-12-02) that casually mentions what
might be slightly troublesome, in general terms. So a cue line:
- **describes, never instructs:** "car ahead stopped", not "stop" or "slow down";
- **uses only what has happened up to the moment of planning:** the front camera now and 1 s earlier, and what a
  careful observer would know from them; nothing from the future (not what the car ahead will do next);
- **mentions only what matters for the next few seconds** of our drive; ordinary traffic flowing normally is not
  mentioned ("nothing notable" is a valid and common answer);
- **is short:** at most three cues, most important first.

Format, one line: `Instructor: <cue>; <cue>.` or `Instructor: nothing notable.`

## Vocabulary (v0, with the v0.1 additions)
Preferred phrases (small variations are fine when a scene needs them; new phrases are noted in the annotation's
`notes` and added here in the next version):

| Topic | Phrases |
|---|---|
| Car ahead | car ahead stopped · car ahead braking · slow car ahead · car close ahead · queue ahead · car ahead pulling away · *v0.1:* truck ahead stopped · bus ahead stopped · slow bus ahead |
| Crossing and turning traffic | car crossing ahead · car turning in ahead · oncoming car turning |
| Beside us | car on left · car on right · car merging from left · car merging from right · *v0.1:* truck on left · truck on right · bus on left · stopped bus on right · stopped truck on right · *v0.2:* bus on right · *v0.3:* truck ahead · oncoming traffic |
| Bikes and pedestrians | pedestrian ahead · pedestrian on left · pedestrian on right · pedestrian crossing · bike ahead · bike on left · bike on right |
| Road and signals | red light ahead · light turning · intersection ahead · crosswalk ahead · upcoming left turn · upcoming right turn · parked cars on right · narrow road · construction ahead · stop sign ahead · speed bump ahead · parked cars on left |
| Emergency vehicles | fire truck ahead · fire truck on left · *v0.1:* ambulance ahead · *v0.3:* ambulance on left |
| *v0.3:* Rail | railroad crossing ahead |

## How the scenes are annotated
- **Sheets:** each scene is shown as the front camera at the moment of planning (large), the front camera 1 s earlier
  (small), a top-down sketch of the recorded road users (ego at the bottom centre, pointing up; boxes with speed
  arrows; 1 s earlier faintly), our speed and the route command. The sketch is a fact check (is the car ahead really
  moving?), not the annotator: a cue names what the camera shows.
- **Annotator:** this Claude session (v0), scene by scene, with a note where the scene is ambiguous.
- **Scene choice:** stratified so that the cases behind the remaining collisions are well represented (cars stopped
  or braking ahead, pulling away at low speed, cars close or cutting in, bikes and pedestrians) next to random scenes.
  The log-based rules of `pilot_sft/heads/cues.py` only pick candidates; they never write the cue.
- **Splits:** about 200 scenes from the 0.8B's training pool (the v1-hard view's training split; never dev-v2,
  navtest, navhard or warmup) and about 100 dev-v2 scenes kept for measuring whether a model trained with cues reacts
  to them (never trained on).

## Annotator's rules (v0, written before the first scene)
- **Car ahead** (our lane, within about 40 m): mentioned only when it is stopped, braking, clearly slower than us, or
  close for our speed. Two or more stopped or crawling cars in our lane: "queue ahead".
- **Signals:** "red light ahead" only when the light facing us is clearly red; otherwise "intersection ahead" when
  one is within about 40 m and relevant (we will cross or turn there).
- **Pedestrians and bikes:** mentioned when within about 25 m and on or next to our path (crossing, at the kerb by our
  lane, riding in or beside our lane); not people far off on a sidewalk.
- **Beside us:** "car merging from ..." when a car alongside moves toward our lane; a car simply alongside is mentioned
  only when it is close and we may change lanes or turn across it.
- **Route:** "upcoming left/right turn" when the command is a turn and the turn is visible ahead.
- **Road:** "narrow road" or "parked cars on right" only when they visibly tighten our lane.
- **Order and length:** most collision-relevant first; at most three; "nothing notable" when nothing applies.
- **Uncertain scenes:** the cue says only what is clear; doubts go in `notes`.
- **Vehicle words (added in v0.1):** "car" stands for any vehicle. "Truck" or "bus" is named only when the vehicle is
  large and its size matters: it blocks the view ahead ("bus ahead stopped") or takes extra width beside us ("truck on
  right"). Emergency vehicles are always named. A motorcycle is a "bike" (the logs label it as a bicycle).

## Files
- `scenes_v0.jsonl`: the chosen scenes (token, log, split, stratum, seed), written before annotation.
- `annotations_v0.jsonl`: one line per scene: `token`, `log`, `split`, `cue` (the line), `notes`, `annotator`,
  `version`, `time`.
- `scenes_v0_1.jsonl`, `annotations_v0_1.jsonl`: the same for v0.1 (scene names U001-U200).
- `scenes_v0_2.jsonl`, `annotations_v0_2.jsonl`: the same for v0.2 (scene names V001-V200).
- `scenes_v0_3.jsonl`, `annotations_v0_3.jsonl`: the same for v0.3 (scene names W001-W200; the scene list also records `over_plan_m`, the default system's planned minus the human's driven distance at 4 s, which the annotator did not see).
- The sheets (camera images) stay on Anvil and this PC; they are never committed (nuPlan images).

## Versions
- **v0 (2026-12-03, 10:45-10:53):** first hand pass by this session: 300 scenes (200 from the v1-hard training view, 100 from dev-v2), 50 sheets of 6, every scene seen and annotated once. New phrases added during v0: stop sign ahead, speed bump ahead, fire truck ahead, fire truck on left (listed above).
- **v0.1 (2026-12-03, 11:17-11:31):** 200 more training scenes that the default system has **not** memorized: drawn from the v1-full-thin training view minus every scene of the v1-hard training view the 0.8B was trained on (by scene id; corrected 2026-12-03 20:30: the logs overlap, since v1-hard's training scenes come from 1,268 of v1-full-thin's 1,270 training logs, so these are new frames of drives the 0.8B has seen, not new drives) (`cue_sheets.py select --train-view v1-full-thin-p12 --exclude-view v1-hard-p12 --prefix U --seed 1`). Why: the 0.8B fits its v1-hard training scenes almost exactly, so on those scenes a cue has nothing left to fix and teaches little (`docs/archive/CONTEXT_PLAN.md` section 4). Same guide, same annotator, 34 sheets of 6. New phrases: the truck and bus variants and ambulance ahead (marked *v0.1* above), with the vehicle-word rule.
- **v0.2 (2026-12-03, 11:42-11:54):** 200 more unseen training scenes, from 400 logs that neither v0 nor v0.1 used (`cue_sheets.py select ... --exclude-logs-of scenes_v0.jsonl,scenes_v0_1.jsonl --prefix V --seed 2`; 316 logs excluded), so no near-repeats across versions. Same guide and annotator. New phrase: bus on right. People walking behind a railing or bollards set back from the road are not mentioned (as in v0.1).

## v0 in numbers
- **Scenes** (`scenes_v0.jsonl`, chosen by `pilot_sft/heads/cue_sheets.py select`, seed 0): training 200 = stopped car ahead while we are slow 40, stopped car ahead while we move 15, braking or slower car ahead 30, close car or cut-in 20, bike or pedestrian 30, car alongside 15, random 50 (candidates: 5,664 scenes from 400 random training logs); dev-v2 100 = all 35 collision scenes of the default system at 90% speed, 40 by the same strata, 25 random.
- **Cues** (`annotations_v0.jsonl`): 31 phrases; most used: car ahead stopped 49, pedestrian on right 46, upcoming left turn 39, queue ahead 38, slow car ahead 33, nothing notable 33, upcoming right turn 33, pedestrian crossing 30, crosswalk ahead 26, car crossing ahead 24, intersection ahead 21, car on left 20, car close ahead 19, car on right 16.
- **Against the selection flags** (checked after annotating; the flags never wrote a cue): a matching cue in 41 of 50 scenes flagged "stopped car ahead" while we were slow, 34 of 40 bike-or-pedestrian scenes, 25 of 40 braking-or-slower scenes, but only 7 of 20 "stopped car ahead" while we moved, 13 of 25 close-or-cut-in and 10 of 20 car-alongside scenes: the rules flag cars that a calm instructor does not mention (parked cars inside the 40 m corridor, a car at a distant signal, a car alongside in its own lane). 54 of 70 random scenes and 31 of 35 dev collision scenes got at least one cue. (Recounted at v0.1 with the written match below; the first count, 42/9/25/12/34/10, used an unrecorded looser match.)
- **Match used for the flag check:** stopped car ahead = car ahead stopped, queue ahead, car close ahead, car ahead pulling away, truck/bus ahead stopped; braking or slower = car ahead braking, slow car/bus ahead, car close ahead, queue ahead, car/truck/bus ahead stopped; close or cut-in = car close ahead, merging, car turning in ahead, car crossing ahead; bike or pedestrian = any bike or pedestrian phrase; alongside = car/truck/bus on left/right, stopped bus/truck on right, merging.
- **Limits of v0:** one annotator, no second pass; distances and speeds partly read from the top-down sketch; traffic light colours are often too small to read and were then written as "intersection ahead"; a few dev scenes have no frame from 1 s earlier in the archive.

## v0.1 in numbers
- **Scenes** (`scenes_v0_1.jsonl`, seed 1, all training, 146 logs, none of its scenes in the v1-hard view): stopped car ahead while we are slow 40, stopped car ahead while we move 15, braking or slower car ahead 30, close car or cut-in 20, bike or pedestrian 30, car alongside 15, random 50. Candidates available per stratum: 797 / 74 / 111 / 59 / 724 / 1,488 / 2,431.
- **Cues** (`annotations_v0_1.jsonl`): 35 phrases besides "nothing notable"; 26 scenes "nothing notable", 78 one cue, 77 two, 19 three. Most used: pedestrian on right 45, car ahead stopped 27, queue ahead 24, upcoming left turn 20, parked cars on right 17, crosswalk ahead 16, pedestrian crossing 14, car on left 13, car on right 13, intersection ahead 13.
- **Against the selection flags** (same match as v0): 38 of 40 stopped-while-slow, 27 of 30 bike-or-pedestrian, 8 of 15 stopped-while-moving, 7 of 15 alongside, 6 of 20 close-or-cut-in, 7 of 30 braking-or-slower; 37 of 50 random scenes got a cue. The braking-or-slower flag agrees much less than in v0: in these scenes it mostly picks a car in another lane or one far ahead at a light.
- **Scenes of note:** many hotel driveways (Las Vegas porte-cochères) with people, taxis and open doors, where the useful cue is "pedestrian ahead" or "car crossing ahead" rather than a lane rule; three pairs of near-repeats from one log each (U082 and U106, U107 and U143, U139 and U165) kept as drawn, annotated alike.
- **Limits:** as v0; in addition, the sheets' top-down sketch was the only source for road users outside the front camera (a cyclist beside us, U163), so those cues rest on the logs' boxes, not the image.

## v0.2 in numbers
- **Scenes** (`scenes_v0_2.jsonl`, seed 2, all training, 156 logs, none shared with v0 or v0.1, none of its scenes in the v1-hard view): the same strata and quotas as v0.1. Candidates available per stratum: 749 / 43 / 84 / 60 / 687 / 1,488 / 2,392. Several Las Vegas junctions recur from different logs (the corner by the Paris hotel, waiting to turn right past a crowd, appears about ten times), annotated alike.
- **Cues** (`annotations_v0_2.jsonl`): 34 phrases besides "nothing notable"; 37 scenes "nothing notable", 87 one cue, 64 two, 12 three. Most used: pedestrian on right 29, upcoming left turn 22, car on right 22, car ahead stopped 22, queue ahead 17, upcoming right turn 17, pedestrian crossing 16, parked cars on right 12.
- **Against the selection flags** (same match): 37 of 40 stopped-while-slow, 24 of 30 bike-or-pedestrian, 9 of 15 alongside, 10 of 20 close-or-cut-in, 6 of 30 braking-or-slower, 2 of 15 stopped-while-moving; 35 of 50 random scenes got a cue. As in v0.1, the braking-or-slower and stopped-while-moving flags mostly pick cars outside our lane or far ahead.
- **All three versions together:** 600 training scenes (200 the default system trained on, 400 it never saw) and 100 dev-v2 scenes.

## v0.3: scenes where the default system disagrees with the human driver (2026-12-03, 13:07-13:17)
- **Why a new way of choosing:** iteration 3 (`docs/archive/CONTEXT_PLAN.md` section 4) showed that a cue branch on the frozen default system learns from lines where the line explains how the human drove differently from the default. So v0.3 picks unseen training scenes by that difference, not by log-based flags.
- **How (`pilot_sft/heads/cue_candidates.py`, then `cue_sheets.py select-candidates`):** the default system's path (full speed, deterministic, 2 steps) on 5,985 unseen training scenes (no scene in the v1-hard view; logs not used by v0-v0.2) from 400 logs; 5,423 have the frames the sheets need. At full speed the default plans 2.6 m farther at 4 s than the human drove on average (27.6 against 25.0 m; median +2.7 m, 95th percentile +8.8 m), so the first bar of 3 m picked half the scenes and was raised: O = plans more than 8 m farther (424 candidates, 120 drawn, at most 3 per log), U = more than 4 m shorter (256, 30 drawn), G = random among the rest (50). 139 logs. The annotator saw the usual sheets, not the strata or the distances.
- **Cues:** 33 phrases besides "nothing notable"; 36 scenes "nothing notable", 74 one cue, 68 two, 22 three. Most used: crosswalk ahead 46, pedestrian on right 34, upcoming left turn 27, intersection ahead 19, red light ahead 14, car on right 13, car on left 12, car crossing ahead 11. New phrases: truck ahead, oncoming traffic, railroad crossing ahead, ambulance on left.
- **Finding: where the default plans far beyond the human, the reason is mostly a traffic control.** In stratum O, 57 of 120 lines name a crossing, red light, stop sign, junction or railroad crossing, only 8 a stopped or slow road user, and 19 say "nothing notable" (the human was simply slower). NAVSIM v1's score has no traffic-light or stop-sign term, so a model that learns from these lines to slow for traffic controls will lose progress there without a score credit, while a real car must stop. **Open decision for the researcher** before v0.3 trains anything: keep these lines (behave like the human), or leave the traffic-control phrases out of training for the NAVSIM work.
