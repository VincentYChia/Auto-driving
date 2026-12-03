# Instructor cues v0: hand-annotated context for the 0.8B (from 2026-12-03)

**Decision** (`docs/training_data/README.md` D12, the researcher 2026-12-03): "feel free to change the training data.
It is important however to do so iteratively with good documentation. This should not yet be fully automated data
annotation yet, to do so we will probably use a larger model vision model honestly. But for now just annotate a couple
hundred or so yourself and we will use that."

**Why:** the context study (`docs/CONTEXT_PLAN.md`, Results) showed that the default system ignores cue lines it was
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

## Vocabulary v0
Preferred phrases (small variations are fine when a scene needs them; new phrases are noted in the annotation's
`notes` and added here in the next version):

| Topic | Phrases |
|---|---|
| Car ahead | car ahead stopped · car ahead braking · slow car ahead · car close ahead · queue ahead · car ahead pulling away |
| Crossing and turning traffic | car crossing ahead · car turning in ahead · oncoming car turning |
| Beside us | car on left · car on right · car merging from left · car merging from right |
| Bikes and pedestrians | pedestrian ahead · pedestrian on left · pedestrian on right · pedestrian crossing · bike ahead · bike on left · bike on right |
| Road and signals | red light ahead · light turning · intersection ahead · crosswalk ahead · upcoming left turn · upcoming right turn · parked cars on right · narrow road · construction ahead |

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

## Files
- `scenes_v0.jsonl`: the chosen scenes (token, log, split, stratum, seed), written before annotation.
- `annotations_v0.jsonl`: one line per scene: `token`, `log`, `split`, `cue` (the line), `notes`, `annotator`,
  `version`, `time`.
- The sheets (camera images) stay on Anvil and this PC; they are never committed (nuPlan images).

## Versions
- **v0 (2026-12-03):** first hand pass, the vocabulary above.
