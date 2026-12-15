# Narration plan: say what the driver does and why, and prove it (from 2026-12-03)

**The researcher, 2026-12-02 ~22:20:** narration "needs to update at the same Hz of the primary driver", because it
explains each drive command; a separate track from the reasoner. **2026-12-03 ~19:00:** "You have to be careful because
even if we use the same model, it might not necessarily say what it does. Even more so if we just tack on another
model." **~20:08:** "Go, keep going till I stop you ... Autonomously go through and work on narration and advice
integration." **~20:10:** "We can go for 2hz too btw, but that is the slowest possible."

**The approach:** a narration is a claim about the driver, and only claims that pass a test are kept. What the driver
does is read off its own plan, so it cannot disagree with the driving. Why it does it is accepted only when an
intervention confirms it: remove the named thing from the input, run the same driver again, and the plan must change
the way the narration says. Everything is measured on the default system (H1's 0.8B + B0's path writer
`avg_3000_5000`; the fixed 94% speed step since 2026-12-03 ~20:00 rescales speed along the path after the network, so it
does not change which inputs the network reacts to, and the tests use the network's raw path).

## Definitions
- **What-narration:** a description of the plan itself, from its 8 waypoints and the current speed
  (`pilot_sft/heads/narr_what.py`). Longitudinal: *stay stopped*, *start off*, *stop*, *slow down*, *hold speed*,
  *speed up*. Lateral: *keep lane*, *nudge left/right*, *change lanes left/right*, *turn left/right*. The thresholds
  are in the code and its tests, fixed before any narrator is measured.
- **Why-narration:** the reason given for the plan: a road user, an input (speed, past poses, route command) or an
  advice line.
- **Intervention:** one input changed, everything else identical, the driver re-run from a fresh prefill. Here mostly
  an **object mask**: the road user's 3D box from the recordings, projected into the front camera, filled from the
  colours on its border (`narr_mask.py`), so the object disappears into its surroundings. The recordings only locate
  objects for the test; the driver never sees them.
- **Control mask:** a mask of the same size on the same image rows at the horizontally mirrored place (moved sideways
  if it would touch any road user). It measures what masking does to a plan by itself.
- **Plan change:** of an intervention against the live unchanged run (the same prefill path, no mask): the move of the
  last waypoint (4 s) in metres, split into along-track (positive = the plan goes farther) and across-track.
- **Causal object (rule, fixed now):** a road user whose mask moves the 4-s waypoint by at least 1.0 m and by at least
  twice as much as its control mask moves it. The direction says how: masking it lets the plan go farther (the object
  held the driver back), shorter, or sideways.
- **Live interventional narration:** the why-narration computed at run time by running the masks themselves in one
  batch with the unmasked frame, possible only if it fits the step time (2 Hz: 500 ms per step).

## N1. The intervention test bed (registered 2026-12-03, before any result): measurement only, no training
- **Scenes:** dev-v2's navdev_all (1,990 scenes; logs, images and metric cache on the desktop).
- **Objects:** from the recordings at t = 0: vehicles, pedestrians and bicycles whose projected box is at least 6 px
  wide and 6 px high on the 640-px image and whose centre is between -5 and 60 m ahead; the 8 nearest per scene.
- **Runs per scene:** the live unchanged frame; each object masked; each object's control; all objects masked at once;
  all their controls at once. All from fresh prefills of the same pipeline as `cue_branch_eval.py`.
- **Checks before reading results:** the projected boxes drawn on 12 random scenes and checked by eye (local only, the
  camera images stay off the repo); the live unchanged paths against the default's stored dev-v2 paths
  (`context_1202/p0`), which must agree to second-prefill noise (iteration 3: 4.5 cm mean).
- **What N1 reports (descriptive; it decides nothing by itself):**
  1. How often the plan has at least one causal object, by class and position (ahead in our lane, beside, crossing).
  2. Whether the car ahead (the cue rule's lead vehicle, `cues.py`) is causal when there is one, and in which
     direction.
  3. In the default system's collision scenes on dev-v2 at 94% speed: is the object it hits (NAVSIM's scorer,
     `collision_study.py`, now also giving the object's track token) causal? A driver that does not react to what it
     hits has a perception or context problem, not a speed problem.
  4. How much masking alone moves plans (the controls), so the rule's margins can be judged.
- **Timing for live narration (`narr_interventions.py --timing`):** one step of the driver with K masked frames in the
  same batch as the unmasked one on the 4090, K = 0, 2, 4, 8, 16, median and 95th percentile over 50 steps. Live
  interventional narration is feasible at 2 Hz if K = 4 fits in 400 ms per step.

## N1 results (run 20:16-20:26, read 20:30; `docs/navsim_eval/results/narration_n1_2026-12-03.json`)
- **Run and checks:** 1,990 dev-v2 scenes, 1,710 with at least one listed road user; 9,827 road users masked one at a time (7,261 vehicles, 2,477 pedestrians, 89 bicycles), 22,591 re-runs of the default system. The boxes land on the objects (12 frames checked by eye). The live unchanged paths match the default's stored ones to 4.3 cm on average (29 cm at most): second-prefill noise.
- **What masking alone does (the controls):** the median control moves the 4-s waypoint by 0.19 m, the 90th percentile by 1.14 m; 11.6% of controls move it by 1 m or more, and larger masks move plans more (90th percentile 0.48 m for the smallest fifth of masks, 2.0 m for the largest). The rule's margin over the control is needed.
- **Amendment (post hoc, labelled):** 2,371 road users (24%) have no free same-size place for a control on their rows, among them 300 of the 580 cars ahead. The registered rule leaves them unjudged; the amended verdict judges them against the controls of similar size (the 90th percentile of the control moves in their size band, at least 1 m). Both are reported; the amended one is used below unless marked.
- **1. How often a road user drives the plan:** in 41.9% of the scenes with road users (716 of 1,710; registered 28.4%, 486). By class: vehicles 14.7% of those masked, pedestrians 2.1%, bicycles 4.5%. By place: the car ahead 69.0%, other vehicles ahead in our lane 24.1%, road users beside or crossing 6.8%. Masking all listed road users at once changes the plan in 34.9% of the scenes judged (median move 0.96 m against 0.41 m for all the controls).
- **2. The car ahead:** causal in 69.0% (400 of 580; registered 66.1%, 185 of 280); 83.9% when it is stopped (151 of 180), 62.2% when it moves (249 of 400). When causal it holds the driver back in 360 of 400 cases and draws it forward in 35 (without it the plan would be shorter: the driver follows it).
- **3. Collisions (the default at 94% speed, 40 dev-v2 scenes):** the object hit was masked in 27. Of the other 13, 6 were outside the front camera at the moment of planning, 4 entered the recordings later and 3 were outside the -5 to 60 m range. Of the 27: in 14 the object held the driver back by 1 m or more (it reacted, too little), in 6 it drew the driver forward by 1 m or more (it followed the car it then hit), in 7 it moved the plan by less than 1 m (largely ignored). Amended verdict: 16 causal, 11 not.
- **What changes when a causal road user is masked:** most often "slow down" becomes "hold speed" (96 cases); about two thirds of causal road users change the plan within the same category (for example less speed-up), so a faithful narration has to express degree ("holding back for the car ahead"), not only a category.
- **Timing (4090, one driver step from the decoded frame to the paths):** 76 ms alone; 93, 111, 175 and 314 ms with 2, 4, 8 and 16 masked copies in the same batch. Live interventional narration fits 2 Hz with up to 16 checked regions and 5 Hz with up to 8.
- **Reading:** (1) checking the *why* live is affordable; (2) the driver's plan depends mainly on the car ahead and very rarely on pedestrians or bikes, so a narrator that says "slowing for the pedestrian" would usually be wrong about this driver; (3) in most collisions the driver does see the vehicle it hits and reacts too little or follows it, and a quarter of the collisions involve objects the front camera could not see at the moment of planning (other cameras would be context the driver lacks).

## N2. Narrators and their faithfulness (registered after N1)
Candidates: (a) a separate vision-language model narrating from the frame and the plan; (b) the 0.8B asked to explain
itself; (c) live interventional narration; (d) a small read-only head on the driver's own states trained to predict
(c). Tests: what-agreement with the plan; why-faithfulness (the named cause passes the intervention test, beyond its
control); change-tracking over the 20-s re-planning replays (`replan-replay`), with the narration shown on the video.

### N2a. Can a narrator name the cause the driver actually reacted to? (registered 2026-12-03 20:32, before any narrator runs)
- **Truth:** N1's amended verdicts on dev-v2. For each scene with at least one listed road user, the *main cause* is the causal road user whose mask moves the plan most, or *none* when no listed road user is causal.
- **Narrators**, each choosing one answer per scene from the same options: the listed road users, drawn on the frame as boxes with letters (A, B, ...) and described by class, side and distance, plus "none of them (the road itself)":
  1. *Plausible story:* the car ahead when there is one, else none (no model).
  2. *Nearest road user* (no model).
  3. *A separate model:* Qwen3.5-2B (base), given the frame with the letters, the what-narration of the plan, the ego speed and the options; its answer is the option letter with the highest next-token probability.
  4. *The same model:* the driver's own 0.8B (H1's adapter merged), the same input.
  5. *The base 0.8B* (no adapter), the same input.
- **Measures:** agreement with the main cause; *wrong cause* (names a road user that is not causal); *missed* (says none when there is a cause); *invented* (names a road user when nothing listed is causal); by the plan's what-narration. 95% intervals by resampling drives.
- **No rule; expectation written before the runs:** narrators 3 to 5 agree with the truth no better than the plausible story, because nothing ties their answer to what the driver computed; that is the researcher's concern measured.
- **Next (N2b, registered after N2a):** live interventional narration without the recordings, where the driver's own attention or a region grid proposes what to mask and the mask verifies it, at 2 Hz.

- **N2a result (read 20:50; `docs/navsim_eval/results/narration_n2a_2026-12-03.json`):** 1,710 scenes; the truth is a road user in 716 and none in 994.

  | Narrator | Right (95% interval over drives) | Right when a road user is the cause | Says none when none is | Invented a cause |
  |---|---|---|---|---|
  | Plausible story (the car ahead, else none) | 72.9% (68.2-77.0) | 53.2% | 87.1% | 128 |
  | Nearest road user | 13.4% (10.2-17.0) | 32.0% | 0% | 994 |
  | A separate model, Qwen3.5-2B | 25.1% (18.7-33.4) | 59.4% | 0.4% | 990 |
  | The driver's own 0.8B (H1) | 13.0% (10.1-16.6) | 21.6% | 6.8% | 926 |
  | The base 0.8B | 16.0% (11.3-21.1) | 38.1% | 0% | 994 |

  The model narrators almost never say "none": whenever no road user drives the plan they name one anyway, so most of what they say is a cause the driver did not react to. The separate 2B picks the right road user more often than the rest when there is one (59%), the driver's own 0.8B least (22%): sharing the driver's weights does not make its words report what its path writer uses. The plausible story scores highest only because this driver does mostly react to the car ahead; it is a guess that happens to match, not a report, and it misses every other cause (264).

### N2b. A live narrator that needs no recordings (registered 2026-12-03 20:34, before it runs)
- **The narrator:** each step, 16 image regions are masked one at a time in the same batch as the unmasked frame (measured: 314 ms for 16 on the 4090, within 2 Hz): 8 columns of 80 px across the frame in two bands, rows 155-215 px (far) and 195-315 px (near), chosen from where N1's causal road users sit (centres 167-256 px for 90% of them). A region *qualifies* when masking it moves the 4-s waypoint by at least 1 m and by at least twice the median move of that step's 16 regions. The narration names the qualifying region that moves the plan most ("holding back for something ahead-centre"), or nothing.
- **Measured against N1 (amended truth), on the same 1,710 scenes:** *found*: when the main cause is a road user, the top qualifying region contains its box centre; *quiet*: when no listed road user is causal, no region qualifies; *other cause*: a region qualifies but holds no listed road user (a light, a sign, the road; not judged as wrong). The narrator's answer, mapped to the road user whose centre is in its top region (nearest if several) or none, is also scored with N2a's outcomes, so it compares directly with the model narrators.
- **No rule; expectation written before the run:** it finds the main cause less often than N1's object masks (regions are coarser than boxes), but it cannot invent a cause the driver did not react to, by construction.

- **N2b result (read 21:18; `docs/navsim_eval/results/narration_n2_2026-12-03.json`, which holds N2a and N2b together):** 33,830 re-runs (1,990 scenes, 16 regions each).
  - *In N2a's terms* (the road user whose box centre lies in the top qualifying region, or none): right in 57.5% of scenes (49.8-64.5), well above every model narrator (13-25%); it names a road user while none is causal in 172 scenes (the 2B: 990). But when a road user is the cause it names that one in only 22.6%.
  - *Region outcomes:* when the main cause is a road user (716 scenes), the top qualifying region contains it in 189 (26%), another region qualifies higher in 439 (61%), and no region qualifies in 88 (12%). When no listed road user is causal (994), a region without a road user qualifies in 675 (68%), a region with one in 172 (17%), none in 147 (15%).
  - *Reading:* masking whole regions also hides the road (lanes, kerbs, the way ahead), which this driver's plan depends on most of the time (N1: in 58% of scenes no single road user matters), so regions usually qualify for road reasons. A region narrator can say truthfully that something in a region shapes the plan, but naming the road user needs object-shaped proposals; with a tracker supplying boxes (the same one the car-ahead guard needs, CONTEXT_PLAN iteration 6), live object masks are N1's test itself, at 111-314 ms per step.
- **N2 conclusion:** a narrator's *why* must come from the masking test, live, on object proposals; a language model asked for a reason (separate or the driver's own) gives plausible causes the driver did not react to. The guard's own actions narrate themselves faithfully ("holding back for the car ahead"), because the guard is the cause.

### N3. The narrator in the 20 s replay (registered 2026-12-03 21:20; a demonstration, no rule)
- **What:** the default system with the car-ahead guard on the 10 replay drives (41 re-plans each, `replay_v2_guard_vs_default094.html`), with one narration line per re-plan: *what* from the executed plan (`narr_what`), and *why* from the masking test on that frame: the guard's own action when it caps the plan ("holding back for the car ahead, stopped, 9 m"), else the road user whose mask moves the plan most by N1's rule ("holding back for the car on the left", "following the car ahead"), else "following the road".
- **Object proposals:** the recordings' boxes at each re-plan, standing in for the tracker the design needs (N2); no rule, a demonstration of the narration a tracker-fed narrator would give, checked live.

- **N3 built (21:27; local page `navsim_demo_renders/replay_v2_guard_narrated.html`, camera images, not published):** 410 re-plans on the 10 replay drives, 5,836 masked re-runs (3,065 road users, 7.5 per frame). Lines: 39 carry the guard's own action ("Start off. Holding back for the car ahead (stopped, 12 m along our path): the guard capped the plan."), 205 name a road user with the measured evidence ("Slow down. Holding back for the car ahead: without it the plan would go 3.6 m farther."; "Hold speed. Following the car ahead: without it the plan would go 4.4 m less far."), 166 say "following the road". What it cannot name yet: things that are not road users (a stop sign, a red light), which the object masks do not test.

- **N3 with the lidar guard (2026-12-04 11:29; local page `navsim_demo_renders/replay_v2_lidarguard_narrated.html`):** the same 410 re-plans with the deployable guard of CONTEXT_PLAN iteration 14. The guard's line now names what the lidar tracker saw, so it needs no recordings and still matches what the system did: "Stop. Holding back for the obstacle on our path (stopped, its rear 8 m along our path in the lidar): the guard capped the plan." It applies to 52 re-plans. The other lines (195 naming a road user, 163 "following the road") still use the recordings' boxes as object proposals for the masking test. Replacing those proposals with lidar clusters is the next step for a narrator with no recordings.

### N4. A narrator with no recordings: lidar clusters as the object proposals (registered 2026-12-04 11:32, before its runs)
- **Why:** N2 found that naming the road user the driver reacts to needs object proposals; N1-N3 took them from the recordings' boxes. The lidar tracker of CONTEXT_PLAN iteration 14 shows the lidar a NAVSIM agent receives is enough for the guard, and the same lidar can propose the objects to mask.
- **Proposals (`pilot_sft/heads/narr_lidar_objects.py`, fixed in advance):** clusters of the current frame's merged lidar.
  - Points 0.3 to 2.5 m above the local ground, grouped by 8-connected 0.3 m cells.
  - A cluster is kept with at least 15 points, a lowest point within 1.0 m of the ground, and a footprint under 15 m.
  - Each cluster gets an upright box, projected into the front camera with a control rectangle as in N1.
  - The 8 nearest are kept. Each is labelled "vehicle-sized" (footprint at least 2.5 m) or "small".
- **Amended 2026-12-04 11:33, after the proposals were built but before any masking run or comparison:** the first build (7.96 proposals per scene) was mostly roadside clutter (posts, bushes, parked cars), which crowds out road users farther along the path. N1's proposals were road users only, so this was not an issue there. Now clusters within 6 m of our lane centre come first, nearest first, then the rest.
- **Run:** the same masking test as N1 (`narr_interventions.py`, the default system, dev-v2's 1,990 scenes), with these proposals.
- **Measures (descriptive, against N1 with the recordings' boxes as reference):**
  - **Agreement:** the share of scenes where the lidar narrator's cause matches N1's verified cause. Both "no road user", or both name an object, with centres within 2.0 m of each other.
  - **Coverage:** among N1's causal road users, the share the lidar narrator names.
  - **Extra causes:** scenes where the lidar narrator names a cluster with no road user within 2.0 m (a post, a wall, a parked trailer), and what those clusters are.
  - Proposal counts per scene.

- **N4 result (11:48; record `docs/navsim_eval/results/narration_n4_2026-12-04.json`):** on the 1,710 dev-v2 scenes compared, the lidar narrator agrees with N1 in **65.4%** (67.8% with the looser match).

  | Outcome | Scenes |
  |---|---|
  | Both say no road user | 855 |
  | Both name the same object | 263 |
  | N1 names a cause, lidar does not | 313 |
  | Lidar names a cause, N1 does not | 139 |
  | They name different objects | 140 |

  - **Coverage:** 38.8% of N1's named causes (44.6% loose). The region narrator of N2b, also with no recordings, was right in 57.5% and named the road user in 23%.
  - **Extra causes:** 84 lidar causes have no road user within 2 m (47 small, 37 vehicle-sized): posts, walls or parked trailers the driver reacts to, which N1's road-user boxes could not test.
  - **Why it misses:**
    - In 207 of its 313 misses a lidar proposal sits at N1's cause, but its mask moves the plan only 0.81 m (median) against N1's 2.21 m. The cluster's box covers only the visible side of the car, so the mask leaves most of the car in view.
    - In the other 106 no proposal is there; those causes are far (median 25 m).

### N4b. Full-size masks for vehicle-sized clusters (registered 2026-12-04 11:48, before its runs)
- **Change:** a vehicle-sized lidar cluster is masked as a whole car. Its box is extended away from us to at least 4.5 m long and 1.9 m wide, keeping the visible near side, and up to at least 1.6 m high. Small clusters are unchanged.
- **Run and measures:** as N4 (same proposals and the same rule), against N1.

- **N4b result (12:02; record `docs/navsim_eval/results/narration_n4b_2026-12-04.json`): no gain.**
  - Agreement 64.6% (N4: 65.4%), coverage 36.6% (38.8%), extra causes 102 (84).
  - Growing the masks moved the plan little more on the missed causes: 0.92 m against 0.81 m, where N1's own mask moves it 2.21 m. So mask size is not what limits it.
  - **Open (not tested):** most misses are cars about 25 m ahead. Likely causes:
    - In a queue, neighbouring cars merge into one cluster longer than 15 m, and the cluster is dropped.
    - The match picks the wrong nearby cluster.
  - Splitting clusters by the gaps between them, or tracking them over frames, would address both.
  - **N4 stays the lidar narrator:** 65.4% agreement with no recordings.

### N4c. Split queues and keep far cars (registered 2026-12-04 12:47, before its runs)
- **Why:** N4's eye-check frames show its boxes align with the cars. But cars 40-60 m ahead in our lane get no proposal: bunched in a queue, their points form one cluster longer than 15 m, which is dropped, and far cars have few points.
- **Changes (N4 otherwise, normal-size masks):**
  - A cluster longer than 15 m is cut along its longer side into pieces of at most 6 m, instead of being dropped.
  - The minimum point count falls with distance: 15 within 20 m, then 15 x (20 / distance)^2, at least 5.
- **Run and measures:** as N4, against N1.

- **N4c result (13:01; record `docs/navsim_eval/results/narration_n4c_2026-12-04.json`): no gain.** Agreement 65.1% (N4: 65.4%), coverage 33.2% (38.8%). It proposes a car ahead in our lane in more scenes (531 against 466), but the split pieces mask only part of a car. **N4 stays the lidar narrator.** Telling cars apart in queues probably needs a learned detector, the same one the second guard needs (CONTEXT_PLAN iterations 17-20).

### N5. The default with narrator (registered 2026-12-07 09:06, before its runs)
The researcher, 2026-12-07 ~09:00, after the Dec 4-6 results (CONTEXT_PLAN section 6): "Go ahead, I like your plan. Why don't we have the narration be a system called 'default with narrator' ... We could even explore using larger models so we can guarantee the effectiveness of narration. Use Anvil for training though." The 0.8B narrator's retrain on the 4090 was approved, collision work with the camera alone is on hold, and a new report was asked for.
- **The system, "default with narrator":** the default drives unchanged: H1 0.8B (one prefill, no text), B0's path writer, the 94% speed step. NAVSIM test 91.43 PDMS with 156 collision scenes.
  - A narrator then reads the same frame and prompt, with the final path written into its answer, and decodes one line: `Narration: <what>[: <why>]`. It never changes the path.
  - As measured on Dec 6, the narrator is the narrating driver: a separately trained 0.8B, with the reasoner's line in its prompt. Its "what" matches the default's forced path in 87.0% of dev-v2 items. The reasoner is needed only because that narrator narrates only when given a line.
- **Labels:** `reason_labels.py --all` on H1's view `v1-hard-p12`. Every training item (236,133) and dev-v2 item gets its narration at its own frame: what the logged path does (`narr_what`), and the recordings' road-user cue as the reason when it slows or stops. Anvil CPU.
- **The narrator's view:** `narr_view.py --narrator`. Every item's target is its path, then `Narration: ...`, with no `Instructor:` line. The narrator works without the reasoner.
- **N5a, the 0.8B narrator (desktop 4090):**
  - Continues H1's own adapter (`train_lora.py --init-adapter`; H1's settings: rank 32, alpha 64, full vision at lr 2e-5, lr 2e-4, batch 4 x 4, ego dropout 0.5) for 1 epoch on the narrator's view. About 7.5 h.
  - It shares H1's 0.8B base, as a second adapter beside H1's. The driving path still comes from H1's adapter and B0, unchanged.
- **N5b, a larger narrator (Anvil, as the researcher asked):** Qwen3.5-2B from its base weights (a fresh LoRA, same settings), 1 epoch on the same view.
  - Anvil's GPU partitions currently estimate the start for Dec 30 (ai) or Feb 1 (gpu); the job is submitted to ai.
  - Its start is reported, and the researcher may move it to the 4090 after N5a if Anvil stays closed.
- **Measures (dev-v2, no line in the prompt):**
  1. **"What":** the default's own 94% paths are written into the answer (`narr_forced.py`). The share of narrations whose "what" matches `narr_what.describe` of that path, exactly and per part.
  2. **"Why":** N1's masking test on the same forced paths. Scenes whose narration names a car ahead; the car masked against its control. The share still naming a car ahead.
  3. The reasons given, by kind.
- **Pick, fixed now:** the narrator of "default with narrator" is the one with the highest forced-path "what" accuracy whose "why" passes the masking reading (the car's mask removes the reason at least twice as often as the control's).
  - A narrator without the reasoner is adopted over the Dec 6 setup (87.0%, with the reasoner's line) if it is no more than 1 point lower. Dropping the reasoner removes a 4B model.
- **Then:** a 20-s replay of the default with narrator (the demo renderer), and the new report.
- **Baseline, the Dec 6 narrator (with the reasoner's line) on the default's forced paths (desktop job 515w, 09:09; read 09:10; record `docs/navsim_eval/results/narrator_dec6_why_forced_default_2026-12-07.json`):**
  - "What" 87.0% (CONTEXT_PLAN 6).
  - "Why" passes: of the 103 scenes whose forced narration names a car ahead, it still does with the car masked in 6, and with its control masked in 100.
  - This is the bar N5a and N5b must reach without the reasoner.
- **Labels built (Anvil job 22590090, 09:15; read 09:19):** all 236,133 training and 2,000 dev-v2 items are narrated, and the narrator's view `v1-hard-narr-p12` is on both machines (desktop copy checksum-matched).
  - Training narrations: slow down 23%, speed up 14%, hold speed 6% (plus nudges and turns); 46,285 (20%) give a reason. v1-hard is the hard-scene set.
  - Dev: hold speed 28%; 212 (10.6%) give a reason.
  - N5a (desktop job 516n) starts now. N5b (Anvil 22590091) waits in the ai queue.
- **N5a result (desktop job 516n, trained 7.4 h, ended 16:45; read 16:49; record `docs/navsim_eval/results/narrator_n5a_2026-12-07.json`): the narrator without the reasoner is better, so it is picked.**

  | On the default's own 94% paths, dev-v2 | The Dec 6 narrator (needs the reasoner's line) | **N5a (no reasoner)** |
  |---|---|---|
  | "What" matches the path exactly | 87.0% | **91.7%** (speed part 94.0%, steering 97.8%) |
  | Names a car ahead as its reason: frame unchanged / car masked / control masked | 103 / 6 / 100 of 103 | 79 / **1** / 75 of 80 |
  | Gives a reason | 279 of 2,000 | 224 of 2,000 (the labels: 212) |

  - Its reasons: car ahead 190, pedestrian 26, bike 7, other 1. In 158 of 224 (70.5%) the recordings' cue rule has that kind of road user. The rule's car-ahead corridor is narrow (0-40 m, within 1.8 m), so a car just outside it counts as a miss. The masking test shows the car it names is the one it sees.
  - **By the pick fixed at registration:** N5a has the higher "what" (+4.7 points) and passes the "why" test (the car's mask removes the reason in 78 of 79, the control's in 4). It needs no reasoner.
  - **"Default with narrator" is now:** H1 0.8B + B0 + 94% for driving (unchanged), plus N5a, a second adapter on the same 0.8B base, for the narration. No reasoner.
  - N5b (2B, Anvil) is still queued; it is compared on the same tests when it runs. Next: the 20-s replay with N5a's narration.
- **The 20-s replay of the default with narrator (built 16:55; local page `navsim_demo_renders/replay_v2_default_with_narrator.html`, camera images, not published):** the default's 94% plans at all 410 re-plans of the 10 replay drives, each with N5a's line (`narr_forced.py --navtest`, desktop job 517r, 44 s; `replay_demo.py page --narration-label`).
  - Its "what" matches the executed plan in 91.2% of re-plans; 139 lines give a reason (e.g. "Slow down: car ahead braking.", "Stay stopped: car ahead stopped, close.").
  - The page's t = 0 view uses NAVSIM's scorer for the default at 94% (`navsim_t0_default094_narrator.json`), which reproduces every CSV.
- **N5b started on Anvil (17:42, job 22590091 on an H100 in ai; read 17:49).**
  - The scheduler gave it a 3 h 57 min slot through backfill, well before its Dec 30 estimate. It runs at about 3.1 samples/s, so one epoch needs about 21 h.
  - Five resume jobs are chained after it (22600905-22600909, each `--dependency afterany`, the same run folder; `train_lora.py --resume` continues from its checkpoint).
  - When it ends, its adapter is checked on the 4090 with the same tests as N5a (`narr_forced.py`, `narr_why_mask.py --forced`, `--model Qwen/Qwen3.5-2B`).
- **N5b result (trained 8.9 h on Anvil H100s over backfill slots, ended Dec 8; checked on the 4090, desktop job 520b, 14:22-14:26; record `docs/navsim_eval/results/narrator_n5b_2b_2026-12-08.json`): the 2B narrator is as good as the 0.8B, not better.**

  | dev-v2, the default's paths, no line | N5a (0.8B) | **N5b (2B)** | N6 (0.8B single model, labels from the driver) |
  |---|---|---|---|
  | "What" matches the path | 91.7% | **92.7%** | 94.3% |
  | Driver-faithful "why" | 66.4% (57.7-72.8) | **66.1% (57.5-72.7)** | 72.8% (69.6-76.5) |
  | Invented + wrong cause / missed | 26 + 25 / 519 | **25 + 24 / 524** | 129 + 105 / 201 |
  | "Why" masking test (car ahead named; masked / control) | 1 / 75 of 80 | **1 / 75 of 76** | 8 / 188 of 202 |

  - **Reading:** 2.5 times the parameters buys one point of "what" and nothing in "why". What the narrator explains is set by its labels: N5a and N5b learned the human's path with a fixed cue rule and stay silent where the driver reacts. N6, the same 0.8B as N5a with labels from the driver's own reactions, finds more than twice as many of the real causes.
  - Kept (the researcher, Dec 8: "keep the 2B for now"). Its adapter is on Anvil and the desktop (`dc57b73722b3c462`).
- **Is the narrator's "why" what the driver reacted to? (2026-12-08 10:12; CPU, `narr_n2.py --narrations`; record `docs/navsim_eval/results/narration_n5_driver_faithful_2026-12-08.json`.)**
  - N5's "why" test showed the reason refers to the car the narrator sees. This measure is stricter, N2a's: is the named road user the one the default system's plan actually depends on (N1's masking of the driver's own input, amended verdicts, 1,710 dev-v2 scenes)?
  - The narrators' reasons are mapped to N1's listed objects: the car ahead, or the nearest pedestrian or bike.

  | Narrator (on the default's paths) | Right (95% drive interval) | Names a road user the driver did not react to (invented + wrong) | Silent while the driver reacted (missed) | Right when a road user is the cause |
  |---|---|---|---|---|
  | **N5a (no reasoner)** | 66.4% (57.7-72.8) | 26 + 25 | 519 of 716 | 23.3% |
  | Dec 6 narrator (with the reasoner's line) | 66.7% (58.6-72.4) | 44 + 37 | 482 | 26.5% |
  | N2a's model narrators (asked why) | 13-25% | 900-990 + 400+ | few | 22-59% |
  | N2b's live region masks | 57.5% | 172 | - | 22.6% |
  | Plausible story (the car ahead, else none) | 72.9% | 128 + 52 | 264 | 53.2% |

  - **Reading:** when N5a names a road user, it is the cause in about 75% of cases (167 of 223), and it almost never invents one (26), unlike any model asked for a reason. But it is silent in 519 of the 716 scenes where the driver does react to a road user. It gives a reason only when slowing or stopping (its labels did so), while the driver mostly follows or holds back for the car ahead without slowing outright.
  - Its "why" is precise but rarely spoken. Training it on what the driver itself reacts to, with how much ("holding back for the car ahead", "following the car ahead"), is the way to raise that coverage.

### N6. A single-model narrator that explains what the driver reacts to (registered 2026-12-08 10:17, before its runs)
The researcher, 2026-12-08 ~10:00: "I want to shift towards focusing on explainability ... expand the capability for the explainability." Priorities, in order: (1) explain what the driver reacts to, "improve it as much as possible"; (2) more kinds of reasons; (3) verification of each reason, "not live, verify in post". On the design: "Ideally we aim for single model."
- **Why:** N5a's reasons are precise but rarely spoken. When it names a road user it is the driver's cause in about 75% of cases, but it is silent in 519 of the 716 dev-v2 scenes where the driver reacts to one. Its labels came from the human's path and a fixed rule, not from what this driver does.
- **Single model:** the default's 0.8B (H1's adapter, frozen) reads the frame once, and B0 drives from those features as now. The same model then continues from that reading: the final path is written in as text, and a small narration LoRA is active only on those answer tokens (the path and `Narration: ...`). The prompt and image are processed with H1's weights alone, in training as in use. Driving is unchanged bit for bit, and there is one model and one reading of the image.
- **Labels from the driver itself (N1's method on training frames):**
  - 40,000 v1-hard training frames (seeded sample).
  - Their road users come from the recordings at t <= 0 (`narr_scenes.py`; Anvil CPU), used only to make labels.
  - On the desktop, the default system is re-run on each frame with each road user masked and with its control masked (`narr_interventions.py`, about 4 h).
  - Per frame: the default's own path at 94%, from which the "what" is read. The main cause is N1's amended verdict, the causal road user whose mask moves the 4-s point most, with its direction and size.
- **Narration targets (templates, fixed now):**
  - `<what>` when no road user is causal.
  - `<what>: holding back for <the road user>` when it holds the plan back.
  - `<what>: following <the road user>` when it draws the plan forward.
  - The road user is named by class and place, as N3 did ("the car ahead", "the pedestrian on the right").
- **Amendment (10:25, before any training):**
  - A main cause whose mask moves the 4-s point more sideways than along (N1's `sideways`) gets `<what>: steering around <the road user>`. The two registered templates did not cover it.
  - Label builder: `pilot_sft/heads/n6_labels.py`. Training runs at batch 4 with accumulation 4, because a batch of 8 nearly fills the 4090 with the vocabulary's logits.
- **Early label check (10:49; the first 6,000 of 39,851 frames; nothing trained):**
  - 2,631 frames (44%) have a main cause (dev-v2: 42% of scenes with road users).
  - How it moves the plan: held back 2,110, drew forward 462, sideways 59.
  - Who: the car ahead 1,586, cars on the left or right 796, another car ahead in our lane 153, pedestrians 81, bikes 7.
  - **A wording issue for the next round:** "speed up: holding back for the car ahead" (204) and "start off: holding back for ..." (161) mean the plan speeds up less than it would without that car, but read as a contradiction. Wording for degree ("speed up gently, held back by the car ahead") is a candidate improvement.
- **Labels built (13:19; desktop job 518i, 10:23-12:56: 492,095 re-runs of the default on 39,851 training frames):** 15985 frames (40%) have a main cause. Held back 12678, drew forward 2887, sideways 420. Who: the car ahead 9534, the car on the left 3108, the car on the right 1880, the car ahead in our lane 901, the pedestrian on the right 184, the pedestrian on the left 165, the pedestrian ahead in our lane 138, the bike ahead in our lane 41. The narrator (desktop job 519n) is training.
- **Measures on dev-v2 (the default's paths; no line, no reasoner):**
  1. "What" against `narr_what` of that path, as N5.
  2. Driver-faithfulness, N2a's measure against N1's truth: right, invented, wrong, missed.
  3. The "why" masking test (`narr_why_mask.py --forced`).
- **Pick:** it replaces N5a in "default with narrator" if its driver-faithfulness beats N5a's 66.4% (the interval may overlap) and it invents no more causes than N5a (51 invented or wrong), with "what" at most 1 point lower.
- **N6 result (desktop job 519n: trained 1.2 h on 39,851 frames, 186 gated layers; read 14:20; record `docs/navsim_eval/results/narration_n6_2026-12-08.json`): far more of the driver's real causes, but more invented ones, so by the rule it does not replace N5a yet.**

  | dev-v2, the default's paths, no line | N5a | **N6 (single model)** |
  |---|---|---|
  | "What" matches the path | 91.7% | **94.3%** (speed part 96.2%, steering 98.0%) |
  | Driver-faithful "why" (N2a's measure) | 66.4% (57.7-72.8) | **72.8% (69.6-76.5)** |
  | Right when a road user is the cause | 23.3% | **53.1%** |
  | Silent although the driver reacted (missed) | 519 | **201** |
  | Names a road user the driver did not react to (invented + wrong) | **26 + 25** | 129 + 105 |
  | "Why" masking test (car ahead named; masked / control) | passes | passes (8 / 188 of 202) |

  - **By cause:**
    - The car ahead holding the driver back: right in 320 of 347 (N5a 159). Following the car ahead: 20 of 30 (N5a 4).
    - Other cars, held back or drawing forward: right in only 31 of 297, wrong in 85, silent in 159.
    - Pedestrians: 1 of 24.
    - When the right road user is named, the verb matches the direction in 346 of 380.
  - **The pick rule fails on invention:** 234 invented or wrong, against N5a's 51. So N6 is not adopted yet, and the next round must cut invented causes while keeping the coverage.
  - **Reading:**
    1. Invented causes (129): the narrator names a road user the masking test does not call causal, often one that moves the plan just under the 1-m threshold. The narrator cannot see that threshold, so its confidence should decide whether it speaks.
    2. Wrong causes and silences concentrate on cars beside us. It often knows that a car matters but not which one: it needs more examples, and a sense of where.
    3. "Speed up: holding back for the car ahead" still reads as a contradiction; wording with the counterfactual would fix it.
- **Verification in post (priority 3):** every narrated reason in the replays and evaluations is checked offline with N1's masking test and marked verified or not. Nothing is checked live.
- **Then (priority 2):** more kinds of reasons: traffic lights, stop lines, crosswalks, the route, lateral moves and speeding up. Registered after this result.

### N6b. Speak a reason only when sure, name it without ambiguity, more frames, and a counterfactual (registered 2026-12-08 14:30, before its runs)
The researcher, 2026-12-08: "go autonomously ... If the work comes back, analyze it and improve it." N6 found far more of the driver's real causes than N5a, but named 234 road users the driver did not react to (N5a 51). The 2B narrator (N5b) is kept and checked on the same tests in parallel (desktop job 520b).
- **A finding before this round (dev-v2, N6's narrations):**
  - 44 of N6's 135 wrong picks (wrong cause or another causal road user) use the same name as the true cause: "the car on the left" when the cause is the second car on the left.
  - In N6's training labels, 2,011 of 15,985 causes (12.6%) are not the nearest road user with their name. The scorer maps a name to the nearest, so these labels teach a name it cannot verify.
- **Four changes:**
  1. **Confidence gate (no retraining):**
     - At the narration's decision point (the token after `<what>`), p(reason) is the probability of `:` against `.`. The reason's own probability is the product of its tokens' probabilities up to the counterfactual.
     - Confidence = p(reason) × the reason's probability. A reason below the threshold is dropped (`<what>.`); the gate never adds one.
     - **Threshold, fixed now:** chosen on calibration frames, never on dev. It is the lowest one at which calibration's invented + wrong-cause share is at most N5a's dev share (51 of 1,710 = 2.98%).
     - The dev curve over all thresholds is reported as well, labelled post hoc.
  2. **Calibration frames:**
     - The seed-0 shuffle of v1-hard's training ids is continued past N6's 40,000 (ids 40,000-99,999: 60,000 new frames).
     - Whole drives (logs, seed-1 shuffle) are set aside until they hold at least 5,000 new frames. Their truth is N1's masking re-runs, as for training labels.
     - They are never trained on; N6's frames from those drives are dropped from N6b's training. N6 itself was trained on other frames of the same drives, so its gate is slightly optimistic there.
  3. **More training frames:** the other new frames (about 55,000) join N6's, for about 90,000 in all (N6: 39,851).
  4. **Labels, wording v2 (`n6_labels.py --wording v2`):**
     - **Unambiguous names:** a cause that is not the nearest road user with its name gets an ordinal, e.g. "the second car on the left". The scorer (`narr_n2.narration_pick`) reads the ordinal. N5a and N6 never produce one, so their scores do not change.
     - **Counterfactual:** the reason ends with what the masking re-run measured at the 4-s point.
       - Held back: "slow down: holding back for the car ahead; without it, 6 m farther".
       - Drew forward: "...; without it, N m shorter".
       - Sideways: "...; without it, N m more to the left / right".
       - N is the rounded move, at least 1. This also reads the old "speed up: holding back for ..." correctly, as a matter of degree.
- **Runs:**
  - Anvil CPU: the road users of the 60,000 new frames (`narr_scenes.py`, as N6).
  - Desktop:
    1. Masking re-runs of the calibration frames first, then the new training frames (`narr_interventions.py`).
    2. N6 with the gate (calibration, then dev).
    3. N6b trained (`narr_single.py train`, the same settings as N6: rank 16, 1 epoch, batch 4 × 4).
    4. N6b with its own gate.
- **Measures (dev-v2, the default's paths, as N6):** "what"; driver-faithfulness (N2a's measure: right, invented, wrong, missed); the "why" masking test.
  - New, descriptive: the counterfactual's N against the measured move, where the cause is right (median error, share within 50%).
- **Pick, as N6:** a narrator replaces N5a if its driver-faithfulness beats 66.4%, it names no more road users the driver did not react to (invented + wrong cause at most 51), and its "what" is at most 1 point below 91.7%.
  - Candidates: N6 + gate, and N6b + gate. N6b without the gate is reported.
  - If both pass, the one with the higher driver-faithfulness.
- **Calibration frames' re-runs (desktop job 521c, 14:43-14:50):** 5,067 frames, 4,666 with road users. N6 narrates them with "what" right in 95.1%.
- **First result, N6 + gate (desktop job 522g, 14:50-15:00; read 15:05; record `docs/navsim_eval/results/narration_n6_gate_2026-12-08.json`): it passes the pick, so it replaces N5a.**
  - **Threshold from calibration: 0.582.** There, invented + wrong cause falls from 10.6% to 2.98% while "right" moves from 75.6% to 75.0%.
  - On dev it drops 322 of N6's 651 reasons; the narrations are otherwise identical to N6's first run (2,000 of 2,000).

  | dev-v2, the default's paths, no line | N5a (now replaced) | N6 | **N6 + gate** |
  |---|---|---|---|
  | "What" matches the path | 91.7% | 94.3% | **94.3%** |
  | Driver-faithful "why" (N2a's measure) | 66.4% (57.7-72.8) | 72.8% (69.6-76.5) | **72.6% (67.7-76.7)** |
  | Names a road user the driver did not react to (invented + wrong cause) | 26 + 25 = 51 | 129 + 105 = 234 | **25 + 22 = 47** |
  | Right when a road user is the cause | 23.3% (167) | 53.1% (380) | **38.1% (273)** |
  | Silent although the driver reacted (missed) | 519 | 201 | **413** |
  | Of the road users it names, the driver's real cause | 75% (167 of 223) | 70% | **83% (273 of 328)** |

  - **By the pick fixed at registration:** driver-faithfulness 72.6% beats 66.4%; 47 invented or wrong is at most 51; "what" is 2.6 points higher. **N6 + gate is the narrator of "default with narrator".**
  - The threshold carried over: dev's invented + wrong share is 2.75%, against calibration's 2.98%.
  - The post-hoc dev curve (not used for the choice) peaks at 74.1% near a threshold of 0.35, with 7.5% invented or wrong.
  - **"Default with narrator" is now one model:** H1's 0.8B weights read the frame; B0 and the 94% step drive from that reading, unchanged. A 42 MB narration LoRA, active only on the answer tokens, writes the line, and a reason is spoken only above the threshold. No second adapter on the prompt, no reasoner. (Our tests run the narrator's reading separately; the weights on the prompt are H1's, so one reading serves both.)
  - **Where it still falls short:**
    - The gate kept most of N6's car-ahead reasons (held back: right in 265 of 347; N6 320). It removed nearly all reasons about other cars: right in 4 of 297 (N6 31), so 265 are now silences.
    - Pedestrians: 0 of 24.
    - Other cars and pedestrians are where N6b's ordinal names and 54,726 more frames must help.
  - **Next:** the 20-s replay with N6 + gate, each reason marked offline as verified or not by N1's masking re-runs of the replay frames (N3's; priority 3). Then N6b (training after the new frames' re-runs, about 18:45).
- **The new frames' re-runs (desktop job 523i, 15:00-18:30):** 54,726 frames.
- **The 20-s replay with N6 + gate, every reason verified in post (desktop job 523r, 18:30-18:31; page built 18:32, local `navsim_demo_renders/replay_v2_default_with_narrator_n6.html`, camera images, not published):**
  - The default's 94% plans at all 410 re-plans of the 10 replay drives; "what" matches the plan in 97.1%.
  - The gate keeps 167 of 247 reasons. `narr_verify.py` checks each against N3's masking re-runs of that frame:
    - **verified 159** (95%): every one is "holding back for the car ahead"; masking it moves the plan by at least 1 m;
    - **not confirmed 6:** cars to the side named while changing lanes or nudging; their masks move the plan 0.04-0.8 m;
    - **not checkable 2:** "the car ahead" named where the recordings list no car ahead.
  - Each line on the page carries its tag, e.g. "Slow down: holding back for the car ahead. [verified in post: masking it moves the plan 6.3 m]".
  - Measured against the replay frames' re-runs (post hoc, as N2a): right 73.5% with the gate against 76.7% without; invented or wrong 2.0% against 12.9%.
  - **The same check on dev-v2:** 281 of 329 reasons verified (85%), 41 not confirmed, 7 not checkable.
  - This is priority 3 in working form: nothing runs live, and every reason in a replay or evaluation gets its tag afterwards.
- **N6b's labels and training (desktop job 524n) started 18:31.**
  - Labels: 91,375 frames, 36,945 (40%) with a cause. 3,320 of the causes carry an ordinal ("the second car on the left").
- **N6b result (desktop job 524n: trained 2.8 h, ended 21:35; read 21:36; record `docs/navsim_eval/results/narration_n6b_2026-12-08.json`): better on every count except one. It names 55 road users the driver did not react to, 4 over the bound, so by the rule N6 + gate stays.**
  - Gate threshold from calibration: 0.511. There, invented + wrong falls from 9.3% to 2.98%; on dev it lands at 3.22%.

  | dev-v2, the default's paths, no line | N5a | N6 + gate (adopted) | **N6b + gate** | N6b without the gate |
  |---|---|---|---|---|
  | "What" matches the path | 91.7% | 94.3% | **96.0%** | 96.0% |
  | Driver-faithful "why" | 66.4% (57.7-72.8) | 72.6% (67.7-76.7) | **73.6% (69.0-77.3)** | 73.8% (70.3-77.3) |
  | Invented + wrong cause (bound: 51) | 26 + 25 = 51 | 25 + 22 = 47 | **32 + 23 = 55** | 123 + 121 = 244 |
  | Real causes named | 167 | 273 | **297** | 373 |
  | Missed | 519 | 413 | **388** | 180 |
  | "Why" masking test (car ahead named; masked / control) | 1 / 75 of 80 | 8 / 188 of 202 | **14 / 189 of 196** | |

  - **The new counterfactual works.** Where the right road user is named (297), "without it, N m ..." has the right kind (farther, shorter, left, right) in 98.3%. The median error is 1.2 m on moves of median 5.6 m, and 86% are within half of the measured move.
  - **The car ahead:** right in 287 of 347 when it holds the driver back (N6 + gate 265), and silent in 60 (81).
  - **Other cars and pedestrians barely move.** Ungated, N6b is right on other cars holding back in 28 of 165 (N6 22), but the gate removes nearly all of these (5).
  - The ordinal names do not show up after the gate: the uncertain reasons they target are the ones it drops.
  - **Reading:** N6b's coverage, "what" and counterfactual are better. Its only failure is a 4-scene excess on a bound that dev measures with a sampling error of about ±7 scenes (a 3% share of 1,710).

### N6c. The narrators on the NAVSIM test frames (registered 2026-12-08 21:36, after N6b's dev result, before its runs)
- **Why:** dev-v2 cannot separate N6 + gate from N6b + gate on the invention bound (47 against 55, bound 51, sampling error about ±7). The 12,146 NAVSIM test (navtest) frames have never been used for any narrator choice. They are 7 times larger.
  - This test is registered after seeing N6b's dev result, and it decides between the two. Nothing is trained on navtest (NAVSIM rule); it is only measured.
- **Truth:** N1's method on every navtest frame:
  - road users from the recordings at t <= 0 (`narr_scenes.py` with NAVSIM's navtest filter, Anvil CPU);
  - the default re-run with each one and its control masked (`narr_interventions.py --navtest`, desktop).
- **Narrators**, on the default's own 94% navtest paths (the ones scored 91.43): N5a, N6 + gate (0.582) and N6b + gate (0.511). The thresholds are the calibration ones, unchanged. The ungated narrators are reported.
- **Measures:** "what"; driver-faithfulness, invented + wrong cause and missed (N2a's measure, drive intervals); the verification tags (`narr_verify.py`); the counterfactual's accuracy.
- **Rule, fixed now:**
  - A narrator passes on navtest if its driver-faithfulness beats N5a's there, it invents or names wrong road users no more often than N5a there, and its "what" is at most 1 point below N5a's.
  - Of those that pass, the one with the higher driver-faithfulness is the narrator of "default with narrator". If neither passes, N6 + gate stays (adopted on dev) and the result is reported.
- **Then:** priority 2, more kinds of reasons, starting with the route. Swapping the route command in the prompt and re-running the default tells whether a turn follows the route or the road.
- **N6c result (desktop jobs 525n, 529t and 529u, 21:38-23:53; read 23:58; record `docs/navsim_eval/results/narration_n6c_navtest_2026-12-08.json`): both gated narrators pass on navtest. By the rule, N6b + gate becomes the narrator of "default with narrator".**

  | navtest, 10,489 frames with road users (5,391 with a road-user cause) | N5a | N6 + gate | **N6b + gate** | N6b without the gate |
  |---|---|---|---|---|
  | "What" matches the path (12,146) | 91.5% | 94.6% | **95.6%** | 95.6% |
  | Driver-faithful "why" | 68.7% (65.3-72.3) | 74.4% (71.9-76.9) | **75.6% (73.4-77.9)** | 77.1% (75.2-79.2) |
  | Invented + wrong cause | 315 + 305 = 620 | 223 + 170 = 393 | **237 + 178 = 415** | 539 + 582 = 1,121 |
  | Right when a road user is the cause | 44.9% | 54.2% | **57.0%** | 65.5% |
  | Reasons verified in post (`narr_verify.py`) | 2,517 of 3,137 | 3,025 of 3,418 (88.5%) | **3,175 of 3,590 (88.4%)** | |

  - **Rule:** both beat N5a's 68.7%, both name fewer road users the driver did not react to (393 and 415 against 620), and both keep "what" within a point. N6b + gate has the higher driver-faithfulness.
  - **The counterfactual on navtest:** where the right road user is named (3,073), the kind is right in 99.3%. The median error is 1.03 m on moves of median 4.2 m.
  - The calibration thresholds carry over: on navtest, invented + wrong is 4.0% (N6b) and 3.7% (N6) of frames, against 3% targeted.
  - **Still silent on other cars:** held back by another car, right in 105 of 1,132 and silent in 815. Pedestrians: right in 1 of 101.

### N7. A narrator module of the driving system: the driver explains itself (registered 2026-12-08 22:05, before its runs)
The researcher, 2026-12-08 ~21:55: "Improvements are good, but my goal is much higher. Something closer to a 90% faithful narration. I want a narrator module of the driving system essentially ... I would rather have a model more faithful to the driver than to the scenario. For example, if no car is seen and then there is a collision this is preferred over a car being mentioned."
- **The measure already scores this.** N2a's truth is the driver's own masked re-runs, not the scene. A car the driver ignored does not move its plan, so naming it is a failure, even if a collision follows.
  - Best so far: N6b + gate 73.6%, N6 + gate 72.6% (adopted). Most of the gap is silence while the driver reacts (388-413 of 1,710 scenes). A narrator trained to predict the driver's reactions stalls in the low 70s: 40,000 to 91,000 frames gained 1 point.
- **Design: the module computes its narration from the driver, not from a second reading of the scene.**
  - **"What":** `narr_what.describe` of the driver's own path at 94%. Exact by construction.
  - **"Why":** live self-masking, N1's test run at narration time on camera-only proposals:
    - A public COCO detector (RT-DETR v2, R50, `PekingU/rtdetr_v2_r50vd`) finds cars, trucks, buses, people, bicycles and motorcycles in the frame as the driver sees it. Scores at least 0.5, boxes at least 6 px each way.
    - Each box gets a ground position from a homography (box bottom centre to the ground), fitted on N6's training scenes (never dev). That gives N1's range (-5 to 60 m ahead), its 8 nearest, its car ahead and its names.
    - Each box gets N1's control rectangle.
    - The default system is re-run with each box masked and with each control masked (N1's variants and fill).
    - Verdict: N1's rule (at least 1 m and twice the control). For boxes without a control, the size-band fallback with the bands fixed on the calibration frames' truth runs (N6b's held-out drives).
    - The main cause is the causal box that moves the plan most. The narration is N6b's wording v2, with the counterfactual measured, not predicted: "slow down: holding back for the car ahead; without it, 6 m farther".
  - Every reason the module speaks is a measured counterfactual of the driver itself. The lidar narrator N4 (65% agreement) failed on its proposals, which merged queued cars; a camera detector separates them.
  - **Cost:** about 2K + 1 re-runs per frame for K detections (K at most 8): one batched pass of the 0.8B and the path writer. Plus a second model, the detector (about 42M parameters). Not one model: the price of measuring instead of predicting.
- **Evaluation:**
  - **Against N1's truth on dev-v2 (N2a's measure):** the module's main cause is matched to the recordings' road user whose box overlaps it most (IoU at least 0.3). No match counts as naming a road user the driver did not react to ("unlisted"; reported separately, since the module did measure it).
  - **Detector recall:** the share of N1's causal road users with a detection at IoU 0.3 or more.
  - **The truth's own repeatability (the ceiling):** N1 re-run on dev-v2 with the same boxes but a flat grey fill instead of the border-colour fill. The share of scenes where the two truths name the same main cause bounds what any narrator can score against either.
  - **Then the navtest frames** (N6c's truth), as for N6c.
- **Pick:** the module replaces the learned narrator if its dev-v2 driver-faithfulness beats the adopted narrator's (72.6%), with invented + wrong cause at most 51, and it holds on navtest. The researcher's target is about 90%.
- **Amendment (22:41, after the literature search and before any N7 result; report `reports/Faithful driving self explanations.md`, outside the repo):**
  - **The grey-fill re-run is not a repeatability check.** A grey box asks "an occluder appears here", not "the road user is gone". It is reported as agreement between two removal methods.
  - **Repeatability, added:** N1's test re-run with the same removal but other arbitrary choices. Each box is grown by 4 px on every side, and a second control goes at the next free place (`narr_interventions.py --nuisance`).
    - The agreement a between the two runs implies a ceiling of 1 - e, where e = (1 - sqrt(2a - 1)) / 2, if their errors are independent.
    - Reaching 90% against one run needs a of at least 0.82.
  - The path writer starts from zero noise on every call (`cue_branch.generate`), so there is no seed noise between the unmasked, masked and control runs.
  - Detector recall is also reported at IoU 0.5.
  - **Ideas held for the next round**, from the search: several matched controls instead of one; masking groups (a queue ahead); a second removal fill or dropping the road user's tokens in the vision encoder; a consensus truth across these variants.
- **N7 result on dev-v2 (desktop jobs 528d, 529s and 529sz, 23:32-23:52; read 23:58; record `docs/navsim_eval/results/narration_n7_dev_2026-12-08.json`): the self-masking module scores 75.4%, and the truth agrees with itself only 76.7%. The truth, not the narrator, is now the limit.**

  | dev-v2 (1,710 scenes), against N1's truth | Right | Invented + wrong | Missed | Right when a road user is the cause |
  |---|---|---|---|---|
  | N6 + gate (adopted then) | 72.6% | 47 | 413 | 38.1% |
  | N6b + gate | 73.6% | 55 | 388 | 41.5% |
  | **N7, the driver explains itself (detections)** | **75.4% (70.6-79.4)** | 138 + 74 | 166 | 60.5% |
  | N1 re-run, grey fill (an occluder, not a removal) | 75.1% | 131 + 70 | 184 | 58.8% |
  | **N1 re-run, same removal, boxes grown 4 px and second controls** | **76.7% (73.6-79.8)** | 127 + 77 | 161 | 62.2% |

  - **The truth is not repeatable enough for 90%.**
    - Re-running N1's own test with arbitrary choices changed (box edges 4 px larger, a second control place) changes the verdict in 23% of scenes. It invents 127 causes and names 77 wrong ones against the first run.
    - If the two runs' errors are independent, each errs on about 13.5% of scenes. So no narrator can score above about 86.5% against one run, and 90% against this truth is out of reach.
    - The invention bound of 51 is below the truth's own noise: a second run of the truth names 204 road users the first does not.
  - **N7 is as faithful as a re-run of the truth.** It agrees with N1 (75.4%) almost as well as N1 agrees with itself (76.7%), with no recordings: camera detections, 10.5 re-runs per frame.
    - The detector finds 93.2% of N1's main causes (IoU 0.3; 87.6% at 0.5).
    - Masking the detector's box judges that cause causal in 66.3%: box differences flip borderline verdicts, as the truth's own repeatability shows.
    - By the pick (invented + wrong at most 51) it is not adopted. That bound is unreachable for any narrator that speaks about the driver's reactions as often as they happen.
  - **The learned narrators are close to the same level** (73-77% on dev and navtest). Part of their remaining "error" is the truth's own noise.
  - **What 90% needs:** a truth that repeats itself at 90% or more. That means a consensus over several removals and controls, with borderline cases marked, before any narrator can be judged at that level. That is N8.
- **N7 on the navtest frames (desktop job 530s, 23:52-00:37; read 00:50; record `docs/navsim_eval/results/narration_n7_navtest_2026-12-09.json`):** 77.7% (75.8-79.8) against N6c's single-run truth, the highest of any narrator there (N6b + gate 75.6%).
  - It names 532 + 291 = 823 road users the single run does not call the cause (N5a 620), so by N6c's rule it is not adopted.
  - The detector finds 94.7% of the truth's main causes (IoU 0.3; 90.1% at 0.5). Masking the detection judges 70.8% of them causal.
  - Cost: 10.7 re-runs per frame.
- **The 20-s replay with the adopted narrator, N6b + gate (desktop job 531a, 00:37-00:38; page built 00:50, local `navsim_demo_renders/replay_v2_default_with_narrator_n6b.html`, camera images, not published):**
  - "What" matches the plan in 97.3% of the 410 re-plans.
  - Of its 172 reasons, 169 are verified in post by masking (98.3%); 1 is not confirmed and 2 cannot be checked.
  - Each counterfactual has the right kind (169 of 169), with a median error of 1.2 m, e.g. "Slow down: holding back for the car ahead; without it, 11 m farther. [verified in post: ...]".

### N8. A truth that repeats itself: the consensus of several removals and controls (registered 2026-12-09 23:55, before its runs)
- **Why:** N7 showed that N1's truth agrees with itself in only 76.7% of dev-v2 scenes when arbitrary choices change. A 90% target needs a truth that repeats at 90% or more. The literature's remedies are several location-matched controls instead of one, several versions of the removal, and a consensus (`reports/Faithful driving self explanations.md`).
- **The consensus truth (dev-v2, N1's road users and boxes):**
  - **Removal versions:** each road user's box as is, grown by 2, 4 and 6 px, and shrunk by 2 and 4 px (6 versions, N1's border-colour fill). Its effect is the median move of the 4-s point over the versions.
  - **Controls:** up to 8 same-size places on the same rows:
    - N1's own control first (free of every road user);
    - then the nearest free shifts that avoid the listed road users and each other.
    - The noise level is the median move over the controls.
  - **Causal:** effect at least 1 m and at least twice the noise level. Where N1 found no free control, the size-band fallback with the calibration bands (as N7).
  - **Main cause:** the causal road user with the largest effect; its direction from the median move.
- **Repeatability, built in:** two halves of the variants, each a consensus of its own:
  - half A: boxes as is, +4 px, -4 px; controls 1, 3, 5, 7;
  - half B: boxes +2, -2, +6 px; controls 2, 4, 6, 8.
  - Their agreement on the main cause gives the repeatability and the ceiling (1 - e). A scene is **stable** when the two halves agree.
- **Narrators scored against the consensus** (all scenes, and the stable ones): N5a, N6 + gate, N6b + gate (adopted), N6b ungated, N7 (one run on detections), and N1's single run itself.
- **Target:** a narrator at 90% or more on the stable scenes, with the consensus repeating at 90% or more.
- **Pick:** a narrator replaces N6b + gate if it agrees more with the consensus, and names no more road users the driver did not react to (against the consensus) than N6b + gate does.
- **Then, if the consensus repeats well:** N7 run with the same consensus procedure on its detections (about 60 re-runs per frame), and the consensus on the navtest frames.
- **N8 result (desktop job 531t: 105,555 re-runs, 00:38-01:11; read 01:20; record `docs/navsim_eval/results/narration_n8_consensus_2026-12-09.json`): the consensus repeats far better (halves agree 84.9%, against 76.7% for single runs), so 90% can now be measured. No narrator is near it yet.**
  - **Repeatability:** the two halves name the same main cause in 84.9% (82.4-87.5) of the 1,710 scenes.
    - That is the ceiling for one half: 91.8%. The full consensus uses both halves and is more reliable than either.
    - 1,452 scenes (85%) are stable (both halves agree).
  - The consensus finds a road-user cause in 796 scenes (N1's single run: 716).

  | dev-v2, against the consensus | All 1,710 scenes | Stable 1,452 | Invented + wrong | Missed |
  |---|---|---|---|---|
  | N1's single run (recordings' boxes), scored as a narrator | 86.4% (84.4-88.6) | 91.2% | 71 | 125 |
  | **N7, one run on camera detections** | **75.1% (71.2-78.6)** | **81.5%** | 158 | 201 |
  | N6b without the gate | 73.6% | 79.2% | 196 | 216 |
  | Plausible story (car ahead, else none) | 72.3% | 78.4% | 127 | 310 |
  | **N6b + gate (adopted)** | 70.4% (66.1-74.6) | 76.3% | **35** | 458 |
  | N6 + gate | 68.9% | 74.6% | 33 | 487 |
  | N5a | 61.9% | 66.7% | 48 | 598 |

  - The halves score 99.6% on the stable scenes by definition (a stable scene is one where they agree), so that row is not shown.
  - **Reading:**
    1. A single run of the test with the recordings' boxes agrees with the consensus in 86.4%. That is the cost of one control and one box.
    2. N7 on camera detections is 11 points lower than the same single run on the recordings' boxes. That gap is the detection boxes: tight around the visible part, against the recordings' full projected boxes.
    3. The adopted narrator almost never names a road user the driver did not react to (35), as the researcher prefers, but it is silent in 458 scenes where the driver reacts.
  - **By N8's pick:** N7 agrees more (75.1%) but names 158 road users against N6b + gate's 35, so N6b + gate stays.
- **N8b (the registered next step, started 01:20):** N7 with the consensus procedure on its own detections. Each detection is removed in 6 versions (as is, grown 2/4/6 px, shrunk 2/4) against up to 8 controls; the module's cause is the consensus verdict. It is scored against the consensus truth as above. About 60 re-runs per frame.
- **N8b result (desktop job 532c, 01:21-01:51; read 02:19; record `docs/navsim_eval/results/narration_n8b_2026-12-09.json`): the consensus on its own detections lifts the module to 80.0% (stable scenes 86.0%), the best of any narrator, but short of 90%.**

  | dev-v2, against the consensus | All 1,710 | Stable 1,452 | Invented + wrong | Missed | Another causal road user |
  |---|---|---|---|---|---|
  | N7, one run on detections | 75.1% | 81.5% | 158 | 201 | 66 |
  | **N8b, consensus on detections** | **80.0% (76.4-83.5)** | **86.0%** | 114 | 176 | 52 |
  | N1's single run (recordings' boxes) | 86.4% | 91.2% | 71 | 125 | 36 |
  | N6b + gate (adopted) | 70.4% | 76.3% | 35 | 458 | 13 |

  - The consensus removes about a fifth of N7's errors (342 against 423).
  - What is left, against the single run with the recordings' boxes:
    - silences (176 against 125), where the detector misses the cause or its tight box hides too little of it;
    - 43 more road users named that the consensus does not confirm.
  - By N8's pick it is not adopted (114 invented or wrong against 35).

### N8c. The self-explaining module with calibrated boxes, more proposals and a speaking margin (registered 2026-12-09 02:21, before its runs)
- **Why:** N8b agrees with the consensus in 80.0% of dev scenes but is silent in 176 where the driver reacts, and names 114 road users the consensus does not confirm. Its detector boxes are tight around the visible part, while the truth removes the recordings' full projected boxes.
- **Changes, all fixed on the calibration frames (N6b's 97 held-out drives), never on dev:**
  1. **Box shape:** detections at score 0.3 on the calibration frames are matched to the recordings' boxes (IoU at least 0.3, same class). Per class, the median width and height ratios and the bottom offset reshape every detection about its bottom centre (`narr_detect.py fit-boxes`, `--box-map`).
  2. **More proposals:** detection score at least 0.3 (was 0.5), still the 8 nearest.
  3. **Speaking margin:** the module names its cause only if the consensus effect is at least k × 1 m and at least k × 2 × the controls' median. k is the smallest value on a 0.1 grid from 1.0 whose share of invented + wrong causes on the calibration frames, against their own consensus truth, is at most N6b + gate's dev share against the consensus (35 of 1,710 = 2.05%) (`narr_truth2.py --choose-margin`).
- **Runs (desktop, overnight):**
  - detections (calibration, dev, navtest);
  - the module's consensus on dev (k = 1 first);
  - the consensus truth and the module's consensus on the 5,067 calibration frames, then the margin;
  - the consensus truth and the module's consensus on the 12,146 navtest frames.
- **Measures:** agreement with the consensus (all and stable scenes), invented + wrong, missed; on dev and then navtest, with every narrator scored on navtest's consensus.
- **Pick:** the module replaces N6b + gate if, against the consensus, it agrees more and names no more road users the driver did not react to than N6b + gate, on dev and on navtest.
- **N8c on dev (desktop jobs 533d, 533e and 534m, 02:22-06:28; read 09:07, late: the session was idle overnight; record `docs/navsim_eval/results/narration_n8c_dev_2026-12-09.json`):**
  - **Box shape (calibration frames, 16,821 vehicle and 2,597 pedestrian pairs):** the recordings' boxes are 1.21 times the detector's for vehicles (bottom 5 px lower), and 1.83 times as wide for pedestrians. Proposals per frame: 5.6 (N8b: 4.2).
  - **Margin:** on the calibration frames, the module at margin 1 agrees with their consensus in 85.6% with 6.9% invented or wrong. The registered rule picks k = 1.7: 80.8%, 1.82%.

  | dev-v2, against the consensus | All 1,710 | Stable 1,452 | Invented + wrong | Missed |
  |---|---|---|---|---|
  | N8b (tight boxes, score 0.5) | 80.0% | 86.0% | 114 | 176 |
  | **N8c at margin 1** | **80.4% (77.5-83.9)** | **87.3%** | 158 | 116 |
  | **N8c at margin 1.7 (calibrated)** | 76.5% (72.5-80.8) | 82.9% | 54 | 309 |
  | N6b + gate (adopted) | 70.4% | 76.3% | 35 | 458 |

  - The reshaped boxes and the extra proposals cut silences by a third (116 against 176) but add road users the consensus does not confirm (158 against 114).
  - The calibrated margin lands at 3.2% invented or wrong on dev, against 1.82% on calibration. So by the pick, N8c does not replace N6b + gate on dev (54 against 35), although it agrees more (76.5% against 70.4%).
  - The navtest test (job 535n, running since 06:28) decides as registered.
  - **Where N8c's 158 unconfirmed causes come from (dev, margin 1; read 09:08):**
    - **47 (30%) the truth cannot judge:** detections matching no listed road user. The truth lists only the 8 nearest recorded road users within 60 m.
    - **65:** listed road users whose truth effect stays under 1 m, while the module's reshaped box moves the plan by at least 1 m.
    - **46:** listed road users with a truth effect of at least 1 m that fail the control rule.
    - The module's effect on these is near the threshold (median 1.39 m for the invented ones).
  - **Candidates for the next round (not registered yet):**
    - list every recorded road user in view in the truth, with no cap of 8;
    - judge each physical road user with both box shapes in the truth, so that it no longer depends on one way of drawing the box.
- **N8c on navtest (desktop job 535n: 752,323 re-runs, 06:28-13:46; read 13:47; record `docs/navsim_eval/results/narration_n8c_navtest_2026-12-09.json`): on navtest the module beats the adopted narrator on both counts, but by the registered rule it is not adopted, because it failed dev's bound.**
  - **The consensus truth on navtest** repeats better than on dev: the halves agree in 89.0% (88.0-90.0), a ceiling of 94.2% for one half. 9,331 of 10,489 scenes are stable.

  | navtest, against the consensus | All 10,489 | Stable 9,331 | Invented + wrong | Missed |
  |---|---|---|---|---|
  | N1's single run (recordings' boxes) | 90.6% | 95.0% | 361 | 392 |
  | **Module (N8c) at margin 1** | **84.5% (83.1-85.8)** | **88.6%** | 727 | 620 |
  | **Module (N8c) at the calibrated margin 1.7** | 79.2% (77.2-81.4) | 83.5% | **157** | 1,832 |
  | N6b without the gate | 78.0% | 82.8% | 990 | 1,099 |
  | N6b + gate (adopted) | 76.1% (73.9-78.4) | 80.6% | 325 | 2,096 |
  | Plausible story (car ahead, else none) | 72.7% | 76.8% | 1,260 | 1,399 |
  | N5a | 68.7% | 72.6% | 549 | 2,637 |

  - **Against the pick:**
    - On navtest the calibrated module agrees more (79.2% against 76.1%) and names half as many road users the driver did not react to (157 against 325).
    - On dev it named 54 against 35. The rule asks for both, so N6b + gate stays. Navtest is 6 times larger; the dev failure is 19 scenes. This is the researcher's call (see STATUS).
  - **Toward 90%:** without the margin, the module reaches 88.6% on navtest's stable scenes and 84.5% on all, with no recordings. The single run with the recordings' boxes reaches 95.0% / 90.6%. The rest of the gap is the boxes and the proposals; N9 addresses the truth's side of it.

### N9. A truth over every road user in view, removed with both box shapes (registered 2026-12-09 13:21, before its runs)
The researcher, 2026-12-09 ~13:30: "Autonomously continue your work on improving explainability. You can use Anvil or the 4090 as much as you would like."
- **Why (N8c's error analysis on dev):** of the module's 158 causes the consensus does not confirm, 47 are road users the truth never lists, and 65 are listed road users whose truth box moves the plan less than 1 m while the module's box moves it more.
  - The truth lists only the 8 nearest recorded road users within 60 m (4.9 per scene, of 9.8 in view).
  - Its boxes are the recordings' projected boxes, one way of drawing a road user among several.
- **Changes to the truth (N8's consensus otherwise):**
  1. **Every recorded road user in view:** projected box at least 6 px each way, -5 to 100 m ahead, up to 16 per scene (`narr_scenes.py --x-max 100 --max-objects 16`).
  2. **Both box shapes:** each road user is matched to the best-overlapping raw detection of its class (score at least 0.3, IoU at least 0.3, each detection used once; `narr_detect.py attach`).
     - With a match, the effect is the mean of two medians: over the recordings' box versions (as is, +-2, +-4, +6 px) and over the detection box versions (as is, +4, -4, +2 px).
     - Without a match, as N8.
     - Halves: A = recordings' 0/+4/-4 and detection 0/+4; B = the rest.
  3. Controls, thresholds and the size-band fallback as N8.
- **Reported side by side from the same run:** the truth with the recordings' boxes only (N8's rule on the wider list) and the two-shape truth; each one's halves agreement and ceiling.
- **Scored against both:** N6b + gate (adopted), N6b ungated, N5a, N1's single run, and the self-explaining module (N8c at margin 1 and 1.7).
- **Pick, as N8c's:** a narrator replaces N6b + gate if, against the two-shape truth, it agrees more and names no more road users the driver did not react to, on dev and then on navtest.
- **Caution, stated now:** the two-shape truth shares one box shape with the module (detections, though raw rather than reshaped). This brings the truth closer to the module by design. Hence both truths are reported, and the halves agreement must hold for each.
- **N9 result on dev (desktop jobs 536s, 537d and 538t, 13:22-14:53; read 15:19; record `docs/navsim_eval/results/narration_n9_dev_2026-12-09.json`): the wider truth does not close the gap, so the hypothesis behind N9 is not supported.**
  - The truth now lists 8.0 road users per scene (N8: 4.9); 1,754 scenes have road users.
    - With the recordings' boxes only, the halves agree in 83.6% (ceiling 91.0%).
    - With both box shapes, they agree in 85.8% (ceiling 92.3%).

  | dev, 1,754 scenes: all / stable / invented + wrong | Recordings' boxes only | Both box shapes | Both shapes: names only road users the driver reacts to (post hoc) |
  |---|---|---|---|
  | Module (N8c) at margin 1 | 78.2% / 85.5% / 139 | 78.4% / 85.1% / 159 | 82.9% |
  | Module (N8c) at margin 1.7 | 73.8% / 80.8% / 44 | 75.5% / 82.3% / 43 | 78.4% |
  | N6b without the gate | 72.4% / 78.6% / 177 | 72.6% / 79.6% / 187 | 75.9% |
  | N6b + gate (adopted) | 68.2% / 74.7% / 27 | 69.7% / 76.1% / 30 | 70.7% |
  | Plausible story | 69.6% / 76.5% / 135 | 70.3% / 76.8% / 143 | 73.0% |
  | N5a | 59.6% / 65.2% / 44 | 61.3% / 66.7% / 44 | 61.8% |

  - **Reading:**
    - The module agrees as much as against N8's truth (78.2-78.4%, against 80.4%). Listing every road user removes the unlisted category, but makes the main cause harder to pick: "another causal road user" rises to 78-88 scenes.
    - The two-shape truth repeats slightly better (85.8% against 83.6%) and changes the scores by about a point.
    - By the pick: against the two-shape truth, the module at 1.7 agrees more (75.5% against 69.7%) but names 43 road users against 30. Not adopted on dev.
  - **A secondary measure, post hoc and labelled:** counting any road user the driver reacts to as right (not only the main one), the module reaches the last column. That measure matches the researcher's "faithful to the driver" (it never names a road user the driver ignores) but is not the registered one.
  - **The navtest run of N9 is stopped:** it would cost about 7 GPU hours for a truth that dev shows changes little. The compute goes to N10. Desktop job 539n was stopped after its first shard; the Anvil shards are cancelled.

### N10. The single-model narrator trained on the consensus (registered 2026-12-09 15:20, before its runs)
- **Why:**
  - The researcher would ideally keep a single model.
  - The self-explaining module is more faithful (navtest: 84.5% at margin 1, 79.2% calibrated) but needs a detector and about 70 re-runs per frame.
  - N6b, the single model, learned from N1's single runs, which repeat only 76.7%.
  - The literature says a learned explainer trained on unbiased labels can exceed its labels (`reports/Faithful driving self explanations.md`). Consensus labels repeat at 85-89%.
- **Labels:** N8's consensus (recordings' boxes, 6 removal versions, up to 8 controls) on 20,000 training frames.
  - The frames are a seed-2 sample of N6b's 91,375 labelled frames; the calibration drives were already excluded.
  - Wording v2 (`n6_labels.py --consensus-bands`): main cause by consensus effect, direction and counterfactual from the median move.
- **Narrator:** N6b's adapter as the start (`narr_single.py train --init`), 1 epoch on the 20,000 consensus-labelled frames, N6b's settings otherwise (lr 2e-4, rank 16, batch 4 x 4).
- **Gate:** N6b's rule against the consensus truth of the calibration frames (N8c's runs): the lowest threshold with invented + wrong at most 2.05% (`n6_gate.py --consensus-bands`).
- **Measures:** dev against N8's consensus and navtest against N8c's navtest consensus; all and stable scenes; invented + wrong; missed. Next to N6b + gate and the module.
- **Pick:** N10 + gate replaces N6b + gate if it agrees more with the consensus and names no more road users the driver did not react to, on dev and on navtest.
- **N10 result (desktop job 540c: 1.06M consensus re-runs, 0.6 h of training, 15:21-22:35; read 22:37; record `docs/navsim_eval/results/narration_n10_2026-12-09.json`): the consensus labels do not make the single model more faithful.**
  - Labels: 8,245 of the 20,000 frames (41%) have a consensus cause. Gate threshold 0.640 (calibration: 75.8%, 2.04% invented or wrong).

  | Against the consensus: all / stable / invented + wrong | dev (1,710) | navtest (10,489) |
  |---|---|---|
  | **N10 + gate** | 70.1% / 75.8% / 25 | 74.8% / 79.2% / 248 |
  | N6b + gate (adopted) | 70.4% / 76.3% / 35 | 76.1% / 80.6% / 325 |
  | N10 without the gate | 73.0% / 79.1% / 219 | 77.5% / 82.3% / 1,139 |
  | N6b without the gate | 73.6% / 79.2% / 196 | 78.0% / 82.8% / 990 |
  | The module (N8c) at margin 1 | 80.4% / 87.3% / 158 | 84.5% / 88.6% / 727 |
  | The module at margin 1.7 | 76.5% / 82.9% / 54 | 79.2% / 83.5% / 157 |

  - "What" stays at 95.0-95.2%.
  - **By the pick:** N10 + gate names fewer road users the driver did not react to (25 and 248), but agrees slightly less (70.1% and 74.8%). N6b + gate stays.
  - **Reading:**
    - Cleaner labels did not help. The single model's limit is not the noise in its labels but how well it can tell, from one reading of the image, which road user the plan depends on. Four rounds of learned narrators (N6, N6b, N10, with and without gates) sit at 73-78% against the consensus.
    - The only narrator that moves past that is the one that measures the driver: the module, 84.5% on navtest (88.6% on stable scenes).
  - Adapter `f5395f0a27a5f2fc` on the desktop and Anvil.

### N11. The module speaks only when it agrees with itself (registered 2026-12-09 22:38, before any computation)
- **Why (the module's navtest errors, N8c at margin 1, read 22:38):**
  - **Silences (620):**
    - 195: the detector misses the cause;
    - 285: the module's box moves the plan less than 1 m;
    - 140: the box moves it at least 1 m but fails the controls.
  - **Invented (508):** 124 unlisted; 255 where the truth's box moves the plan less than 1 m; 129 that fail the truth's controls.
  - **Wrong (219):** 48 unlisted, 102 and 69 alike.
  - **Another causal road user:** 282.
  - The effects sit near the thresholds: median 1.34 m for the module's invented causes, 1.59 m for the truth's missed ones. Most errors are borderline verdicts on either side.
- **Rule (no new runs; the module's consensus runs already have two halves):** the module names its main cause only if the consensus of each half (A: versions 0-2 with controls 0, 2, 4, 6; B: versions 3-5 with controls 1, 3, 5, 7) names that same road user. Otherwise it gives no reason. Margin 1; no other change.
- **Measured** on dev and navtest against the consensus truths, as N8c, next to N8c at margins 1 and 1.7 and N6b + gate.
- **Pick, as before:** it replaces N6b + gate if it agrees more and names no more road users the driver did not react to, on dev and navtest.
- **N11 result (CPU, read 22:41; outputs `exp/heads/narration/n11/` on the desktop): no better than the calibrated margin, and it fails the pick.**

  | Against the consensus: all / stable / invented + wrong | dev | navtest |
  |---|---|---|
  | **N11 (only when its halves agree)** | 76.7% / 83.0% / 67 | 79.6% / 83.9% / 392 |
  | Module at the calibrated margin 1.7 | 76.5% / 82.9% / 54 | 79.2% / 83.5% / 157 |
  | Module at margin 1 | 80.4% / 87.3% / 158 | 84.5% / 88.6% / 727 |
  | N6b + gate (adopted) | 70.4% / 76.3% / 35 | 76.1% / 80.6% / 325 |

  - Self-agreement silences about as many causes as the margin does, but keeps more that the truth does not confirm (392 against 157 on navtest).
  - **Where this leaves the 90% target (the reading after N6-N11):**
    - On navtest the consensus truth's own halves agree in 89.0%. The best camera-only narrator, the module at margin 1, agrees with the full consensus in 84.5% (88.6% on stable scenes).
    - Its errors are mostly borderline verdicts near 1 m, plus 195 causes the detector does not find.
    - Learned single-model narrators plateau at 73-78%.
    - 90% against this truth is within about 5 points of what the truth's own repeatability allows.

### N12. More proposals for the module (registered 2026-12-09 22:42, before its runs)
- **Why:** on navtest the detector misses 195 of the consensus truth's causes (N11's breakdown).
- **Change (N8c otherwise: calibrated box shape, the consensus procedure):** detection score at least 0.15 (was 0.3), up to 12 detections per frame (was 8).
- **Runs:** dev first. Navtest only if dev's agreement at margin 1 rises with no more than 10% more invented + wrong (174 or fewer, against 158).
- **Measures and pick as N8c:** against the consensus, at margin 1 and at a margin chosen again on the calibration frames.
- **N12 result on dev (desktop job 541p, 22:42-23:45; read 23:49; record `docs/navsim_eval/results/narration_n12_dev_2026-12-09.json`): no gain, so navtest is not run.**
  - 9.2 proposals per frame (N8c: 5.6).
  - At margin 1 the module agrees in 79.4% (N8c: 80.4%), is silent in 118 (116), and names 175 road users the consensus does not confirm (158). That is over the bound of 174 fixed at registration.
  - At margin 1.7: 76.1% and 64 (N8c: 76.5% and 54).
  - The extra low-score detections do not recover the missed causes. They add candidates the driver does not depend on.

### N13. A second kind of reason: the route (priority 2; registered 2026-12-10 23:50, before its runs)
- **Why:** the researcher's priority 2 is more kinds of reasons. Road-user faithfulness now sits within about 5 points of what its own truth can measure (N8c-N12). The route is the most direct further cause: the driver's prompt carries it as one line ("Route command: turn left.").
- **Test, exact by construction:** the default re-run with that line replaced, as a text intervention with no image change and no sampling noise.
  - "none given" is the removal ("without the route").
  - The other two commands give the alternatives.
- **Verdict:** the plan follows the route when removing it moves the 4-s point by at least 1 m (N1's threshold). Direction and size come from the move; "what" without the route from `narr_what` of that path.
  - There is no control: the intervention is deterministic and changes only the text.
- **Measures (dev-v2's 2,000 frames, then navtest's 12,146):**
  - the share of frames whose plan follows the route, by command and by the plan's "what";
  - how often the plan goes the opposite way under the opposite command;
  - examples.
- **The narration it enables** (template; checked live with one extra re-run, or in post): "turn left: following the route (without it, keep straight, 9 m to the right)". It is combined with the road-user cause when both are causal.
- **No pick yet:** this round measures how often the route is a cause. A narrator that speaks it is registered after the result.
- **N13 result (desktop job 542r: 70,730 re-runs, 23:51-00:16; read 00:19; record `docs/navsim_eval/results/narration_n13_route_2026-12-10.json`): the default mostly follows the road, not the route.**

  | | dev-v2 (2,000) | navtest (12,146) |
  |---|---|---|
  | Removing the route moves the 4-s point by at least 1 m | 13.0% | 10.1% |
  | ... when the command is "turn left" / "turn right" / "go straight" | 24.8% / 31.1% / 8.8% | 14.5% / 23.6% / 6.1% |
  | Plans that turn and depend on the route | 64 of 243 (26%) | 498 of 2,757 (18%) |
  | A turn command replaced by the opposite one moves the plan by at least 1 m | 53.5% | 49.1% |

  - Where the route matters, it mostly changes how far the plan goes, not what it does: median move 1.5-1.6 m; the "what" without the route is usually the same.
  - **Reading:**
    - Three quarters of the default's turns follow the road the camera shows, not the command. The command reverses only about half of the turns.
    - A faithful narration says so: "turn left: following the road" for most turns, and "following the route" only where the re-run shows the route decided it. Narrating a turn as route-driven would be unfaithful in about 75-80% of cases.
  - **Next (to register):**
    - the route reason in the module's narration, exact with one extra re-run per frame;
    - route labels for the single model on the training frames (5 re-runs per frame).

### N14. The single-model narrator with a second kind of reason, the route (registered 2026-12-10 00:20, before its runs)
- **Labels:** N6b's 91,375 training frames get N13's test (route replaced by "none given"; 5 re-runs per frame). The route clause, after any road-user reason (`n6_labels.py --route`):
  - "following the route" when removing it moves the plan by at least 1 m;
  - "following the road" when the plan turns but the route did not decide it;
  - otherwise nothing.
  - Example: "turn left: following the road." / "slow down: holding back for the car ahead; without it, 6 m farther; following the route."
- **Narrator:** from N6b's adapter, 1 epoch on these labels (N6b's settings). The road-user gate as N10 (consensus calibration, 2.05%). The route clause is not gated.
- **Measures:**
  - The route against N13's exact test on dev and navtest: the precision of "following the route", its recall, how often "following the road" is said of a plan the route decided, and the agreement overall.
  - The road-user faithfulness against the consensus as before, to check it does not drop.
- **Pick:** N14 + gate replaces N6b + gate if its road-user faithfulness is no lower (consensus, within 1 point on dev and navtest), its invented + wrong is no higher, and its route statements agree with the exact test in at least 90% of frames on both.
- **N14 result (desktop job 543t, 00:21-06:06; read 06:07; record `docs/navsim_eval/results/narration_n14_2026-12-10.json`): it passes the pick, so N14 + gate is the narrator of "default with narrator". It now gives two kinds of reason.**
  - **Labels:** of N6b's 91,375 training frames, 4,893 (5.4%) follow the route, and 10,927 turns follow the road.
  - Gate threshold 0.573 (calibration against the consensus).

  | | dev-v2 | navtest |
  |---|---|---|
  | Road users, against the consensus: N14 + gate (N6b + gate) | 69.8% (70.4%) | 75.3% (76.1%) |
  | Invented + wrong road users: N14 + gate (N6b + gate) | 30 (35) | 257 (325) |
  | Route statements agree with the exact test | **92.2%** | **94.0%** |
  | "following the route": said / right when said / found where the route decided | 184 / 78.3% / 55.4% of 260 | 1,002 / 74.9% / 61.2% of 1,226 |
  | "following the road" said of a plan the route decided | 12 of 142 | 132 of 1,655 |
  | "What" matches the path | 95.7% | 95.5% |

  - **By the pick:**
    - Its road-user faithfulness is within 1 point of N6b + gate on both, with fewer road users named that the driver did not react to.
    - Its route statements agree with the exact test in 92.2% and 94.0% of frames (bound 90%).
  - **A caution on that last number:** because only 10-13% of plans follow the route, a narrator that never mentions the route would agree in 87.0% (dev) and 89.9% (navtest). The informative numbers are the precision (75-78%) and the recall (55-61%) of "following the route".
  - Adapter `1cc750107a0c72a9`, on the desktop and Anvil.
- **A fix after the result (gate only, read 06:11):** `n6_gate.gated` dropped the route clause along with a low-confidence road-user reason, although N14 registered the route clause as not gated. It now keeps it.
  - The route scores above were computed on the ungated lines, and the road-user scores ignore route clauses, so no number changes. Only the gated text does.
- **The 20-s replay with N14 + gate (desktop job 544r, then the gate and the check re-run with the fix; page built 06:11, local `navsim_demo_renders/replay_v2_default_with_narrator_n14.html`, camera images, not published):**
  - "What" matches the plan in 97.1% of the 410 re-plans.
  - **Road users:** 160 of 163 reasons are verified in post by masking.
  - **The route:** 77 statements, 68 verified by the exact route test: 38 "following the route" and 30 "following the road". 9 are not confirmed. On the replay, 51 of 410 plans follow the route.
  - Each line carries its tags, e.g. "Speed up, nudge left: following the route. [route: verified, without it the plan moves 2.8 m]".

### N15. A third kind of reason: traffic lights and stop signs (priority 2; registered 2026-12-10 06:21, before its runs)
- **Why:** after road users (N1-N12) and the route (N13-N14), the next cause a driver reacts to is traffic control. The COCO detector the module already uses also finds traffic lights and stop signs.
- **Test (camera only):**
  - Traffic lights and stop signs detected at score 0.3 or more; the 4 largest boxes per frame (`narr_detect.py detect --control`).
  - Each is removed with N8's consensus: 6 versions of the box, up to 8 controls avoiding every detected box.
  - A light is causal when the consensus effect on the 4-s point is at least 1 m and twice the controls' median. Elevated objects get no ground position.
- **Measures (dev-v2, then navtest):**
  - frames with a light or stop sign detected;
  - the share whose plan depends on it;
  - how (held back / drew forward), what the plan does then, and examples.
  - The light's colour is not read; the narration says "the traffic light".
- **No pick yet:** this round measures how often traffic control is a cause the driver uses. A narrator that speaks it (labels on the training frames, as N14) is registered after the result.
- **N15 on dev (desktop job 545l, dev part 06:21-06:45; read 07:20; outputs `exp/heads/narration/n15/` on the desktop): the default reacts to a detected traffic light or stop sign in only 14% of the frames that show one, and almost never by stopping.**
  - 1,212 of 2,000 dev frames show a traffic light or stop sign (1.8 per frame).
  - In 170 (14.0%) the consensus says the plan depends on it: 113 traffic lights and 57 stop signs.
    - Held back 102, drew forward 61, sideways 7. "Drew forward" means the plan goes less far without it, as if it kept the driver moving.
    - The plan then is "hold speed" 68, "slow down" 56, "speed up" 24, "start off" 17, "stop" or "stay stopped" 5.
    - Median effect 1.58 m: mostly near the threshold.
  - **Reading:** a narration should name a traffic light only in these frames. Saying "stopping for the red light" whenever a light is red would describe the scene, not this driver. The navtest part is running.
- **N15 on navtest (job 545l, ended 08:34; read 09:50, after Anvil refused connections 08:20-09:45; record `docs/navsim_eval/results/narration_n15_traffic_control_2026-12-10.json`): rarer still, 7.7% of the frames that show one.**
  - 7,780 of 12,146 navtest frames show a traffic light or stop sign. In 597 the plan depends on it: 459 lights, 138 stop signs.
  - Held back 361, drew forward 219, sideways 17. The plan is "slow down" 284, "hold speed" 151, "speed up" 122, "start off" 22, "stop" 18. Median effect 1.4 m.
  - **Reading:** traffic control is a real but uncommon cause for this driver (about 5% of all navtest frames), comparable to the route (10%). It seldom stops the car by itself; stopping at lights usually follows the car ahead.

### N16. The single-model narrator with three kinds of reason: road users, the route and traffic control (registered 2026-12-10 09:51, before its runs)
- **Labels:** N14's 91,375 frames with their road-user and route labels, plus N15's test on the training frames.
  - Traffic lights and stop signs are detected at score 0.3; each detection is removed with the consensus procedure.
  - The clause comes after any road-user reason and before the route clause. "holding back for the traffic light (stop sign)" when it holds the plan back; "going with the traffic light (stop sign)" when it draws it forward; nothing otherwise.
- **Narrator:** from N14's adapter, 1 epoch, N14's settings. The road-user gate as N14; route and traffic clauses are not gated.
- **Measures:**
  - the traffic clause against N15's verdicts on dev and navtest (precision, recall, direction);
  - the road users against the consensus, and the route against N13's exact test, to check they do not drop.
- **Pick:** N16 + gate replaces N14 + gate if, on dev and navtest:
  - the traffic clause is right at least 60% of the time it is said and covers at least 30% of the frames where the driver depends on a light or sign;
  - the road-user faithfulness is within 1 point and its invented + wrong no higher;
  - the route agreement is within 1 point of N14's.
- **N16 result (desktop job 546n, Dec 10 09:52 - Dec 11 03:50; read 09:31, late: the session was idle overnight; record `docs/navsim_eval/results/narration_n16_2026-12-11.json`): the traffic clause is too unreliable, so by the pick N14 + gate stays.**
  - **Labels:** 61,736 of the 91,375 training frames show a light or stop sign. In 4,550 (7.4%) the driver depends on it: 2,912 lights, 1,638 stop signs.

  | | dev-v2 | navtest | Pick |
  |---|---|---|---|
  | Traffic clause right when said | 59.7% (37 of 62) | 53.8% (71 of 132) | at least 60% |
  | Traffic clause covers the frames where the driver depends on one | 22.7% of 163 | 12.2% of 580 | at least 30% |
  | Road users against the consensus: N16 + gate (N14 + gate) | 69.7% (69.8%), 26 (30) | 74.8% (75.3%), 257 (257) | within 1 point, no more invented |
  | Route agreement with the exact test: N16 (N14) | 92.8% (92.2%) | 94.3% (94.0%) | within 1 point |

  - **Reading:**
    - Road users and the route hold, and the route even improves a little (recall 65.6% against 61.2% on navtest).
    - But the traffic clause is rare and uncertain: the driver's dependence on a light is small (median 1.4 m) and seldom visible in the plan's "what". So the narrator learns to say it only occasionally, and is right about half the time.
    - A traffic reason is better given by measurement (N15's test, about 26 re-runs per frame with a light) than by the one-model narrator.
  - Adapter `383060699da91abc`, on the desktop and Anvil.

### Paused 2026-12-11 (09:41)
The researcher paused the explainability work to report it and move to the safety study (`docs/archive/SAFETY_STUDY_PLAN.md`). State at the pause:
- narrator of "default with narrator": N14 + gate (road users and the route, one 0.8B model);
- the most faithful narrator measured: the self-masking module (navtest 84.5% against the consensus; adoption was the researcher's open call);
- report: local `navsim_demo_renders/explainability_report_2026-12-11.html`.

## Advice integration
The advice track (an instructor line into the fast loop) is `docs/archive/CONTEXT_PLAN.md` section 5. The same intervention
test answers whether a line is actually used: remove it, re-run, and see whether the plan changes as the line implies.
