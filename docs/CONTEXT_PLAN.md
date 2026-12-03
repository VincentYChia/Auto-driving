# Context plan: what context helps the default system avoid collisions (from 2026-12-02)

**The researcher, 2026-12-02 ~22:20–22:35:** "the real problem ... is a problem of managing context. So the proper
question is to consider what context would be helpful here. ... We could test this by simulating a neutral
reasoner/narrator before collisions to test if and what helps avoid. Then for everything good we think about how we
can get that in the system automatically." "Everything above and in the future should be building on our best
model." The reasoner "updates slower and gives more general terms. For example, caution of car on X. Or upcoming left
turn. Or Bike on right. Or Car ahead braking ... think like a very chill hands off driving instructor." Narration
(explaining each drive command at the fast loop's rate) is a separate track. Perfect advice "is fine to look for ...
But I just wanted to caution against making it a goal. It does not need to be neutral, but neutral is easiest to
later reproduce en masse." "anytime you have a strong candidate the full NAVSIM test is fine ... don't hesitate to
final assembly and test multiple times. The goal will once again to maximize scores with emphasis on no collisions."

## The default system (everything builds on it and is compared with it)
- Inputs: one front-camera frame; speed, acceleration, yaw rate; 4 past poses over 1.5 s; route command.
- 0.8B pilot H1 (Qwen3.5-0.8B, LoRA SFT, vision encoder trained), one prefill.
- Path writer: B0 (`heads/c-r152-l12-18-24-s2-soup-b0`, `avg_3000_5000`): the flow generator on H1's layers
  12/18/24, RL on the PDM score.
- Fixed speed step after it: 94% (NAVSIM test 91.43 PDMS, 156 collision scenes, 1.28%).
- Step C (RL on the whole fast model) replaces B0 if it beats it on the NAVSIM test.

## 1. Quantization benchmark (first, quick, measurement only)
Five settings of the 0.8B (bf16 reference, FP8, int8 weight-only, 4-bit NF4, 4-bit int4 group-wise), the writer
unchanged: NAVSIM test (PDMS and collision scenes at 100/94/90% speed), time per plan at batch 1 on the 4090 (median
and p95; the highest steady plan rate), peak memory. Re-checked on the final system.

## 2. The context study (registered 2026-12-02 ~22:45, before any result)
**Simulated reasoner cues from the recordings.** At the moment of planning, from the scene's annotations at t ≤ 0
only (the current frame and the one 0.5 s earlier; nothing from the future, no instructions), short cues in the
reasoner's style:
- **Car ahead** (nearest vehicle with 0 < x < 40 m, |y| < 1.8 m in the ego frame): "car ahead stopped" (speed below
  0.5 m/s), "car ahead braking" (deceleration over the last 0.5 s above 1 m/s²), "slower car ahead" (more than 2 m/s
  slower than us), "car close ahead" (gap under max(5 m, 1 s at our speed)).
- **Bikes and pedestrians** within 25 m ahead and 6 m to the side: "bike on right", "pedestrian ahead", ...
- **Cars alongside** (1.8–5.5 m to the side, −5 to 15 m along): "car on left"; moving toward our lane faster than
  0.5 m/s: "car cutting in from right".
- None: "nothing notable". At most three cues, in that order of priority.

**How they enter the default system, untrained (zero-shot):** the line "Instructor: <cues>." is appended to the
0.8B's system text, before the image. The writer reads the hidden states from the image on, so its input layout is
unchanged and the cue acts only through the 0.8B's attention. Conditions:
- P0 no cue (the default; reproduces the stored features); P1 format control ("Instructor: nothing notable." in
  every scene); P2 car-ahead cues only; P3 + bikes and pedestrians; P4 + cars alongside and cutting in (all cues).
- S1/S4: the control and all cues as a line at the end of the user text instead (the writer then sees new tokens).
- The content effect is each condition minus its format control (P1 or S1), paired by scene.

**Test bed:** dev-v2 (navdev, 743 scenes, PDMS; navdev_all, 1,990 scenes, collision scenes), each condition at
100/94/90% speed (the curve, so caution is not mistaken for information).

**Rule:** a condition is a strong candidate if, at 94% speed, its navdev_all collision scenes are at least 20% below
its format control's and its navdev PDMS is at least the control's − 0.2; or its navdev PDMS is +0.3 or more with no
more collision scenes. A strong candidate goes to the full NAVSIM test (its cues computed the same way for navtest).
Cues from the recordings are an upper reference for what a reasoner could give, not a goal: the next step for any
cue that helps is producing it automatically (a reasoner over the last frames), and post-training the 0.8B with such
cues (likely needed, since H1 never saw them).

## 3. Then
Automatic cues (a reasoner over the last few seconds of video, checked against the recordings); post-training the
default 0.8B and writer with cue data (cue dropout so it drives without them), building on their weights; the
complete assembly and the full NAVSIM test, as often as a strong candidate appears.
