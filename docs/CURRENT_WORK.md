# Current work: what is running and what to do next

**State on 2026-12-18, 23:45 Eastern** (changes since 2026-12-15 are listed under the table). The plan, with its rules and change log, is [STUDY_PLAN_2026-12-15.md](STUDY_PLAN_2026-12-15.md). Nothing below depends on a personal computer staying on: the cluster's scheduler and the workstation's queue runner do the work.

## What is running

| Work | Where | Jobs | Continues by itself until |
|---|---|---|---|
| **Study A**, smaller and harder data (20 runs) | Cluster | 22782116 train; 22863417 (tasks 2-6), 22863419 (7), 22863420 (8) early resumes; 22782117 resume; 22782118 score | every run is scored |
| **Study B**, progress-only RL (12 runs) | Cluster, after A | 22782953 and 22782982 path generators, 22782983 and 22782984 RL, 22782985 score | every path set is scored |
| **Study C**, collision predictor | Workstation queue | `610_studyC-pool` done; `615_studyC-check2` passed; `616_studyC-tune` running; `617_studyC-final` | the navtest predictions exist |
| Study C's labels, second copy | Cluster | 22782180 (done: identical counts for all 68 sources) | done |
| **Qwen3.5-4B** fine-tune | Cluster | training done (22768486); 22768487-88 held (not needed); 22768489 predict; 22768490 score | scored |
| **Gemma 4 E2B** fine-tune | Cluster | 22769042 stopped at step 58,720 of 59,036; 22769044 finishes it (limit cut to 4 h); 22769045 predict; 22769047 score | scored |
| Model file check | Cluster | 22768427 (done) | compare `~/xv/sha_anvil.txt` with the workstation list |

**Changes on 2026-12-18**
- *Study A:* runs 2-6 hit their time limits (the scheduler gives as little as 8 h). All saved `checkpoint.pt` every 1,000 updates. Their resume pass only started after all 20 runs, so they were resubmitted at once; 22782117 now also waits for those jobs, so no run trains twice at the same time.
- *Qwen 4B:* training finished on 2026-12-17 (`run.json` written, exit 0). The two follow-up training jobs had nothing left to do but were holding up the prediction job. They are held and the prediction job no longer waits for them.
- *Gemma:* the 2-day training job ended 316 updates (about 15 minutes) short. Its resume job was cut to 4 h so it can fill a gap; the H100 queue is full until about 2026-12-23 anyway (the A100 queue is worse). Its smoke test hit its 30-minute limit after the probes, while training itself ran normally.
- *Study C:* `610`'s label check failed on the human path. The cause was found and recorded in the plan's [change log](STUDY_PLAN_2026-12-15.md#change-log): headings, not labels. The check was corrected and passed (`615`), and tuning was requeued unchanged (`616`, `617`). The workstation's GPU is shared with another user's jobs (about 9 GB). If a run runs out of memory, requeue it; finished runs are skipped.

**Check the state:**

```bash
ssh anvil 'squeue -u $USER -o "%i %j %T %r %S"'
source scripts/access/desk.sh
D 'tail -3 ~/queue/history.log; ls ~/queue/pending ~/queue/running ~/queue/failed | tail -20'
```

## What to do when each part ends

### Study C (first, about 2026-12-20)
1. **`610` and `615`:** done; the pool passed its check (`pool.ok`).
2. **`616` ends:** `~/navsim_workspace/exp/study_c/choice.txt` holds each arm's setting. Do not change it.
3. **`617` ends:** copy `exp/study_c/navtest/` from the workstation to the same place on the cluster, then run on the cluster:

```bash
cd ~/run_snapshots/study-b && source scripts/anvil/common.sh && activate_env "$NAVSIM_CONDA_ENV"
E=$NAVSIM_EXP_ROOT; N=$E/study_c/navtest
python pilot_sft/heads/study_stats.py collisions --exp $E --drives $E/heads/post_1202/navtest_all/drives_navtest.json \
  --labels b0_100=rlb-b0-speed100 b0_094=rlb-b0-speed094 b0_080=rlb-b0-speed080 d4_100=d4-b0-speed100 \
  --arm new=$N/new-s10.npz,$N/new-s11.npz,$N/new-s12.npz --arm frozen=$N/frozen-s10.npz,$N/frozen-s11.npz,$N/frozen-s12.npz \
  --arm blind=$N/blind-s10.npz,$N/blind-s11.npz,$N/blind-s12.npz \
  --primary new-blind frozen-blind new-frozen --out $E/study_c/result.json
```

   The primary result is `b0_100`. Repeat with the `-wrongimage` files in place of `new` and `frozen` for arm C3. Run it in a CPU job, not on a login node: it resamples 2,000 times.

### Study A
Every run must be scored first; the script refuses otherwise.

```bash
runs() { echo "$1=$(for s in 0 1 2 3 4; do printf "study-a-$1-s$s,"; done | sed 's/,$//')"; }
python pilot_sft/heads/study_stats.py pdms --exp $E --drives $E/heads/post_1202/navtest_all/drives_navtest.json \
  --arm $(runs full) --arm $(runs clean) --arm $(runs hard) --arm $(runs rand) \
  --primary hard-full hard-rand clean-full --secondary clean-rand --out $E/study_a_result.json
```

If a run is missing after the resume pass, submit the same array index again; finished parts are skipped.

### Study B
Path sets are named `study-b-<full|hard>-s<0-2>-<pdms|progress>-speed<100..080>`. `study_stats.py pdms` compares arms at one speed. **Not written yet:** the script that averages the reward effect over both models, and the one that compares at equal collision counts.

### Qwen 4B and Gemma
- **The smoke tests come first if the queue allows.** If one fails, hold that model's training job (`scontrol hold <job>`), fix it, and submit it again.
- Compare their text-path PDMS with the 0.8B's 85.61, not with 91.43. They are single runs, so a small gap is not evidence.

### For every finished model
Add a row to [MODELS.md](../pilot_sft/MODELS.md), keep a second copy on the other machine, and put the score file in `docs/navsim_eval/results/`.

## Waiting for a decision
- **Deleting loose image files on cluster scratch.** The `v1.0-large` and `v1-pilot` images are in two archives that match them file by file. Removing the loose copies would free about 250,000 of 1,000,000 files. No queued job uses them. Nothing has been deleted.

## Working from a new computer

This repository is public, so names, addresses and account ids are not in it. They are in a private note in the cluster home folder.

1. **Make a key.** Each computer gets its own; never copy a private key. The `.ssh` folder must exist first, and Windows does not expand `~` for `ssh-keygen`.
   - Mac, Linux or Git Bash: `mkdir -p ~/.ssh && chmod 700 ~/.ssh && ssh-keygen -t ed25519 -f ~/.ssh/anvil_ed25519`
   - Windows PowerShell: `New-Item -ItemType Directory -Force "$HOME\.ssh"; ssh-keygen -t ed25519 -f "$HOME\.ssh\anvil_ed25519"`
2. **Add its public line** (`~/.ssh/anvil_ed25519.pub`) to `~/.ssh/authorized_keys` on the cluster. Use a computer that already has access, or the cluster's Open OnDemand website (*Clusters > Shell Access*).
3. **Add to `~/.ssh/config`:**

```
Host anvil
    HostName <cluster address>
    User <cluster user>
    IdentityFile ~/.ssh/anvil_ed25519
    IdentitiesOnly yes
```

4. **Test:** `ssh anvil hostname`. Then read the private note: `ssh anvil cat private_handoff/ACCESS.md`.
5. **Workstation:** `ssh anvil cat .ssh/desk4090.host > ~/.ssh/desk4090.host`. Type the password as the only line of `~/.ssh/desk4090.pass` and run `chmod 600` on it. It is stored on no server.
6. **Test:** `source scripts/access/desk.sh; D hostname` (on Windows, in Git Bash). One login at a time; never retry in a loop.
7. **Code:** clone this repository and check out the working branch.

**Start jobs from one computer at a time.** Two sessions submitting work can collide on the workstation's queue.
