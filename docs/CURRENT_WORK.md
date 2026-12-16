# Current work: what is running and what to do next

**State on 2026-12-15, 20:30 Eastern.** The plan, with its rules and change log, is [STUDY_PLAN_2026-12-15.md](STUDY_PLAN_2026-12-15.md). Nothing below depends on a personal computer staying on: the cluster's scheduler and the workstation's queue runner do the work.

## What is running

| Work | Where | Jobs | Continues by itself until |
|---|---|---|---|
| **Study A**, smaller and harder data (20 runs) | Cluster | 22782116 train, 22782117 resume, 22782118 score | every run is scored |
| **Study B**, progress-only RL (12 runs) | Cluster, after A | 22782953 and 22782982 path generators, 22782983 and 22782984 RL, 22782985 score | every path set is scored |
| **Study C**, collision predictor | Workstation queue | `610_studyC-pool`, `611_studyC-tune`, `612_studyC-final` | the navtest predictions exist |
| Study C's labels, second copy | Cluster | 22782180 | `exp/study_c/pool` exists |
| **Qwen3.5-4B** fine-tune | Cluster | 22768415 smoke test; 22768486-88 train; 22768489 predict; 22768490 score | scored |
| **Gemma 4 E2B** fine-tune | Cluster | 22769040 smoke test; 22769042, 22769044 train; 22769045 predict; 22769047 score | scored |
| Model file check | Cluster | 22768427 | `~/xv/sha_anvil.txt` exists |

**Check the state:**

```bash
ssh anvil 'squeue -u $USER -o "%i %j %T %r %S"'
source scripts/access/desk.sh
D 'tail -3 ~/queue/history.log; ls ~/queue/pending ~/queue/running ~/queue/failed | tail -20'
```

## What to do when each part ends

### Study C (first, about 2026-12-17)
1. **`610` ends:** read its log (`~/queue/logs/610_studyC-pool.log`). It must end with `OK`; otherwise `611` stops by itself, and the labels need explaining before any training.
2. **`611` ends:** `~/navsim_workspace/exp/study_c/choice.txt` holds each arm's setting. Do not change it.
3. **`612` ends:** copy `exp/study_c/navtest/` from the workstation to the same place on the cluster, then run on the cluster:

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
