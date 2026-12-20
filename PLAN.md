# PLAN

The plan as the project ended: status, re-dated milestones, tasks, decisions, risks. The course finished Dec 17, when
the report was submitted. What follows the summary below is kept as the record of how the project ran. Nothing in it
is still to do.

## Finished (Dec 17)

- **Delivered:** the presentation on Dec 9 ([`docs/presentation.pdf`](docs/presentation.pdf)) and the report on
  Dec 17 ([`docs/report.pdf`](docs/report.pdf), built from `report/`), sent by email with a zip of the code and the
  Drive link to the data (P10).
- **Done:** P1–P10, and milestones 1–5, 7 and 8. Milestone 6, reality shaping, was dropped Dec 8 (D11). P9 left two
  things out (the user's call, Dec 16): orientation is not scored, and the Dec 7 charts are not re-made.
- **Result** (the report; `docs/experiments.md` E2): on held-out pose targets, scored by OptiTrack, the nominal
  policy fine-tuned with the delta model settles 42 mm from its targets, against 60 mm for the nominal policy (closer
  on 6 of 7 targets, p = 0.047) and 63 mm for DR (7 of 7, p = 0.016). DR fine-tuned with it (M3), as ASAP does, beat
  DR on 6 of 8 targets, 51 against 68 mm, not significantly (p = 0.20).
- **Kept:** every recorded session (`data/`) and every trained run (`runs/`) on the user's Mac, the recordings also
  on Google Drive (D2). The training ran on SCC, and its folder there was left as it was.
- **Open boxes below** are all in the Nov 17 weeks, which the P tasks superseded. None is pending.

## Status on Dec 8 (kept as a record)

- **Deadlines** (the user, Dec 5): the presentation is **Wed Dec 9** and the report is due **Thu Dec 17**. Both
  replace the Dec 10 of the Nov 17 plan.
- **The arm is fully built** and all six joints drive over CAN from `simgap.record` (the recording windows and
  `simgap.record.e1`). Every move keeps the dashboard's saved limits, speed and ramp (D10), every pose of a run is
  checked in sim first, and a live guard stops a run (R3).
- **OptiTrack** is on demand, with no booking. 19 balls sit on four bodies (robotic-arm `6d5fb21`). The Dec 7 session
  recorded the all-joints set (20 trials) and the every-joint hops (10) in `data/2026-12-07_e1_old`, but no rest, sweeps or
  sync move. The shoulder and elbow read 5–6° off OptiTrack, a constant offset the encoders cannot see (O7). On Dec 8
  the elbow's home sensor fell off and was put back in a new place (its home angle 5.3, robotic-arm `1c0e0bc`): at the
  preset the elbow now reads 0.6° from OptiTrack and the shoulder 4.3° (`docs/mocap.md`).
- **wrist_roll turned the wrong way** (OptiTrack against its encoder in every Dec 7 hop, and the Twin against the real
  gripper). Fixed Dec 8 in robotic-arm and pinned at `d8bd05e` (P1). Re-home wrist_roll before the next run.
- **wrist_roll's drive slipped in Lab 1** (found Dec 9 from OptiTrack, `docs/mocap.md`): the gripper turned 63–96 % of
  the encoder's motion in DR train-1 to train-5 of round 1, then not at all from train-6 of round 1 (22:49) to the end:
  every test run of M0 and M1, and all of round 2. Their tip positions are unaffected (the tip lies on its axis), the
  roll of their orientations is not. The delta model leaves wrist_roll out (the user, Dec 9).
- **Every policy predates D10.** They were trained Nov 17–18 on the repo's old 60 °/s caps, so they are retrained
  (P2) as `ArmReachPoseDash`, whose action is each joint's speed, with a dead zone against wiggle (v4, on SCC).
- **Ready for the arm, sim-tested only (Dec 8):** the live policy loop and its window, which shows the encoders',
  OptiTrack's and the sim preview's arms (P4, PR #28), and the target split (P3, PR #29) are on main.
- **Decided Dec 8** (the user):
  - The methods are compared on the **6-joint pose reach** (`ArmReachPose`) alone: nominal (M0), DR (M1), and DR +
    a delta model fitted on OptiTrack data (M3) (D11). The encoder-fitted delta model (M2) is dropped: the encoders
    follow the sim within about 1–2°, so it would have almost nothing to correct.
  - Every policy runs on the arm through a **live policy loop**, checked by a sim preview and stopped if it strays
    (D12).
  - **Reality shaping (M4) is dropped**, for time.
- **Next:** the v4 DR policy (P2), previewed in sim on every run of P3's split; then Lab 1 (P5), one joint first
  (`move only` base_yaw), then the training and test runs. If it doesn't run on the arm by the presentation, the
  presentation shows the retrained DR policy in sim, with the Dec 7 gap results.

## What changed from the proposal

| proposal | now | why |
|---|---|---|
| Reaching with "all assembled joints" | The **6-joint pose reach** (`ArmReachPose`: the tip to a target position and orientation, the gripper held) is the one task every method is compared on. Single-joint work stays as E1's gap measurement only. | The arm is fully built (Dec 5), and the user chose the task Dec 8 (D11). |
| Milestones Oct 31 – Dec 10 | Presentation Dec 9, report Dec 17, below | Nothing built before Nov 17; the report is due Dec 17 |
| DR vs the delta action model vs actuator reality shaping | DR vs the delta action model fitted on OptiTrack data, with nominal as a baseline. **Reality shaping dropped**, and **the encoder-fitted delta model dropped**. | Reality shaping: time (the user, Dec 8), and its identification needs speed-mode steps with no ramp, which D10 rules out. The encoder delta model: the encoders follow the sim closely: in the Dec 7 every-joint hops they stayed within about 1–2° of the simulated joint on every joint (RMS 0.85–1.85°), while OptiTrack read the shoulder about 5.4° and the elbow about 6.3° off, a gap the encoders cannot see (the user, Dec 8). |
| Moves as fast as [3]'s tests | The dashboard's saved speed and ramp (15 °/s; 22 °/s² at the shoulder) | The user's rule, Dec 7 (D10) |

**Priority order** (cut from the bottom if time runs short):
1. **Must.** M0–M3 on the pose reach on the real arm, on held-out test targets, scored by OptiTrack (H2 without M4,
   H3). The DR policy on the arm for the Dec 9 presentation, or in sim as the fallback.
2. **Should.** E1's gap decomposition (H1) from the Dec 7 trials plus the policy runs, on every joint.
3. **Won't.** Reality shaping (M4). Grasping, and the gripper's driver (R6): the pose reach holds the gripper.
   Single-joint tracking comparisons.

## Milestones (re-dated Dec 8)

| # | milestone | proposal | date | depends on |
|---|---|---|---|---|
| 1 | Policies trained in MuJoCo Playground | Oct 31 | done Nov 17–18; **retrained under D10 Dec 8** (P2) | the arm scene, actuator model |
| 2 | OptiTrack and encoder logging on one clock | Nov 4 | done Dec 7, **sync move Dec 8** (P5) | CAN layer, markers |
| 3 | Baseline gap measured | Nov 11 | first numbers Dec 7 (every-joint hops); with the policy runs, done Dec 16 (P9) | 1, 2 |
| 4 | Domain-randomized policy tested on the arm | Nov 18 | done Dec 8 (P5), shown Dec 9 | P1–P4 |
| 5 | Delta action model (OptiTrack) fitted, DR fine-tuned with it | Nov 25 | done Dec 9 (P6, P7) | 4 |
| 6 | Reality-shaping joint controllers tested | Dec 2 | **dropped Dec 8** | |
| 7 | Full comparison on the arm, and analysis | Dec 6 | done: Lab 2 Dec 9 (P8), the analysis Dec 16 (P9) | 5 |
| 8 | Presentation; final report | Dec 10 | done: presentation Dec 9; report submitted Dec 17 (P10) | 4; 7 |

## Tasks

The report's Appendix A says who did what (D4). **S** = sim, **R** = robot, **O** = OptiTrack, **M** = methods,
**A** = analysis/report. A task lists what it blocks.

### The final plan: Dec 8–17 (decided Dec 8)

**P** = the final plan. These come first. The weeks below are the Nov 17 plan, kept as a record: an open box there is
superseded by a P task unless a P task points to it.

Today, Dec 8, for the presentation:
- [x] P1 wrist_roll's direction fixed in robotic-arm: the Twin turns opposite to the real gripper (the user, Dec 8),
      and OptiTrack sees it turn against its encoder. Check the reduction while there: OptiTrack saw about 0.83× the
      encoder's motion. Fixed in a robotic-arm session (a branch, a PR the user merges), then the pin is bumped here.
      Then remove the charts' wrist_roll sign flip. *Blocks P2 and P5.*
      Done Dec 8, pinned at robotic-arm `d8bd05e`, arm.urdf unchanged, so the sim and its policies are too:
      - #225: `urdf_direction` −1 in `arm_settings.json`, so the Twin turns with the real gripper.
      - #226 (the user's call): the joint's sign −1 in `config.py`, so + turns the gripper the other way. Its saved
        angles were renamed with it: `home_deg` −1.1 and `urdf_direction` back to +1, at offset 178.9. A physical pose
        keeps its URDF angle, but its arm angle changes sign, so the Dec 7 recordings' joint map has the old sign. The
        user re-homes wrist_roll before the next run.
      - The reduction stays 2.0 (40T/20T). The 0.83 spread (−0.65 to −0.92 by trial) varies too much for a belt
        ratio, so it most likely comes from fitting wrist_pitch and wrist_roll together while all six joints hop.
      - No chart script carries the sign flip any more (P9).
- [x] P2 `ArmReachPose` retrained under D10, nominal and DR, on SCC. *Blocks P4 and P5.*
      - The sim already ramps on the dashboard's caps (`actuator.session_caps`), but targets move every 4–7 s
        (`POSE_RESAMPLE`). At 15 °/s a 60° shoulder move takes about 4.7 s, so give each target time to be reached.
      - Give wrist_roll the arm's range and the real preset as its hold pose (R5).
      - Film the DR policy for the presentation's fallback (`simgap.sim.video`).
      Dec 8, the DR policy is chosen (the user, after its video): **`runs/posedash_v4b_dr_s0/model_799.pt`**, in
      `ArmReachPoseDash10-DR` (`docs/sim.md`). The dashboard's limits, its preset as a start, holdable and clear
      targets held 10–14 s; each joint's speed as the action, under a dead zone of 0.2; the policy deciding 10 times
      a second. In sim it settles a median 30 mm and 4.1° from its targets, and its joints move a median 3.1 °/s once
      it arrives. The user ranks calm over precise: wiggle stresses the motors and joints. The way there, measured
      the same way (settled distance, angle, joint speed):
      | version | change | distance | angle | wiggle |
      |---|---|---|---|---|
      | old, Nov 18 (its own model) | | 15 mm | 9.6° | 14 °/s |
      | v1 | targets through a low-pass, two penalties | 33 mm | 6.4° | 10.8 °/s |
      | v2 | speed actions, still −20 | 71 mm | 3.2° | 4.7 °/s |
      | v3 | still −2 | 40–43 mm | 4.3–4.8° | 5.6–6.9 °/s |
      | v4a | dead zone 0.2 | 39 mm | 5.1° | 6.0 °/s |
      | **v4b** | dead zone, 10 decisions a second | **30 mm** | **4.1°** | **3.1 °/s** |

      The old policy cannot resume: the URDF flipped three joints' axes on Dec 5–6, and on today's model it misses by
      60 cm, so every run trains from scratch.

      Done Dec 8: the user picked the best of each by the same measures, calm first. **DR (M1):
      `runs/posedash_v4b_dr_s0/model_799.pt`. Nominal (M0): `runs/posedash_v4b_s2/model_799.pt`** (`ArmReachPoseDash10`,
      800 iterations). Medians of the settled distance, angle and joint speed, 128 worlds, 14 s holds:
      | v4b policy | in the nominal sim | in randomized sims |
      |---|---|---|
      | **DR, seed 0** | **31 mm, 4.6°, 2.0 °/s** | **30 mm, 4.1°, 3.1 °/s** |
      | DR, seed 1 | 33 mm, 4.5°, 3.3 °/s | 34 mm, 3.9°, 3.8 °/s |
      | DR, seed 2 | 39 mm, 4.2°, 4.8 °/s | 38 mm, 3.9°, 4.7 °/s |
      | nominal, seed 0 | 34 mm, 3.5°, 2.8 °/s | 37 mm, 3.6°, 4.5 °/s |
      | nominal, seed 1 | 34 mm, 3.9°, 4.1 °/s | 37 mm, 3.8°, 3.9 °/s |
      | **nominal, seed 2** | **31 mm, 4.7°, 1.7 °/s** | **30 mm, 4.4°, 2.3 °/s** |

      In sim the two picks are level, so DR shows no advantage there: what it buys, if anything, shows on the arm (P8).
- [x] P3 The target split, fixed in `configs/` before any policy run is recorded: training targets (the rollouts the
      delta models fit) and 10 held-out test targets, disjoint, all passing the sim check (`docs/experiments.md` E2).
      *Blocks P5.*

      Dec 8, written: `configs/pose_targets.toml`, by `simgap.record.pose_targets` (seed 1). The user's choices: 10 test
      and 30 training targets, spread over the whole safe range; each test target a run of its own from the preset
      (`test-01` ... `test-10`), the training targets five to a run (`train-1` ... `train-6`). Of 400 fresh draws of the
      task's target rule, 375 stay clear with 10° of slack. Test targets are at least 23 cm apart (orientation at
      10 cm per rad), every training target at least 10 cm from every test target, tips 33–66 cm from the base.
      Previewed with `posedash_dr_s2`: from the preset (82 % of the shoulder's torque), its way back to the preset
      peaks at 84–86 %, past the 83 % E1 allows. The user's call: a policy run may go 4 % over its start's load
      (86.4 % from the preset), the whole run, since those poses are up to 70° from the preset on some joint.
      Merged Dec 8 (PR #29, main `6aaed3b`).
- [x] P4 The live policy loop on the real arm (D12): read the encoders, ask the policy for the next targets, send them.
      *Blocks P5.*
      - Before anything moves, it runs the same policy on the same targets in sim and checks every pose of that
        preview: the table, self-contact, the torque (`simgap.record.safety`).
      - On the arm, it stopped (0xF7 to every board) if any joint got more than 10° from the preview, on top of the live
        guard (`simgap.record.guard`). Removed Dec 8 (the user's call): the preview stops nothing now, and how far off
        the arm is stays logged (`docs/experiments.md` E2).
      - The policy's action is each joint's speed: each step the target moves by action × the dashboard's speed ×
        20 ms, clipped to `tasks.dash_bounds`, as `components.VelocityTargets` does in sim. An action under
        `tasks.DASH_DEADZONE` (0.2) in absolute value counts as 0.
      - Targets stay inside the dashboard's Min / Max, at its speed and ramp. It has a `--dry-run`, and stops every
        motor on Ctrl+C, STOP or any exception.
      - It logs in `docs/data.md`'s format, plus the policy's observations and actions, and every joint's zero, so each
        run can feed a delta model and replay in sim.
      - It is tried first on the simulated boards, end to end.

      Dec 8, built (`simgap.record.policy`, and its window, now the recording window `simgap.record.window`, which shows the encoders',
      OptiTrack's and the sim preview's arms together); not yet run on the arm. A test pins its observation to the
      env's (1e-5), its targets to `VelocityTargets`, and its preview sim to the env (0.5° over 2 s). The real arm may
      lag the preview, so the 10° stop compares each pose with the preview's from 2 s before to 0.5 s after the same
      moment, the closest counting. The run's last target is where it started, so the policy brings the arm back
      under the same checks. On simulated boards: 49.8 steps a second (period median 19.6 ms, p95 26.9), 0.3° off
      the preview at most; checking a 26 s preview takes about 30 s on 10 processes. "Move only" (`--move base_yaw`)
      holds every other joint, in the preview and on the arm, for the first run (one joint first, AGENTS.md). Left:
      the loop's rate on the real bus (P5's first run), how the real boards follow targets streamed at 50 Hz (on the
      simulated boards, an oscillating stand-in policy drifted 10° off the preview and was stopped), and the
      retrained DR policy. Merged Dec 8 with the dead zone (PR #28, main `3c00587`); the box stays open until the loop
      has run on the arm.
      Then, for v4b (Dec 8): the loop asks the policy as often as its task did (`tasks.decide_every`, read from the
      run's log: every 0.1 s for `ArmReachPoseDash10-DR`) and holds the action in between, in the preview and on the
      arm. The way back is no longer the policy's (the user's call): after its targets, each joint goes back to the
      preset one at a time, at the dashboard's speed and ramp, checked with E1's rule from where the preview ends and
      again from where the arm stops. With v4b, all 16 runs of P3 pass the check, the way back included (7–26 s a
      run); on simulated boards a test run takes about a minute, 3.8° off the preview at most.
      Done Dec 8, on the arm (P5): 48.0–49.9 steps a second on the real bus, every run of every group finished. The
      10° stop ended the first `all train` 65 s into train-2 (the real elbow turned back about 0.5 s before the sim's),
      so the user had it removed. Without it, the arm went at most 2.5–52° off the preview's path a run: past 10° in
      12 and 11 of the two training rounds' 15 runs, 1 of DR's 9 test runs and 5 of nominal's 9.
- [x] P5 Lab 1, this afternoon:
      - Re-make Motive's bodies from all 19 balls and re-register. Check that the forearm stays seen.
      - Rest, then a sync move.
      - The first run on the arm: DR on test-01, base_yaw only (`move only`), method `first`.
      - DR on the training targets (the delta models' data), and on the test targets (M1's result).
      - Nominal on the test targets (M0).
      - DR on the training targets again: 75 of them since Dec 8 (45 appended, the user's call), so two rounds give
        the delta model 150 clips.
      - Each as one group from the recording window (`all train`, `all test`; Dec 8, the user's call): one OK per
        group, the runs chained target to target, back to the preset once at the end. test-07 is left out for both
        policies (the user's call, Dec 8): the nominal policy's way back from it fails the check
        (`docs/experiments.md` E2).
      - A sync move again at the end.

      Done Dec 8, 22:37–23:43, in `data/2026-12-08_e2` (2.0 GB, copied to SCC's `data/` as D2 says): rest, sync, DR `all train` twice (30 runs, 150
      clips), DR `all test` (9 runs), nominal `all test` (9 runs), sync twice, the live guard off; none stopped, every
      group back at the preset. The first run (DR on test-01, base_yaw only) is in `data/2026-12-08_e2_old`. Earlier
      tries stopped on Motive's misreads and on the 10° stop, and each re-homing started a fresh session; they are kept
      as `data/2026-12-08_e2_*_old`.

      **Milestone 4.** The presentation shows it Dec 9.

After the presentation:
- [x] P6 The delta action model fitted on P5's training runs, on OptiTrack's angles (M3) (`docs/methods.md`). The
      encoder-angle fit (M2) was dropped Dec 8 (D11). Use the `DeltaAction` env with PPO. The fallback is [3]'s one-step fit.
      ASAP needed about 100 clips for 4 joints; P5 records 75 training targets twice, 150 clips for 6. If that is still
      too little, fit Δ on the joints with the largest gap (the shoulder and elbow).
      Dec 9, built (branch `methods/delta-model`; `docs/methods.md` M3): the clips (`simgap.methods.delta_data`,
      `runs/delta/clips_2026-12-08.npz`, also on SCC), the `ArmDeltaAction` env, and P7's
      `ArmReachPoseDash10-DR-Delta`. The user's calls: Δ after the driver's ramp; in fine-tuning the policy observes the
      encoders' reading (angle minus Δ); PPO as ASAP; **five joints, wrist_roll left out**: its drive slipped (Status).
      OptiTrack's poses are dated by Motive's clock, 12–13 ms behind the encoders by the sync moves (`docs/mocap.md`).
      With Δ = 0 the sim is a mean 2.9° from OptiTrack over the env's 1 s episodes, the shoulder 5.4° and the elbow
      5.3°. Trained on SCC Dec 9 (`runs/delta_v1_s{0,1,2}`, 1000 iterations, 5 min each, level by iteration 200).
      Each run replayed whole in sim from its commands (`simgap.analysis.delta_view`), RMS from OptiTrack over the 30
      runs: original sim 3.46° (shoulder 5.96°, elbow 6.19°); with Δ 1.54–1.58° (shoulder 1.41–1.52°, elbow
      2.10–2.44°). These are the runs Δ was fitted on; none were held out. **The user picked seed 2**
      (`runs/delta_v1_s2/model_999.pt`, lowest on all three numbers, by 0.05° or less). `simgap.analysis.delta_video`
      films a run with both sims as ghosts over the real arm.
- [x] P7 DR fine-tuned in sim with the frozen Δ, resuming from P2's DR policy (`posedash_v4b_dr_s0`). **Milestone 5**
      (Dec 12; done Dec 9).
      Dec 9, the user's call: the nominal policy is fine-tuned with Δ too (`posedash_v4b_s2`, in
      `ArmReachPoseDash10-Delta`), beside DR (`ArmReachPoseDash10-DR-Delta`); M0 and M1 stay as they are. Both with
      seed 2's Δ, 400 iterations from the picks' `model_799.pt` (the critic starts afresh), 3 seeds each on SCC:
      `runs/posedash_v4b_dr_delta_s{0,1,2}` and `runs/posedash_v4b_delta_s{0,1,2}`. Before fine-tuning, the DR pick
      settles 32 mm, 4.0° and 2.3 °/s from its targets in its own sim, and 70 mm, 12.0°, 2.9 °/s with Δ in the loop
      (64 worlds, `simgap.sim.evaluate`): the sim's guess at what OptiTrack will score on the arm.
      **Checked against Lab 1** (Dec 9; its test runs were never used to fit Δ). The settled tip's distance from its
      target, median over the 9 test runs, last 2 s of each hold: M0 26 mm by its encoders, 59 mm by OptiTrack; M1
      25 mm and 66 mm. The sims at 128 worlds: M0 31 mm plain and 58 mm with Δ, M1 31 mm and 69 mm. So the encoders
      agree with the plain sim and OptiTrack with the sim with Δ, within 1–3 mm (different target sets; DR test-06
      had no tip frames).
      **Fine-tuned, Dec 9.** Settled medians in the nominal sim with Δ, 128 worlds, 14 s holds (distance, angle,
      joint speed); every run resumes with a fresh critic (Playground's resume):
      | policy | sim + Δ | plain sim |
      |---|---|---|
      | M0 `posedash_v4b_s2` | 58 mm, 11.9°, 1.7 °/s | 31 mm, 4.7°, 1.7 °/s |
      | M1 `posedash_v4b_dr_s0` | 69 mm, 11.5°, 2.6 °/s | 31 mm, 4.6°, 2.0 °/s |
      | **nominal + Δ seed 0** `posedash_v4b_delta_s0/model_1198` | **37 mm, 4.7°, 3.5 °/s** | 73 mm, 11.0°, 4.5 °/s |
      | nominal + Δ seeds 1, 2 | 36–44 mm, 4.2–4.4°, 4.8–5.6 °/s | |
      | **DR + Δ seed 0 (M3)** `posedash_v4b_dr_delta_s0/model_1198` | **43 mm, 5.1°, 4.8 °/s** | 76 mm, 10.7°, 4.1 °/s |
      | DR + Δ seeds 1, 2 | 40–42 mm, 4.3–4.6°, 5.1–5.2 °/s | |
      | seed 0s, 300 more at still −6 / −10 | 49–65 mm, 4.4–5.2°, 4.6–5.3 °/s | |
      | from M0/M1, desired KL 0.002 (gentler steps) | 71–74 mm, 5.3–6.4°, 6.6–6.9 °/s | |
      | seed 0s, 400 more, still −2 within 10 cm / 57° | 55–56 mm, 4.7–4.8°, 3.4–3.5 °/s | |

      Fine-tuning with Δ lands 25–30 mm closer and cuts the angle from ~12° to ~5°, but doubles the wiggle, in both
      sims. Δ's own jitter is small (0.01–0.02° a step, `simgap.analysis.delta_view`'s replays). The stillness cost
      acts within 3 cm and 17° of the target, while these policies settle 4–7 cm off it (the real tip, which they
      cannot see), so it barely applies; widening it calmed them only by giving the accuracy back. **The user picked
      the two seed 0s** for the arm (Dec 9, ~02:10), run that night from `data/2026-12-09_e2` as `dr_delta` and
      `nominal_delta`. Their previews from the preset pass every test target but test-04 (the way back takes the
      gripper 4.4 cm and 2.7 cm above the table, under 5 cm), and for nominal + Δ test-07 (3.9 cm), which no group
      runs. `simgap.analysis.finetune_video` films policies side by side on the same targets in the sim with Δ,
      with the wiggle; `simgap.sim.view --delta` drives the arm by hand with Δ beside the original sim.
- [x] P8 Lab 2: M0, M1 and M3 on the test targets, each 3 times, scored by OptiTrack. wrist_roll stays as in Lab 1
      (the user's call, Dec 9): the loop still commands it and its motor turns, but the gripper does not roll (its
      drive slipped, Status), so every policy behaves as trained; orientation is scored on the gripper's pointing
      direction only, roll ignored. Tip position is unaffected: it lies on wrist_roll's axis.
      Done Dec 9, 02:30–04:05, in three sessions, two power cuts apart (each re-homed): `data/2026-12-09_e2` (rest,
      sync, M3 and M0 `all test`, M1 test-01 to 03 before the power went out), `data/2026-12-09_e2b` (one rest, then a
      short cut one motor's power) and `data/2026-12-09_e2c` (rest, sync, nominal + Δ twice, M1, M0, M3). With Lab 1,
      M0 ran 3 rounds, M1, M3 and nominal + Δ 2 each (the user's call: enough for the report). Copied to the user's
      Desktop for Google Drive, not yet to SCC. The user's calls that night: wrist_roll left out of the
      encoders-against-OptiTrack check (64° apart after three runs), the way back 4 cm off the table (DR + Δ's test-04
      passes 4.4 cm), nominal + Δ's group without test-04 (2.5 cm), all in `docs/experiments.md`. Once the window's
      way back (DR, e2c) sent nothing and was marked not done; the arm came back by `policy.go_back` run on its own,
      the cause not found.
      Settled tip distance by OptiTrack, median over the test targets, last 2 s of each hold, per round: M0 59, 67,
      64 mm; M1 66, 65; M3 59, 48; nominal + Δ 40, 36. The sim with Δ had predicted 58, 69, 43 and 37. The tip's
      spread over those 2 s (wiggle): nominal + Δ 3–6 mm, M0 5–13, M1 10–11, M3 14–18. Per target, rounds averaged,
      Wilcoxon: nominal + Δ beats M0 on 6 of 7 (42 vs 60 mm, p = 0.047) and M1 on 7 of 7 (42 vs 63, p = 0.016); M3
      beats M1 on 6 of 8 (51 vs 68, p = 0.20, not significant). M0 repeats within a few mm per target across rounds.
      OptiTrack loses the tip at test-06 in most runs. `simgap.analysis.e2_scores` recomputes all of it from raw;
      the results and what they show are in `docs/experiments.md` E2. Orientation is not scored yet (P9).
- [x] P9 `simgap.analysis`: every table and figure from raw data and named runs, by one script. It produces the final
      tip position and orientation errors, per-joint tracking against the sim preview, and E1's gap split.
      **Milestone 7** (Dec 14). Re-make the Dec 7 charts here too: the script that drew them
      (`trial_charts`, branch `analysis/every-joint-figures`) was never committed, and only its PNGs survive in
      `runs/presentation/`.
      Dec 16, for the report (the user's call: the gap split, not orientation): `simgap.analysis.report` makes every
      figure and table the report cites, into `report/figures/` and `report/generated/`: the gap split on Lab 1's
      training runs (`docs/experiments.md` E1), the delta model's replays, E2 per round, in sim, and target by target.
      Orientation is not scored, and the Dec 7 charts are not re-made. Done Dec 16, to that scope.
- [x] P10 Report (`report/`): sections filled, `\todo{}`s gone, figures from P9. **Milestone 8** (Dec 17).
      Dec 16: drafted in full, 8 pages with references (the user's length), every section by Claude for the user and
      Thanu to edit; builds with `make` in `report/`.
      Dec 16, against the course rubric (the user pasted it): the method's equations and a table of the differences from
      ASAP, a data table (`simgap.analysis.report --only data`), related work set against ours, a conclusion and
      future-work section, and an appendix for the work distribution, whose names are `\todo{}`s for the user and Thanu.
      Body 8 pages, appendix and references on page 9. Submission (Dec 17, 11:59 PM, by email): the PDF, a zip of the
      code, and the Drive link to the data.
      Done Dec 17: submitted. The report was edited outside the repo for submission, and PR #51 (Dec 18) brought the
      edits back: the names in Appendix A, the lab photos (Fig. 3, Appendix B), periods for the semicolons that
      joined two sentences, and Fig. 7 cited. `report/` builds the submitted text, 9 pages, and `docs/report.pdf` is
      that build.

### Week 1: Nov 17–22

- [x] Repo set up: docs, PLAN, robotic-arm submodule, uv project (Playground 1.0.1, CPU/CUDA PyTorch), URDF load
      test, report skeleton, SCC job template
- [x] Playground 1.0.1 spike and SCC CUDA 13 driver check (`docs/sim.md`)
- [ ] **D1–D7 decided** (below). D1 and D9 decided Nov 17.
- [x] S1 `src/simgap/sim/scene.py`: the arm's `MjSpec` from the submodule URDF (`docs/sim.md` "Building the model").
      Both D1 variants, actuators on the three driven joints, explicit torque caps, collisions off, a `tip` site, and
      the `Reach3` target. A test that it compiles and holds a pose. *Blocks S2, S3.*
      Done Nov 17: starting gains, armature and caps in `constants.py`; the truncated arm holds within 0.4°, the full
      arm's shoulder falls to its limit at its worst pose; MuJoCo Warp matches C MuJoCo.
- [x] S2 Actuator model: [3]'s reference model, a critically damped position servo (MuJoCo `position` actuator with
      `kp`, `kv` and `armature`), Kp and D picked per joint within the MKS speed and acceleration limits
      (`docs/methods.md` "The simulated joint"). This is the sim that every method is measured against. *Blocks S3,
      M-all.*
      Done Nov 17, for the full arm (D1): targets go through the driver's trapezoidal ramp at the session caps
      (`configs/limits.toml`, 60 °/s and 200 °/s²) with velocity feedforward; Kp 300/700/300, D critical at the
      largest holdable inertia. Goal jumps now pass the goal by ≤ 0.45° (was up to 205 %). `actuator.holdable` marks
      where the full arm can hold itself: 68 % of the shoulder × elbow range with 0.59 N·m motors.
- [x] S2b The `all` variant (D1 revised Nov 17): every joint driven in sim. That adds forearm_roll, wrist_pitch and
      wrist_roll, plus the gripper as one motor on jaw_a, with jaw_b on the URDF's mimic. Each gets the S2 numbers in
      `constants.py`, the ramp (`[gripper]` caps for the jaw), the viewer's sliders, and `holdable(joints=, free=)`.
      `DEFAULT_VARIANT` stays `full` so S3 keeps working. *Blocks S6.*
      Done Nov 17:
      - Kp 30/30/2 on the wrist and 100 N/m on the jaw, critically damped. The caps are 1.62/1.62/0.29 N·m and 116 N.
      - The wrist moves the shoulder's load by ±0.35 N·m, so the arm holds whatever the wrist does in 64 % of
        shoulder × elbow (67 % with the wrist at 0).
      - Wrist and jaw goal jumps pass the goal by ≤ 0.16° or 0.06 mm.
      - The stiffened mimic keeps jaw_b within 0.03 mm.
      - MuJoCo Warp matches C MuJoCo to 1e-6.
- [x] S3 Playground envs, after the SO-101 pick-cube pattern, registered through `simgap.sim.train`. Train both
      nominal and DR (M1 ranges in `docs/methods.md`). *Blocks S4.*
      - `ArmJointTrack-<joint>` (one joint follows a reference window), trained to convergence on the desktop CPU
      - `ArmReach3` (tip to a target in the safe box, which sits inside `actuator.holdable`), CPU smoke run only

      Done Nov 17: all six `ArmJointTrack` runs converged in ~5 min each on the CPU, with a mean |error| of
      0.14–0.25° nominal and 0.30–0.35° with DR, against 0.56° for a fixed 100 ms lead. `ArmReach3` and `-DR`
      smoke-ran. Found: streamed 0xF5 targets make the modelled driver lag (it stops on every target), so policies
      lead their targets, and E0 step 4b checks the real driver. Switching the envs to the all-joints variant is
      S6.
- [x] S4 SCC environment (`docs/scc.md`), and `ArmReach3` trained there, nominal and DR. **Milestone 1.**
      Done Nov 17:
      - SCC has uv 0.13.6, the code in `/projectnb/rlvn/students/bhsu25/EC518-Final-Project`, and a venv
        (`--extra sim --extra cuda`, torch 2.13.0+cu130) that syncs in 42 s.
      - Three seeds each of `ArmReach3` and `-DR`, 1500 iterations, under robotic-arm pin `e138052`. All converged by
        iteration 750–1000 (`docs/sim.md`).
        reach_fine per step is 0.36–0.37 nominal and 0.32–0.34 DR. The last-step distance is 12.5–13.4 cm, but it
        includes targets still in transit.
      - Cost: 7–16 min per run, at 180–400k env steps/s depending on the GPU and DR.
      - Still to do: a deterministic evaluation of the settled tip error (A1). The policies are on the `full` variant
        and get retrained in S5/S6.
- [x] R0 The arm's driver as a package in robotic-arm (D9), done there under its own rules: a branch, and a PR the
      user merges. *Blocks R1.*
      - The BU Robotics Club's Arctos code (`BURC-ARCTOS-ARM/BU-robotics-club-arctos` at `adbdacf`, 41 tests green on
        a virtual bus) re-imported into `software/control/` as a real package, replacing the flattened April copy:
        the CAN interface, the MKS protocol, the tests, `test_all_commands.py`, the CLI and the CAN-command
        reference. Not the Arctos joint table, DH parameters or kinematics: the Arctos is a different arm.
      - The commands from manual V1.0.9 that E0 needs: 0x40, 0x01, 0x38, 0x4C, 0x98, and homing (0x91, 0x3B, 0x92).
      - What this repo needs from its API: sends that don't block on the reply, receive timestamps, the python-can
        interface as a parameter (socketcan and slcan), a fake bus, an e-stop to every mapped motor, and limits passed
        in by the caller.
      - Then here: bump the pin to the merged commit, `uv add --optional robot --editable
        ./third_party/robotic-arm/software/control`, and update `docs/hardware.md`'s pointers into `software/control/`
        in the same commit.

      Done Nov 17: robotic-arm PR #134, merged as `8092565` with its CI green, and pinned here. The package is
      `robotic_arm` 0.2.0, an editable path dependency in the `robot` extra; SCC's `sim` + `cuda` install set is
      unchanged. Still unconfirmed, for E0: the CAN ids (1–6 in chain order), every sign (+1), and the boards'
      firmware, so the e-stop sends plain 0xF7 unless `priority=True`. The pin also brought three CAD merges. They
      move link masses by grams (upper_arm −3.7 g, forearm +3.0 g), and the full arm's worst shoulder load goes from
      6.472 to 6.476 N·m. The holdable share and the max inertias are unchanged, so runs trained under the old pin
      (S3, S4) need no retraining for it.
- [ ] R1 `simgap.robot`: the experiment layer over R0's package. *Blocks R2, R3.*
      - The joint map (CAN id, `reduction`, sign; kept here until A4 sends the measured ones upstream), the safe box,
        `--dry-run`, an e-stop on exit, and the 0x98 heartbeat.
      - Batched polling (send all, then collect), and 0x01 auto-report if the firmware has it.
      - Tests on the package's fake bus.
      - The adapter per D7.
      - No MKS frame is built here. A protocol fix goes to robotic-arm (D9).
- [x] R1b The homed check (`AGENTS.md`, the user's rule, Dec 6): before any run that drives a joint, refuse unless
      it is homed. Nothing here ever sends 0x90, 0x91 or 0x92. 0x3B could not tell: its homing byte exists only
      since firmware V1.0.7, and shoulder_pitch and elbow_pitch run V1.0.6 (robotic-arm `cad/docs/open_issues.md`).
      The manual does not say whether a later 0x92 clears its "success", and the dashboard sends 0x92 to every board
      it sees come on. Done Dec 6 with robotic-arm PR #219, pinned at `732ce27`: `Arm.check_homing()` refuses unless
      the user homed all six joints in the dashboard and nothing moved since, and `Arm` moves nothing until it
      passes. `simgap.robot.connect` calls it before any motion and saves the homing on the way out.
- [ ] R2 E0 on base_yaw. *Blocks M3's design and R3.*
      - Firmware version (0x40: V1.0.9 for auto-report), CAN id, reduction, sign.
      - Round-trip time and polling rate, for 1 and 3 motors. Also the driver's auto-report mode (0x01) and 1 Mbit/s.
      - ~~0xF6 speed-mode step responses at acc = 0, to identify the speed loop's α for reality shaping.~~ Dropped
        with reality shaping, Dec 8; acc = 0 also breaks D10.
      - The MKS settings in use, recorded.
- [ ] R3 `simgap.record`: an encoder + command logger writing `docs/data.md`'s format, on base_yaw, with no
      OptiTrack yet. First encoder-only E1 trials (steps, sinusoids).
      Dec 7: the recorder is built and dry-run end to end, not yet run on the arm.
      - The recording window `simgap.record.app` previews a run in sim (a timeline to scroll, each step listed), then
        runs and records it with a STOP, showing the arm as the encoders and OptiTrack see it and saving a video of
        each trial. `simgap.record.e1` does the same from a terminal.
      - Every move keeps the dashboard's limits, speed and ramp (D10), and every pose of a run is checked in sim first:
        5 cm off the table, 1 cm between parts, 10° of slack (`simgap.record.safety`).
      - E1 was re-cut for the dashboard's ramps (test sinusoid 10° / 6 s), and an all-joints set added for the reach's
        delta models: about 29 + 55 + 28 + 22 min of arm time.
      - Every recording replays in sim from its files alone (`simgap.record.replay`): within 0.3° of the simulated
        boards' encoder on every joint.
- [x] O1 Markers: 14 balls glued straight onto the base (5), upper arm, forearm and gripper (3 each), Dec 6, with no
      printed mounts (D6). Their spots are in robotic-arm `cad/robot/markers.json`, checked for pattern symmetry and
      clearance (`docs/mocap.md`). A 4th ball on each 3-ball body is optional, if the lab check shows long gaps. Dec 7: the upper arm dropped out
      at the preset, so it got two more balls, U4 and U5 (robotic-arm #223, pinned `29451b2`; five-ball body
      registered at 3.8 mm RMS, `docs/mocap.md`). Later Dec 7: U6, F4 and G4 (robotic-arm, pinned `6d5fb21`), a spare
      ball on every body; Motive's bodies to re-make from all their balls and re-register.
- [ ] O2 `simgap.mocap`: a NatNet client that logs to the same clock. Tested against Motive's playback or a
      recorded take before lab time is spent.
- [ ] O3 Book the OptiTrack sessions for weeks 2 and 3 (D5).

### Week 2: Nov 23–29

- [ ] O4 First OptiTrack session (base_yaw):
      - noise floor at rest
      - joint-axis fit
      - the sync move, with the clock offset checked against `docs/data.md`
      - the full E1 command set, 5 repeats

      **Milestone 2** (by Nov 24).
- [ ] A1 `simgap.analysis`: `q_sim`/`q_enc`/`q_mocap`, gap decomposition, E1 tables and plots for base_yaw.
      **Milestone 3 (base_yaw)**.
- [ ] M1 DR tracking policy on base_yaw: M0 vs M1 on the test trajectories, scored by OptiTrack. **Milestone 4
      (single-joint)**.
- [ ] M2 Delta action model (`docs/methods.md`):
      - Build the `DeltaAction` env, trained with PPO on base_yaw training trials twice, once on encoder state and once
        on OptiTrack state.
      - Fine-tune the tracking policy with each frozen Δ, then test M2 vs M3. **Milestone 5 (single-joint)**.
      - Fallback if PPO on Δ is unstable: [3]'s one-step fit, as per-step labels plus regression
        (`docs/methods.md`).
      - Start the env on recorded encoder-only trials from R3 before OptiTrack data exists.
- [ ] M3 Reality shaping on base_yaw, adaptation (a): the host outer loop over 0xF6 speed mode, with α taken from R2's
      identification. Test on the [3] sinusoid against the reference model's output. Fallback (b) is feedforward-only
      over 0xF5. **Milestone 6 (base_yaw)**. **Dropped Dec 8** (the user: time).
- [ ] S5 Reach3 policy retrained with D1 settled, and every policy retrained under the dashboard's speeds and ramps (D10, Dec 7). Sim-to-sim check: a policy trained on nominal, tested on a perturbed
      sim (sanity for DR ranges).

### Week 3: Nov 30 – Dec 6

- [ ] R4 Shoulder and elbow bring-up as they arrive: E0 for each, and the safe box for the 3-DOF reach checked in sim
      first.
- [ ] O5 Session: E1 on shoulder (unloaded and loaded) and elbow. **Milestone 3 complete** (by Dec 2).
- [ ] M4 Reach on hardware:
      - M0/M1 (**Milestone 4**, Dec 3)
      - reach training rollouts → delta models → M2/M3 (**Milestone 5**, Dec 4)
      - ~~M4 with reality shaping on all three joints (**Milestone 6**, Dec 4)~~ Dropped Dec 8.
- [ ] A2 Full comparison: every table and figure regenerated from raw data by one script. **Milestone 7** (Dec 6).

### The wrist and gripper (Could; D1 revised Nov 17)

- [ ] S6 The envs on the all-joints variant, unblocked since S3 merged (Nov 17):
      - `DEFAULT_VARIANT = "all"`, and the envs on it, with the untracked joints at the env's hold pose.
      - Reach targets from `holdable(..., free=WRIST)` if the policy moves the wrist, or at the hold pose if it
        doesn't (`docs/sim.md`).
      - ~~M1's damping and friction ranges scaled for the wrist (`docs/methods.md`).~~ Done in S7.
      - `ArmJointTrack-<joint>` for the wrist joints.
      - The call sites to change (holdable's `joints=`, writing jaw_b with jaw_a, the hold pose) are listed in
        `docs/sim.md` "Environments". Per-joint ramp caps and the DR ranges were done in S7.
- [x] S7 `ArmReachPose` (sim only, Could): the tip to a target position and orientation, on the `all` arm, with the
      six arm joints driven and the gripper held. Targets from holdable six-joint poses, so all reachable
      (`docs/sim.md`). Trained on SCC, nominal and DR. Plus `simgap.sim.evaluate`: the settled tip error, read before
      each target moves, for any reach policy.
      Done Nov 18, after three reward designs (`docs/sim.md`).
      - v1 reached but ignored orientation (31°). v2 oriented but ignored position (10 cm).
      - v3 scores both on one scale (1 rad = 10 cm): 11.6–12.4 mm and 6.4–7.2° settled, nominal, 3 seeds.
      - DR costs about 1 mm in the nominal sim, and holds 14–15 mm in randomized sims where nominal drifts to
        17–20 mm.
      - The settled-error evaluation also gave ArmReach3 its real figure: 6 mm, not the 12.5 cm transit metric.
        DR there: 7–8 mm against 9–10 mm in randomized sims, the first S5-style check that M1 works.
      - `simgap.sim.video` films a policy for slides.
- [ ] R5 Wrist bring-up, after R4. Until it is done, the real wrist is held still by its powered motors, at the pose
      the sim holds.
      - E0 for forearm_roll, wrist_pitch and wrist_roll: CAN id, firmware, reduction, sign, and whether the home
        switch is wired. Their entries go in the joint map, and the safe box is re-checked with the wrist free.
      - Session caps: `acc` 122 for forearm_roll and wrist_pitch. wrist_roll's driver cannot ramp below 235.29 °/s²,
        so it runs at `acc` = 1 under its own 235.3 °/s² cap. The user decided this Nov 17. The cap is in
        `configs/limits.toml` `[joint.wrist_roll]`, and the sim's ramp uses it too. Having the host ramp it instead
        was rejected (`docs/sim.md`).
      - The polling rate re-measured with 6 motors.
      - wrist_roll: the real gripper sits half a turn from the CAD's, so the arm's 0 is URDF 178.9 (robotic-arm #221)
        and its saved ±180 is URDF −1.1..358.9, past the URDF's ±166. Before the sim drives wrist_roll or replays the
        real one, give it the arm's range (`constants.py`), and its hold pose the real preset.
- [ ] R6 Gripper driver (D8). The MG996R is a PWM hobby servo, not a SERVO42D, so robotic-arm's CAN layer does not
      reach it. The microcontroller's firmware goes in robotic-arm's `software/firmware/<board>/` (D9), and the host
      side lives here. The driver keeps `AGENTS.md`'s safety rules:
      - targets clamped to ±10.5 mm, and ramped under the `[gripper]` caps
      - `--dry-run`
      - a PWM cut that every motion script calls on Ctrl+C or any exception, alongside 0xF7 to the CAN motors

      Also:
      - Check that the unit's pulse range covers ±84° at the pinion (±10.5 mm per jaw). 1–2 ms pulses commonly give
        only about 120°.
      - It has no position feedback, so log the command, plus a jaw marker if the jaw's state matters.
- [x] O7 `simgap.mocap.view` (Dec 6): the arm where OptiTrack tracks it, live or replayed, beside the encoder ghost
      (live: the dashboard's UDP angle stream). Registered from the balls: Motive's definitions over NatNet against
      `markers.json`, no motion (`docs/mocap.md`). Run live at the lab Dec 6. It found the real gripper about 171°
      round from where the URDF put it at wrist_roll 0 (the user confirmed OptiTrack's is right); robotic-arm #221
      fixed the mapping (pinned `748e311`), leaving 6°. Against the dashboard, the shoulder reads +5.2° and the elbow
      +7.7° (`docs/mocap.md`): for E1 to split into a constant (homing) offset and sag.
- [ ] O6 Markers for a driven wrist. Probably none new: elbow_pitch and forearm_roll split from upper_arm → forearm,
      and wrist_pitch and wrist_roll from forearm → tip, each pair perpendicular (`docs/mocap.md`). Re-check the forearm
      balls' clearance over forearm_roll first: F2 and F3 come within 1–2.5 mm of `elbow_link` parts.

### Final: Dec 7–10

- [ ] A3 Report (`report/`): sections filled, `\todo{}`s gone, figures from A2. Presentation slides.
      Superseded by P10 (report Dec 17); the presentation is Dec 9.
- [ ] A4 Upstream, as PRs to robotic-arm: the CAN ids, signs and limits measured in E0 (R2, R4, R5) into `config.py`,
      plus any reduction E0 contradicts.

## Open decisions

None is open any more: the project ended Dec 17. D2 and D4 were settled in practice, as their rows say. D7 and D8 were
never needed: the CANable kept slcan, and the pose reach held the gripper still.

| # | decision | default / recommendation | decide by |
|---|---|---|---|
| D1 | What is mounted past the elbow during experiments, and what moves | **Decided Nov 17: the full arm. Revised Nov 17 (the user's call): the wrist is no longer locked.** Every joint is drivable, the wrist and gripper included, for training and experiments: the `all` variant in `scene.py`. Consequences: the shoulder (6.81 N·m with the 48 mm motor at 0.59 N·m, which needs the MKS current at 2000 mA) holds the worst pose (6.48 N·m, 6.52 with the wrist anywhere) with no headroom, so the arm may only go where `actuator.holdable` allows 20 % headroom: 68 % of the shoulder × elbow range with the wrist at 0, about 64 % whatever the wrist does (`free=WRIST`), ruling out mostly forward lean with the elbow raised (`docs/sim.md`); the safe box and the reach targets sit inside it. The S3 envs still build on `full`, which welds the wrist, until S6; while a real run uses them, its wrist is held still by its powered motors. The truncated arm (2.6 N·m peak, with its 50 g tip plate) stays buildable for comparison. | ~~Nov 20~~ done |
| D2 | Where the shared raw data lives | Recommended: SCC `/projectnb/rlvn/students/bhsu25/EC518-Final-Project/data` as the master (fine-tuning reads it there), plus a synced copy for whichever partner lacks SCC access to that folder. **Settled in practice: Google Drive.** Lab 1's and Lab 2's sessions went to the user's Drive on Dec 9 (the folder `EC518-data-2026-12-09` and a zip of it), and an archive, `EC518-Robot-Learning-data.tar.zst`, followed on Dec 19. The originals stay in `data/` on the user's Mac. | ~~first recording (R3)~~ done |
| D3 | Final report and presentation requirements: length, format, presentation date and length | **Dates known Dec 5:** the presentation is Dec 9 and the report is due Dec 17. Length and format still come from Blackboard or the instructors. The report skeleton assumes IEEEtran like the proposal. | ~~Nov 20~~ dates done |
| D4 | Who owns which track | e.g. one on **S + M** (sim, policies, delta model), one on **R + O** (robot, logging, OptiTrack). A (analysis/report) is shared. **Settled in practice:** the report's Appendix A says who did each task. | ~~Nov 18~~ done |
| D5 | OptiTrack session dates | **Decided Dec 5: no booking.** OptiTrack is available on demand, so sessions are short and many: Lab 1 on Dec 8 (P5) and Lab 2 after the fine-tuning (P8). | ~~Nov 19~~ done |
| D6 | Where the marker-mount CAD lives | **Decided Dec 6: no mount CAD.** The balls are glued straight onto the links, so they are part of the arm: their spots live in robotic-arm, `cad/robot/markers.json` beside the URDF, which its dashboard's Twin draws, and this repo reads it through the submodule. This repo keeps only the Motive side: the body names and topics in `configs/mocap.toml`. Replaces the proposal to keep mount CAD here under `hardware/marker_mounts/`. | ~~O1~~ done |
| D7 | CANable firmware: keep slcan, or flash candleLight | **candleLight**: SocketCAN `can0`, kernel timestamps on the same clock as OptiTrack's, better under load (`docs/hardware.md`). Cost: the reflash only. Since R0 the package takes the interface as a parameter, and its launcher skips the serial-port search under `--interface socketcan`. It's reversible. Try slcan first if flashing is a hassle, and switch if E0's timing or rate falls short. | R1 |
| D8 | How the host drives the gripper's MG996R (PWM, not CAN) | A small USB microcontroller (an RP2040 or Arduino) that takes jaw targets over serial and puts out the 50 Hz PWM, with a watchdog that cuts the PWM if the host goes silent, like 0x98 on the MKS drivers. The servo gets its own 5–6 V supply. A PCA9685 board is the alternative. | R6 |
| D9 | Where the arm's driver and firmware live | **Decided Nov 17 (the user's call): robotic-arm.** The CAN interface, the MKS protocol, the joint and arm layers and the CLI are the arm's software, not this study's, so they live in robotic-arm's `software/control/` as a package (R0), and this repo installs it from the submodule. One pin then fixes both the URDF the sim uses and the driver the arm runs. This repo keeps only the experiment layer (`simgap.robot`: the joint map until A4, the safe box, caps, logging, reality shaping). The gripper's firmware (D8) goes in robotic-arm's `software/firmware/<board>/`. Cost: a driver fix during bring-up is a robotic-arm PR plus a pin bump (Risks). If the club wants to share the MKS layer, it moves out of robotic-arm into a package of its own later; it imports nothing arm-specific, so that stays cheap. | ~~R1~~ done |
| D10 | How fast and where the real arm may move | **Decided Dec 7 (the user's call): the dashboard's saved settings, nothing else.** "No joint should move faster than the speeds saved in dashboard", "ramps should be exactly from the dashboard as well": every move at the saved normal speed (15 °/s, under the 50 °/s Speed limit, down to a whole motor RPM) with the saved board ramp (acc 1: 78 °/s² at base_yaw, 22 at the shoulder, 21 at the elbow), inside the saved Min / Max. The sim uses the same caps (`actuator.session_caps`). Replaces the repo's own 60 °/s / 200 °/s² caps and its safe box: every pose of a run is checked in sim instead, since the saved limits reach the table. Consequences: [3]'s 20° / 2.5 s test sinusoid is out of reach (E1's is 10° / 6 s), and every policy is retrained (S5). Open: base_yaw's dashboard smoothing is an S-curve, which the motor package cannot send; runs here use its saved board ramp, acc 1. | ~~Dec 7~~ done |
| D11 | The task and the comparison | **Decided Dec 8 (the user's call).** The 6-joint pose reach (`ArmReachPose`, gripper held) is the one task. The test compares nominal (M0), DR (M1) and DR + a delta model fitted on OptiTrack data (M3), on held-out test targets. **Revised Dec 8 (the user): the encoder-fitted delta model (M2) is dropped**: the encoders follow the sim closely: in the Dec 7 every-joint hops they stayed within about 1–2° of the simulated joint on every joint (RMS 0.85–1.85°), while OptiTrack read the shoulder about 5.4° and the elbow about 6.3° off, a gap the encoders cannot see. Fitted on encoder angles, Δ would have almost nothing to correct. **Reality shaping (M4) is dropped** for time; its identification at acc 0 would also break D10. Consequences: wrist_roll's direction must be fixed first (P1); H2 is judged on M3 alone; and H3 (OptiTrack against encoder) is not tested directly, though the encoders' agreement with the sim is its premise: a delta model can only correct what its sensor sees. | ~~Dec 8~~ done |
| D12 | How a policy runs on the real arm | **Decided Dec 8 (the user's call): a live policy loop** that reads the encoders and sends the policy's next targets, rather than replaying its sim commands. Its exact path is not known ahead, so before anything moves it runs the same policy on the same targets in sim and checks every pose of that preview. On the arm it stops if any joint gets more than 10° from the preview, on top of the live guard. The same runs are M1's test and the delta models' data. | ~~Dec 8~~ done |

## Risks

| risk | effect | mitigation |
|---|---|---|
| Shoulder or elbow later than ~Dec 1 | No hardware reaching | Single-joint results are the floor (priority order). Reaching stays sim-only plus whatever joints exist. |
| Shoulder torque short of the load | Stalls, lost steps, unsafe | D1 kept the full arm, so the arm stays where `actuator.holdable` allows (20 % torque headroom) and the safe box sits inside that. The stepper's closed loop reports a shaft error (0x39), so log it. If E0 shows less torque than estimated, the truncated arm is the fallback. |
| Driver fixes found during bring-up live in robotic-arm (D9) | Each is a robotic-arm PR plus a pin bump, which slows R2, R4 and R5 | R0 lands the V1.0.9 commands before E0. A fix is tested by checking its branch out in the submodule, and the pin is committed only at a merged commit on robotic-arm's `main`. |
| CAN polling too slow for the live policy loop (D12) | The policy acts on stale angles | The boards ramp each target at 15 °/s, so a slower loop still moves smoothly. P4 measures the loop rate on the arm first. If too slow, the policy runs at a lower control rate and is fine-tuned in sim at that rate. |
| Too little data for a 6-joint delta model | Δ overfits or learns nothing | ASAP needed about 100 clips for 4 joints. Fit Δ on the shoulder and elbow only, where the gap is largest, or use [3]'s one-step fit (P6). |
| wrist_roll's fix (P1) is late | No 6-joint run on the arm | P1 comes first today. If it's not merged, the presentation shows the DR policy in sim (P2). |
| OptiTrack precision vs ±0.38° backlash | H1 unresolvable on small effects | Wide marker baselines. Measure the noise floor at rest each session. Large-amplitude reversals. |
| Lab time scarce | Few OptiTrack sessions | Encoder-only work between sessions. The logger is tested against a fake NatNet stream. Each session runs a fixed script. |
| Playground 1.0.1 is days old (Nov 6), with a new `reaf` task API and our use of its private `_src` registry | A framework bug costs days | Pinned exactly. SO-101's pick-cube is the template. S3 and S4 trained the arm's envs on it, on the desktop CPU and on SCC GPUs. Fallback is 0.2.0 from `rss2025/uv.lock`, which changes only `src/simgap/sim/`. |
| Self-contact between link meshes | Spurious motion in sim | Collisions off (seen in the spike). Joint limits and the safe box keep the arm clear. |
| ASAP's code is humanoid IsaacGym/PyTorch, and its log-to-motion script was never released | Porting cost | Reimplement only the core (the `DeltaAction` env plus a frozen-Δ wrapper) in Playground. `docs/methods.md` has the details. |
| The MKS driver has no current command, which [3] relies on | Reality shaping only partly replicable | Moot since Dec 8: reality shaping is dropped (D11). |
| SCC queue waits | Slow iteration | Single-joint envs train on the desktop CPU. Small networks, short runs on SCC. |
| Driving the wrist and gripper on the real arm (D1 revised) | Twice the bus traffic. A new gripper driver. Mocap mounts for the wrist. | Could tier, after the DRIVEN joints. The single-joint protocols carry over unchanged. Until R5 is done, real runs hold the wrist still with its powered motors, and the gripper is left alone until R6. |
