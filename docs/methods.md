# Methods

What this project implements of each method, how it departs from the papers, and why. The papers:
- [1] Zakka et al., MuJoCo Playground, RSS 2025
- [2] He et al., ASAP, RSS 2025, [arXiv 2502.01143](https://arxiv.org/abs/2502.01143), code at
  [LeCAR-Lab/ASAP](https://github.com/LeCAR-Lab/ASAP)
- [3] Yamamori et al., Actuator Reality Shaping, [arXiv 2607.02205](https://arxiv.org/abs/2607.02205), with a
  [project page](https://syamamori.github.io/ActuatorRealityShaping.github.io/) and **no code released**
- [4] Peng et al., dynamics randomization, ICRA 2018

The notes below on [2] and [3] come from reading the full papers and ASAP's source at commit `df5320c`. Items marked
*[ours]* are this project's choices, not the papers'.

## The simulated joint (shared by every method)

Every method is measured against one definition of "the simulated joint". It is [3]'s reference model (Eq. 1), a
position servo, fed through the same command ramp the real driver applies:

    I·θ̈ = Kp·(r − θ) + D·(ṙ − θ̇) + f_j,    r = Ramp(θ̄)

Here θ̄ is the policy's position target, r the ramped target and f_j the load from the links. In MuJoCo the servo is a
`position` actuator (`kp` = Kp, `kv` = D), plus the joint's `armature` and the links' inertia (`docs/sim.md`).

- **Gains.** [3]'s servo used Kp = 30 N·m/rad, D = 3.46 and I = 0.1 kg·m², so ω_n ≈ 17 rad/s and ζ ≈ 1. **That is
  too soft for this arm.** Static droop is τ_gravity / Kp, about 10° at the shoulder (measured in the setup spike), and
  a closed-loop stepper holds position. *[ours]* Kp is chosen per joint from a droop budget (≤ 0.5°) over the region
  where the full arm can hold itself, and D for critical damping at the largest inertia there (S2: Kp 300/700/300,
  D 13.0/22.7/7.0). The `all` variant's wrist and gripper follow the same rule over the wrist's range: Kp 30/30/2
  for forearm_roll, wrist_pitch and wrist_roll, and 100 N/m for the jaw, whose load cancels through the mimic, so its
  Kp only sets a bandwidth like the others'. E0 revisits all of them. The joint torque cap (`actfrcrange`) is set
  explicitly from the capacity estimate.
- **The ramp.** *[ours]* In position mode (0xF5) the real driver runs a trapezoidal move to each target at the speed
  and `acc` sent with it. The dashboard's saved speed and ramp set both (since Dec 7; until then 60 °/s and 200 °/s²
  from `configs/limits.toml`): every 0xF5 carries them, and the sim's `Ramp` applies the same profile
  (`docs/sim.md`). The ramp is a
  known, chosen part of the command on both sides, so it is modelled, not left in the gap. Without it, S1's servo took
  each target as a jump, saturated its torque cap and overshot by up to 2× the move. Two joints differ on the real
  side:
  - The gripper's MG996R has no ramp of its own, so the host ramps its PWM target under the `[gripper]` caps
    (20 mm/s, 200 mm/s²).
  - wrist_roll's driver cannot ramp below 235.29 °/s², so its acceleration cap is 235.3 °/s², on both sides
    (`docs/sim.md`).
- **Velocity feedforward.** *[ours]* The damping acts on the tracking error's rate, D·(ṙ − θ̇), where [3]'s Eq. 1 has
  −D·θ̇. Otherwise a joint at 60 °/s trails its ramp by D·ṙ/Kp, 1.4–2.1°, which the real stiff loop does not.

What stays in the gap, for the methods to close: the driver's own loop (stiff, its gains not writable, issue #41)
against this servo, how load changes the response, backlash and compliance after the encoder, friction, and timing.

The policy runs at **50 Hz**, as in [2]. [3] does not state its policy rate. Physics runs at 500 Hz, and the ramp
advances every physics step.

## M0: nominal

The policy is trained in the nominal sim and deployed as-is. Each target is sent as a 0xF5 absolute move, with the
session caps as its speed and `acc`, so the driver ramps to it as the sim's `Ramp` does.

## M1: domain randomization [4]

Randomized per episode. These are the starting ranges, centred on the CAD and nominal-actuator values, and each is
tuned by the S5 sim-to-sim check (`docs/project-log.md`):

| parameter | range |
|---|---|
| link masses | ×[0.8, 1.2] |
| link CoM | ±5 mm |
| actuator `kp`, `kv` | ×[0.7, 1.3] |
| joint `armature` | ×[0.5, 2.0] |
| joint `damping` | [0, 0.5] N·m·s/rad |
| joint `frictionloss` | [0, 0.3] N·m |
| action delay | 0–2 policy steps (0–40 ms) |
| target deadband (backlash proxy) | 0–0.5° |
| observation noise on θ | σ = 0.05° |

The absolute ranges (`damping`, `frictionloss`) are sized for the three DRIVEN joints, whose caps are 3.2–6.8 N·m.
They do not carry over to the `all` variant's wrist and gripper. wrist_roll's whole cap is 0.29 N·m, so 0.3 N·m of
friction would stall it. *[ours]* For those joints, the two ranges are scaled by the joint's cap over base_yaw's:
× 0.51 for forearm_roll and wrist_pitch, × 0.09 for wrist_roll. `tasks._randomization` does this for every task
that drives the wrist, `ArmReachPose` the first. The jaw, in newtons, gets none until E0 on the gripper.

Backlash has no native MuJoCo model. The deadband on the target is a crude proxy, and it is noted as a limitation.
Playground 1.0.1 expresses these as declarative randomization terms plus its control-delay processor
(`docs/sim.md`). `mujoco.sysid`, fitted on E1 training trials, centres the ranges where the CAD values turn out to be
off.

## M2 / M3: ASAP delta action model [2]

**Only M3, fitted on OptiTrack angles, is built (Dec 8, `docs/project-log.md` D11).** M2, the same model fitted on encoder angles,
was dropped: the encoders follow the sim closely: in the Dec 7 every-joint hops they stayed within about 1–2° of the simulated joint on every joint (RMS 0.85–1.85°), while OptiTrack read the shoulder about 5.4° and the elbow about 6.3° off, a gap the encoders cannot see. Fitted on the encoders, Δ would have almost nothing to correct. The text below keeps both
where they share a design.

**What [2] does.**
- The delta action model is a policy, Δa_t = π_Δ(s_t, a_t). The simulator steps with `a_real_t + Δa_t`, where
  `a_real` is the action recorded on the robot.
- Each episode resets to a recorded real state, replays the recorded actions, and rewards the sim for staying on the
  recorded real trajectory, with an action-norm penalty. It is trained with **PPO**: actor-critic MLP [512, 256, 128],
  ELU, lr 1e-3. Horizon about 1 s; their ablation found 1.0 s best closed-loop.
- π_Δ is then frozen. The pretrained task policy is fine-tuned in `f_sim(s, a + π_Δ(s, a))` with its original reward,
  then deployed **without** Δ.
- On the real G1 only the 4 ankle DoFs were corrected, from **100 motion clips**. The paper says the full 23-DoF model
  would need over 400.

**What is implemented here** (Dec 9; the design choices are ours, Dec 8–9).
- ASAP's code is PyTorch/IsaacGym humanoid infrastructure (HumanoidVerse). Its MuJoCo backend is referenced in config
  but missing from the repo, and the script that turns real logs into its motion files was never released (issues #68,
  #90, #104). Porting it would cost more than rewriting the small core. *[ours]* So the core is reimplemented in
  Playground, trained by RSL-RL's PPO through Playground 1.0.1's trainer (PyTorch, like ASAP's own code):
  1. **The clips** (`simgap.methods.delta_data`): the DR policy's 30 training runs of Lab 1 (`data/2026-12-08_e2`, two
     rounds of 15 runs of 5 targets: 150 target clips, 35 min). a_real is what the boards were told, replayed through
     the sim's ramp (`simgap.record.replay`): the servo's target every physics step. θ_real is OptiTrack's angle
     (`simgap.mocap.angles`), on the encoders' clock (`docs/mocap.md`, "Timing"), read every 10 ms; θ and θ̇ are a
     local quadratic fit over 90 ms (Savitzky–Golay). Gaps up to 50 ms are bridged. Motive's misreads are not valid:
     a pair of bodies more than 5° off its two axes, or a joint more than 10° from where OptiTrack usually puts it
     against its encoder in that run (Motive fitted the forearm 17° off in roll for 8 s at the end of train-1, at
     0.8 mm tracking error).
  2. **`ArmDeltaAction`** (`simgap.methods.delta`): each episode resets to a recorded (θ_real, θ̇_real) at a random
     moment, then replays a_real + Δ for **1 s**, Δ held over each 20 ms step and scaled to ±0.2 rad (11.5°). Reward:
     closeness to θ_real (Gaussian kernels at 8°, 3° and 1°, averaged over the joints OptiTrack saw) and to θ̇_real
     (10 °/s, weight 0.5), minus **ASAP's code's** action-norm penalty, −0.1·(exp‖a‖ − 1), and *[ours]* −0.1·‖Δa‖²
     against a jittery Δ. The actor-critic is [2]'s: MLP 512-256-128, ELU, lr 1e-3. π_Δ sees the corrected joints'
     θ, θ̇, a_real at the step's start, and its last action.
  3. **`ArmReachPoseDash10-DR-Delta`** (`simgap.methods.finetune`), for P7: the DR task with the frozen Δ (π_Δ's mean)
     between the driver's ramp and the servo, recomputed every 20 ms as in the DeltaAction env, at the same scale.
     PPO resumes from the DR policy. The policy is deployed without Δ.
- **Where Δ goes: after the driver's ramp** (our call, Dec 8). [2] adds Δ to the PD target; here the PD target
  is the ramp's output, so Δ is added there, not to the policy's speed action, which the dead zone and the ramp would
  filter.
- **The policy observes the encoders, in sim too** (our call, Dec 8). *[ours]* In fine-tuning, the policy sees
  each joint's angle minus its Δ, and the tip error from those angles, as the live loop works them out on the arm from
  the encoders. [2] needs no such step: its joint encoders are its real state. Here the real state is OptiTrack's, and
  the shoulder and elbow sit about 5.5° from their encoders in the clips: a policy that observed the sim's own angles
  would stop where the encoders say the target is, and keep that gap.
- **Five joints, not six** (our call, Dec 9). wrist_roll's drive slipped in Lab 1: in DR train-1 to train-5 of
  round 1 OptiTrack saw the gripper turn 63–96 % of the encoder's motion, and from train-6 of round 1 to the end of the
  session, not at all, while the encoder turned 30–134° a run (`docs/project-log.md`). Δ leaves wrist_roll alone and does not see
  it; in the DeltaAction env it is held at its target from the episode's start. It cannot move the tip's position,
  which lies on its axis, only the roll of its orientation.
- **M2 vs M3 is only the recorded state.** The same rollouts and the same actions are used, with
  `θ_real = q_enc` for M2 and `θ_real = q_mocap` for M3 (`docs/experiments.md`). This is H3. [2] warns that Δ can
  correct only what the recorded state shows, which is exactly the encoder version's limitation, and why M2 was dropped
  (above).
- The arm is fixed-base, so [2]'s motion-capture requirement for the base state goes away. Motion capture is used here
  as ground truth for the joints instead.
- **The gap Δ starts from** (Dec 9, the 30 training runs): OptiTrack minus encoder, mean, URDF degrees: base_yaw +0.3,
  shoulder +5.6, elbow +5.4, forearm_roll +0.4, wrist_pitch +0.4. In the DeltaAction env with Δ = 0, the sim is a mean
  2.9° from OptiTrack over the 1 s episodes: shoulder 5.4°, elbow 5.3°, forearm_roll 1.7°, wrist_pitch 1.2°,
  base_yaw 0.8°.

**Pitfalls in [2]'s code, avoided.**
- In open-loop training Δ is scaled by the action scale (0.25), but during fine-tuning it is added unscaled. Here one
  scale, `delta.DELTA_SCALE`, serves both.
- The action-norm penalty differs between paper and code: the paper has `exp(−‖a‖) − 1` at −0.2, which as printed pays
  for larger actions, the code `exp(‖a‖) − 1` at −0.1. Here: the code's.

**Fallback if PPO on Δ is unstable or the data too thin.** [3] reimplemented ASAP as a one-step fit,
min E‖f_sim(s, π(s) + π_Δ(s)) − s′_real‖² with H = 1 ([3] Eq. 8, App. H). It reports that ASAP's residual "output
larger actions… destabilizing training" and did little better than the factory controller on its real arm. *[ours]*
With position actuators the one-step problem is small enough to solve without gradients through the simulator:
1. For each recorded step, a 1-D search per joint (CPU MuJoCo, `mj_step` from the recorded state) finds the Δ that
   puts the sim's next θ on the real one.
2. A small MLP regresses those labels on (s, a).

If used, report it as the variant.

**Data budget.** [2] used 100 clips for 4 DoF. Lab 1 gives 150 target clips (35 min) for 5 joints.

**Two fine-tunes** (P7, Dec 9). *[ours]* The frozen Δ fine-tunes both baselines: DR + Δ
(`ArmReachPoseDash10-DR-Delta`, from M1's policy) is M3 as planned; nominal + Δ (`ArmReachPoseDash10-Delta`, from
M0's) is the same fine-tuning without DR, added to see what Δ does on its own. Both ran on the arm in Lab 2 (results:
`docs/experiments.md` E2).

## M4: actuator reality shaping [3]

**Dropped Dec 8, for time** (`docs/project-log.md` D11). Its identification also needed speed-mode steps at acc 0, which the
dashboard-ramp rule (D10) rules out. What follows is the design as it stood, kept for the report's discussion.

**What [3] does.**
- A two-degree-of-freedom controller per joint: `u = (F/P̂)·r + K·e`, with `e = F·r − y` (Eq. 4). F is the
  **reference model**, the sim joint's response above. P̂ is a nominal model of the real actuator. K is a PID.
- It runs as a cascade at 500 Hz in the driver:
  - an outer position loop (F1 = Kp/(I s² + D s + Kp), P̂1 = F2/s), which outputs a velocity goal
  - an inner velocity loop (F2 = α/(s+α), P̂2 = 1/(J s + d)), which outputs **motor current**
  - a disturbance observer that subtracts the estimated load torque
- Per joint, only the torque constant, J and d are identified, by a coarse fit. Nothing is learned.
- Single-joint test: a goal sinusoid of **20° amplitude and 2.5 s period, for 20 s, 5 runs**. This project's is 10°
  and 6 s, since [3]'s needs more acceleration than the dashboard's ramps give (`docs/experiments.md`). The tracking target is
  the reference model's output F·r, not the goal itself. The metrics are mean ± std of |Δθ| and |Δθ̇| against that
  target. [3] has **no step experiment**; the steps in `docs/experiments.md` are this project's.
- [3]'s results on a 99:1 cycloidal servo:

  | controller | \|Δθ\| (rad) | \|Δθ̇\| (rad/s) |
  |---|---|---|
  | factory cascade | 4.9e-2 | 3.6 |
  | PD | 3.3e-2 | 0.17 |
  | 2-DoF | 2.6e-3 | 1.3e-2 |
  | 2-DoF + disturbance observer | 1.8e-3 | 3.2e-2 |

**The obstacle here.** The MKS SERVO42D accepts no current or torque setpoint. Its commands are:
- 0xF5 absolute move (target and speed can be updated mid-move on firmware ≥ V1.0.5)
- 0xF6 speed mode (signed RPM; acc = 0 means no ramp)
- 0x83 working current, which is a limit, not a setpoint

**Adaptation** *[ours]*:
- **(a) Primary.** The host runs [3]'s outer loop and uses 0xF6 speed mode as the inner loop:
  `ω_cmd = θ̇_ref + θ̈_ref/α + PID(θ_ref − θ)`, where `θ_ref = F1·r` is integrated on the host. α, the speed loop's
  bandwidth, is **identified** from 0xF6 step responses rather than designed. Use acc = 0 or high, so the driver's
  ramp is not an extra unmodelled filter. θ comes from the 0x31 encoder, and θ̇ from differencing it: an open
  firmware issue (#42) says the 0x32 speed read updates only about once a second. Another open issue (#33) reports
  that speed mode builds up "position debt" under load. Check for it in the E0 step responses, because it would show
  up as drift in (a).
- **(b) Fallback.** Feedforward only: stream `θ_ref(t)` as 0xF5 targets and leave the feedback to the driver's own
  loop. Use this if the CAN loop rate measured in E0 is too low for (a).

**What is lost, and reported as limitations:**
- the disturbance observer and torque-level shaping, which in [3]'s reaching task cut error by about another half
- the identification as [3] does it, since nothing can be fitted without current commands
- the 500 Hz loop rate. A rough budget for 3 motors with auto-reported state is a few hundred Hz at best, so measure it
  in E0
- [3]'s argument that a high reduction makes each joint independent with a constant inertia, which was made at 99:1
  and 502:1. It is weaker at 6:1, 21:1 and 22.5:1.

**A predicted interaction with H1.** Shaping fed by the **encoders** can make the motor side follow the reference model,
but it cannot see backlash or belt stretch after the encoder. If H1 holds, encoder-fed shaping will close the
`e_motor` part of the gap and leave `e_drive`. That is a finding to report, not a failure.
