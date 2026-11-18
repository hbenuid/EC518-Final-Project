"""Watch a trained policy on one of the arm's tasks, in Playground 1.0.1's viewer.

    uv run python -m simgap.sim.play --env=ArmJointTrack-shoulder_pitch --device=cpu --gfx= \
        --resume_path=runs/track_shoulder_pitch_s0/model_199.pt

--gfx= opens a native window; the default, --gfx=web, serves the viewer in the browser. --zero_actions plays the task
with no policy. Every flag of Playground's play script works (--nworld, --env_id, --env_overrides).
"""

from absl import app

from simgap.sim import train


def main() -> None:
    train.register()
    from mujoco_playground.rl.rsl_rl import play as playground_play  # defines the viewer's flags

    app.run(playground_play.main)


if __name__ == "__main__":
    main()
