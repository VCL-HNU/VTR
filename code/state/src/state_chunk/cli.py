import argparse
from pathlib import Path

import numpy as np

from .calibration import calibrate_actions, calibrate_speeds
from .decoder import CartesianDecoder
from .diagnostics import JsonlLogger, plot_trace
from .scheduler import Scheduler, SchedulerConfig


def main():
    parser = argparse.ArgumentParser(description="Offline calibration and synthetic scheduler diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)
    calibration = sub.add_parser("calibrate", help="Each .npy file is one full demonstration [T,D]")
    calibration.add_argument("episodes", nargs="+")
    calibration.add_argument("--representation", choices=["delta", "absolute", "velocity"], required=True)
    calibration.add_argument("--dt", type=float, default=1.0)
    calibration.add_argument(
        "--initial-positions", help=".npy [num_episodes,3], required for absolute targets"
    )
    calibration.add_argument("--output", required=True)
    demo = sub.add_parser("demo", help="Synthetic data only, no weights or robot")
    demo.add_argument("--horizon", type=int, default=50)
    demo.add_argument("--output-dir", default="artifacts")
    plot = sub.add_parser("plot")
    plot.add_argument("log")
    plot.add_argument("output")
    plot.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    if args.command == "calibrate":
        decoder = CartesianDecoder(args.representation, dt=args.dt)
        episodes = [np.load(path, allow_pickle=False) for path in args.episodes]
        anchors = np.load(args.initial_positions, allow_pickle=False) if args.initial_positions else None
        result = calibrate_actions(
            episodes, decoder, initial_positions=anchors, source="; ".join(args.episodes)
        )
        result.save(args.output)
        print(f"Saved {args.output}: v_ref={result.v_ref:.6g}, sigma_d={result.sigma_d:.6g}")
    elif args.command == "plot":
        plot_trace(args.log, args.output, episode=args.episode)
        print(args.output)
    else:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7)
        calibration = calibrate_speeds(
            [np.maximum(0, 1 + rng.normal(0, 0.015, 1000))],
            decoder_signature=CartesianDecoder().signature(),
            source="SYNTHETIC DEMO ONLY",
        )
        calibration.save(output / "synthetic_calibration.json")
        speeds = np.concatenate(
            [
                np.ones(70),
                np.linspace(1, 0.08, 35),
                np.full(65, 0.08),
                np.linspace(0.08, 1.2, 40),
                np.full(70, 1.2),
            ]
        )
        log = output / "trace.jsonl"
        # Avoid mixing multiple demo runs into one episode.
        if log.exists():
            raise FileExistsError(f"{log} exists; choose a new --output-dir.")
        with JsonlLogger(log) as logger:
            scheduler = Scheduler(
                calibration, config=SchedulerConfig(native_horizon=args.horizon), logger=logger
            )
            logger.metadata(scheduler)
            cursor = 0
            while cursor < len(speeds):
                values = speeds[cursor : cursor + args.horizon]
                actions = np.zeros((len(values), 7))
                actions[:, 0] = values
                decision = scheduler.select_horizon(actions)
                scheduler.commit(actions[: decision.horizon], decision)
                print(
                    f"step={cursor:3} mode={scheduler.state.mode:6} h={decision.horizon:2} "
                    f"event={decision.event} reason={decision.replan_reason}"
                )
                cursor += decision.horizon
        plot_trace(log, output / "trace.png")
        print(f"Saved synthetic calibration, trace.jsonl and trace.png in {output}")


if __name__ == "__main__":
    main()
