"""zima/rtc: time Policy.infer and Policy.infer_batch against batch size on this GPU.

    uv run python scripts/zima_batch_benchmark.py --config pi05_droid_finetune_rtc --dir <step folder> \
        --sizes 1 2 4 8 16 --reps 5

DROID-shaped requests (two 224x224 views, joints, gripper, prompt), each with an action prefix (delay
--delay, the rest of a chunk past --steps-between) when the policy announces `rtc`. Prints one JSON line
per batch size: median and min wall time per call, per chunk, and the first (compiling) call.
"""

import argparse
import json
import statistics
import time

import numpy as np

from openpi.policies import policy_config
from openpi.training import config as _config


def request(rng, rtc, delay, steps_between, prompt):
    obs = {
        "observation/exterior_image_1_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/joint_position": rng.normal(size=7).astype(np.float32) * 0.3,
        "observation/gripper_position": rng.uniform(size=1).astype(np.float32),
        "prompt": prompt,
    }
    if rtc is not None:
        horizon, width = rtc["action_horizon"], rtc["action_dim"]
        length = horizon - steps_between
        actions = np.zeros((horizon, width), np.float32)
        actions[:length] = rng.uniform(-0.3, 0.3, (length, width))
        obs["action_prefix"] = {"actions": actions, "delay": min(delay, length), "prefix_length": length}
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--delay", type=int, default=4)
    parser.add_argument("--steps-between", type=int, default=8)
    parser.add_argument("--prompt", default="put the orange cube in the blue bowl")
    args = parser.parse_args()
    policy = policy_config.create_trained_policy(_config.get_config(args.config), args.dir, rtc=True)
    rtc = policy.rtc
    print(json.dumps({"rtc": rtc}), flush=True)
    rng = np.random.default_rng(0)

    def timed(fn):
        t = time.monotonic()
        fn()
        return time.monotonic() - t

    one = request(rng, rtc, args.delay, args.steps_between, args.prompt)
    first = timed(lambda: policy.infer(one))
    times = [timed(lambda: policy.infer(one)) for _ in range(args.reps)]
    print(json.dumps({"path": "infer", "batch": 1, "first_s": round(first, 2),
                      "median_ms": round(1000 * statistics.median(times), 1), "min_ms": round(1000 * min(times), 1)}),
          flush=True)
    for n in args.sizes:
        batch = [request(rng, rtc, args.delay, args.steps_between, args.prompt) for _ in range(n)]
        first = timed(lambda: policy.infer_batch(batch))
        times = [timed(lambda: policy.infer_batch(batch)) for _ in range(args.reps)]
        med = statistics.median(times)
        print(json.dumps({"path": "infer_batch", "batch": n, "first_s": round(first, 2),
                          "median_ms": round(1000 * med, 1), "min_ms": round(1000 * min(times), 1),
                          "per_chunk_ms": round(1000 * med / n, 1), "chunks_per_s": round(n / med, 2)}), flush=True)


if __name__ == "__main__":
    main()
