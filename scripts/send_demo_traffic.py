"""
Create a demo monitor on a running DriftWatch service and stream drifting traffic into it.

    python -m server                                   # terminal 1
    python scripts/send_demo_traffic.py --batches 80   # terminal 2
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from client import DriftWatchClient  # noqa: E402
from demo_traffic import DemoTraffic, demo_config, run_demo  # noqa: E402
from stream_simulator import PATTERNS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default=os.environ.get("DRIFTWATCH_API_KEY"))
    ap.add_argument("--name", default="Churn model (demo)")
    ap.add_argument("--pattern", default="Gradual drift", choices=PATTERNS)
    ap.add_argument("--batches", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--interval", type=float, default=0.0, help="seconds between batches")
    ap.add_argument("--webhook", default=None, help="Slack-compatible webhook URL for alerts")
    args = ap.parse_args()

    client = DriftWatchClient(args.url, args.api_key)
    if not client.is_up():
        sys.exit(f"Service not reachable at {args.url}. Start it with: python -m server")

    traffic = DemoTraffic()
    cfg = demo_config(webhook_url=args.webhook)
    monitor = client.create_monitor(args.name, traffic.reference_frame(1000), cfg)
    print(f"Created monitor {monitor['id']} — open the dashboard 'Monitors' page to watch it.")

    def show(i, strength, result):
        stab = result["stability"]
        print(f"batch {i:3d}  drift {strength:4.0%}  stability "
              f"{'—' if stab is None else f'{stab:5.1f}'}  alerts +{len(result['new_alerts'])}")
        time.sleep(args.interval)

    run_demo(client, monitor["id"], traffic, args.pattern, args.batches, args.batch_size, on_step=show)


if __name__ == "__main__":
    main()
