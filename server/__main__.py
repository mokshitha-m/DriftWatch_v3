"""Run the service:  python -m server --port 8000   (data stored in ./data by default)."""

import argparse
import logging
import os

import uvicorn

from .api import create_app


def main():
    parser = argparse.ArgumentParser(description="DriftWatch monitoring service")
    parser.add_argument("--host", default=os.environ.get("DRIFTWATCH_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DRIFTWATCH_PORT", "8000")))
    parser.add_argument("--data-dir", default=os.environ.get("DRIFTWATCH_DATA_DIR", "data"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.host not in ("127.0.0.1", "localhost") and not os.environ.get("DRIFTWATCH_API_KEY"):
        print("WARNING: listening on a public interface without DRIFTWATCH_API_KEY set. "
              "Anyone who can reach this port can read and write monitors.")
    uvicorn.run(create_app(data_dir=args.data_dir), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
