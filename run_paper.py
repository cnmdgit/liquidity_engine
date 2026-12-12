from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.paper_monitor import PaperMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CH-01 Liquidity Engine real-time paper monitor.")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--once", action="store_true", help="Run a single scan/update cycle and exit")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    monitor = PaperMonitor(cfg, base_dir=base_dir)
    if args.once:
        monitor.run_once()
    else:
        monitor.run_forever()


if __name__ == "__main__":
    main()
