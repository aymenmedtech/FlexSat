import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_OUT_DIR = Path("docs/figures")
SCRIPTS_DIR = Path(__file__).resolve().parent


def _load_script(name: str) -> Any:
    script_path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_and_save(script_name: str, filenames: list[str], out_dir: Path, dpi: int) -> None:
    saved: list[Path] = []
    original_show = plt.show

    def _capture_show(*_args: Any, **_kwargs: Any) -> None:
        fignums = plt.get_fignums()
        if len(fignums) != len(filenames):
            raise RuntimeError(
                f"{script_name}.py created {len(fignums)} figure(s), expected {len(filenames)}."
            )
        for fignum, fname in zip(fignums, filenames):
            fig = plt.figure(fignum)
            out_path = out_dir / fname
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
            saved.append(out_path)
        plt.close("all")

    plt.show = _capture_show  # type: ignore[assignment]
    prev_argv = sys.argv[:]
    try:
        sys.argv = [f"{script_name}.py"]
        mod = _load_script(script_name)
        mod.main()
    finally:
        sys.argv = prev_argv
        plt.show = original_show
        plt.close("all")

    for p in saved:
        print(f"Saved {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 6 FlexSat blog figures.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("modal_demo", ["fig01_modal_verification.png"]),
        ("slew_demo", ["fig02_rigid_body_slew.png"]),
        ("flexible_demo", ["fig03_flexible_bode.png", "fig04_spillover_demo.png"]),
        ("controller_comparison", ["fig05_controller_comparison.png"]),
        ("hil_validation", ["fig06_hil_validation.png"]),
    ]

    for script_name, filenames in jobs:
        print(f"\n=== Running {script_name}.py ===")
        _run_and_save(script_name, filenames, out_dir, args.dpi)

    print(f"\nAll 6 FlexSat blog figures written to: {out_dir}")


if __name__ == "__main__":
    main()
