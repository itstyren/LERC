from pathlib import Path


def ensure_run_root(base_dir: Path) -> Path:
    """Create the shared run root if needed and return it."""
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _sanitize_stem(stem: str | None, default: str) -> str:
    value = (stem or default).strip() or default
    return "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in value
    )


def _allocate_unique_run_dir(base_dir: Path, run_stem: str) -> Path:
    base_dir = ensure_run_root(base_dir)
    suffix = 0

    while True:
        candidate_name = run_stem if suffix == 0 else f"{run_stem}_{suffix:02d}"
        candidate = base_dir / candidate_name
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


def allocate_named_run_dir(base_dir: Path, exp_name: str | None, seed: int) -> Path:
    safe_exp = _sanitize_stem(exp_name, "exp")
    return _allocate_unique_run_dir(base_dir, f"{safe_exp}_seed{seed}")


def allocate_timestamped_run_dir(base_dir: Path, stem: str | None) -> Path:
    safe_stem = _sanitize_stem(stem, "run")
    return _allocate_unique_run_dir(base_dir, safe_stem)
