# Contributing

pixel-patrol should stay readable by someone who knows Python and a little remote sensing,
without help from tools. CI enforces the rules below; run the same checks locally:

```bash
pip install -e ".[dev,ml,web]"
pre-commit install        # runs the checks before every commit
ruff check .              # style, naming, imports, docstrings, annotations
ruff format .             # layout
mypy                      # types
pytest                    # tests (pytest -m e2e for the browser tests)
```

## Standards

| Standard | What it means here | Checked by |
|---|---|---|
| [PEP 8](https://peps.python.org/pep-0008/) | Layout, naming, import order. Lines up to 99 characters | `ruff check` (E, W, N, I), `ruff format` |
| [PEP 257](https://peps.python.org/pep-0257/) | Every public module, class and function has a docstring: a one-line summary, then details ([Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) sections such as `Args:`, `Returns:`, `Raises:`, `Attributes:`) | `ruff check` (D) |
| [PEP 484](https://peps.python.org/pep-0484/) | Every function has type hints; the code type-checks | `ruff check` (ANN), `mypy` |
| [PEP 20](https://peps.python.org/pep-0020/) | Simple and explicit: small functions, clear names, no magic | `ruff check` (C90: complexity ≤ 10, SIM, B), review |

Conventions beyond the linters:

- **Names say what things are.** `month_changes`, not `sar`; `threshold_db`, not `t`. Short
  names only for indices and in tiny scopes.
- **Data is typed.** Use dataclasses for results and parameters rather than dicts with string
  keys. Convert to dicts only at the edges (`to_dict()` for `result.json`).
- **Thresholds have a name and a reason.** Every number that tunes the analysis lives in a
  parameter dataclass, with a docstring that explains it.
- **No hidden state.** Pass what a function needs; avoid globals and mutable defaults.
- **`noqa` and `type: ignore` need a reason** in the same comment.
- **Tests run offline.** Use the synthetic stacks in `tests/synthetic.py` and the fake Sentinel
  client in `tests/test_pipeline.py`. Nothing in `pytest` may call openEO.

## Where to change what

- A new analysis step: `src/pixel_patrol/analysis/`. A new run type: add a request dataclass
  and a `run_*` function to `pipeline.py`, then a flag value in `cli.py`.
- A new change detector: implement the `ChangeDetector` protocol
  (`analysis/change.py`) and return it from `load_detector`. See
  [docs/machine-learning.md](docs/machine-learning.md).
- Report figures and text: `src/pixel_patrol/report/`.
