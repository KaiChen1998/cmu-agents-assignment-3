# Repository Guidelines

## Project Structure

- `scottyrl/` contains the Python package. Start with `types.py` for shared data structures, `rollout.py` for episode execution, and `train/` for trainer logic. `agents/`, `envs/`, and `chat_templates/` contain the agent, environments, and Jinja prompt template.
- `configs/` holds experiment YAML files and the required-run manifest. `data/` contains the fixed task splits and TextCraft recipe book. `assets/` contains the project logo.
- `tests/` holds the public suite. `scripts/` provides training, evaluation, export, and submission commands. `skyrl_tinker_modal/` contains backend deployment scripts and setup instructions.

## Build, Test, and Development Commands

Run these from the repository root using Python 3.12.

- `uv sync --python 3.12` installs the locked dependencies. `uv build` builds the source distribution and wheel.
- `uv run pytest` runs the public suite locally without a GPU or backend.
- `uv run python scripts/train_sync.py --config configs/p2b_number_search_grpo.yaml` runs synchronous GRPO. For asynchronous GRPO, use `scripts/train_async.py` with `configs/p3_number_search_async.yaml`. Set `TINKER_BASE_URL` to your deployed SkyRL endpoint before training.
- `uv run python scripts/package_submission.py` validates the required artifacts and builds `submission.zip`.

## Coding Style and Assignment Scope

Use four-space Python indentation, `snake_case` for modules and functions, `PascalCase` for classes, and type annotations consistent with nearby code. Use two-space indentation in YAML. Edit the `TODO(student)` implementations listed in [ASSIGNMENT.md](ASSIGNMENT.md), preserve their signatures, and prefix private helpers with `_`. Keep the shipped datasets and required run names intact.

## Testing Guidelines

Use pytest with `test_*.py` files and `test_*` functions. Reuse `MockPolicy` and fake training sessions for offline tests. Isolate trainer concurrency checks with `uv run pytest tests/test_contracts.py -k async`. Expect unfinished stubs to raise `NotImplementedError`. Get the full public suite passing before launching training and check edge cases against the stub docstrings for hidden grading.

## Commits and Pull Requests

Use short, descriptive subjects. Follow the history’s `fix:` example for bug fixes. In a pull request, summarize the behavior change, list the checks you ran, and link the issue when one exists. For course submission, place `report.pdf` and `AI_USAGE.md` at the repository root before packaging.
