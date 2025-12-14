# Repository Guidelines

## Project Structure & Module Organization
- `app.py`: Streamlit UI for paper summary, Q&A, and PDF-driven analysis.
- `run_demo.py`: Streamlit page that walks through the AlphaEvolve evolution demo.
- `alpha_evolve_demo.py`: Core evolutionary loop (generate/evaluate/mutate code with LLMs); keep changes here small and well-commented.
- `pdf_extractor.py`: Helpers for reading PDF content; extend here for any new parsing logic.
- `requirements.txt`: Runtime dependencies; update when adding libraries and pin versions.
- `.env`: Holds `OPENAI_API_KEY`; never commit real secrets. `.gitignore` already excludes it.

## Setup, Build, and Run
- Create env and install deps:  
  `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Launch main app: `streamlit run app.py`
- Launch evolution demo: `streamlit run run_demo.py`
- Regenerate lock context after dep changes: `pip freeze > requirements.txt` (only if fully tested).

## Coding Style & Naming Conventions
- Python, PEP 8, 4-space indents; lines ≤ 100 chars when practical.
- Functions/variables: `snake_case`; classes: `PascalCase`; constants: `UPPER_SNAKE_CASE`.
- Prefer type hints on public functions and data models.
- Keep Streamlit logic in small sections; move reusable logic to helper functions/modules.
- When editing prompts, keep them in triple-quoted strings and keep formatting stable for LLM reproducibility.
- Handle external calls defensively (check API keys present, catch exceptions, surface user-friendly errors).

## Testing Guidelines
- No automated suite yet; at minimum run `streamlit run app.py` and `streamlit run run_demo.py` to smoke-test UI flows after changes.
- If adding tests, place them under `tests/` with files named `test_<module>.py`; prefer `pytest` and mock LLM/network calls so runs are deterministic.
- Validate new data-parsing code with small sample PDFs and log concise repro steps in PRs.

## Commit & Pull Request Guidelines
- Commit messages: short, imperative summaries (e.g., `Add streamlit error guards`); limit to ~72 chars; group related changes per commit.
- PRs should include: purpose, key changes, manual test notes (commands run), and screenshots/gifs for UI updates.
- Reference issue IDs when applicable; call out any new dependencies or env vars.

## Security & Configuration Tips
- Store secrets only in `.env`; avoid printing or logging API keys or full prompts containing proprietary content.
- Use least-privilege defaults: validate file paths from users, and prefer cached data for repeated PDF reads to avoid unnecessary I/O.
- Before sharing output, ensure PDFs or generated files don’t include sensitive material.
