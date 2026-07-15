# Development Rules

These rules apply to the entire repository.

- Use Python 3.11-compatible code.
- Use `pathlib` instead of hard-coded path strings.
- Use type hints and docstrings.
- Use logging instead of unnecessary print statements.
- Use `random_state=42` wherever relevant.
- Prevent data leakage.
- Training and inference must share the same preprocessing pipeline.
- Save trained pipelines using `joblib`.
- Do not modify anything inside `data/raw`.
- Generated datasets and trained models should not be committed to Git.
- Keep modules small and understandable for a college placement project.
- Run appropriate checks after making changes.

## Working conventions

- Keep configuration values, filesystem paths, and random seeds centralized in `src/fake_news_detector/config.py`.
- Fit learned preprocessing steps only on training data and keep them inside the saved scikit-learn pipeline.
- Add or update focused tests when behavior changes.
- Run tests, static checks, and Python compilation checks appropriate to the edited files before finishing work.
