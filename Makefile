.PHONY: install install-model install-dev run test lint format check clean

install:
	python -m pip install -r requirements.txt

install-model:
	python -m pip install -r requirements-model.txt

install-dev:
	python -m pip install -r requirements-dev.txt

run:
	python -m streamlit run app/main.py

test:
	python -m pytest

lint:
	python -m ruff check .

format:
	python -m ruff format .

check: lint test

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ htmlcov .coverage
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
