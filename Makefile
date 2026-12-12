# Age of Confidence. Run "make help" for the list of commands.
PYTHON ?= python

.PHONY: help install test lint check scripts schema clean

help:
	@echo "make install   install the package with the tools for tests"
	@echo "make check     style check, then tests"
	@echo "make test      tests only"
	@echo "make lint      style check only"
	@echo "make scripts   build the workstation scripts of artery-ext/scripts"
	@echo "make schema    write docs/observations_schema.md"
	@echo "make clean     remove caches"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

check: lint test

scripts:
	$(PYTHON) artery-ext/tools/build_scripts.py

schema:
	$(PYTHON) -m aoc.io.schema > docs/observations_schema.md

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
