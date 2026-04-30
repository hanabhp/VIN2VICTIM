# VIN2VICTIM reproduction Makefile.
#
# Quick start for reviewers:
#   make install      one-time, installs the package and dev tools
#   make download     fetches the three public GPS datasets (~5 GB)
#   make reproduce    runs the full pipeline and writes Tables 1-2, Figures 3-4
#   make test         runs the unit test suite (no datasets required)
#
# Everything writes under results/. Raw data lives under data/.

PYTHON  ?= python3
PIP     ?= $(PYTHON) -m pip
PYTEST  ?= $(PYTHON) -m pytest

.PHONY: help install install-dev download reproduce tables figures \
        test test-fast lint format clean clean-results clean-all

help:
	@echo "VIN2VICTIM reproduction targets"
	@echo ""
	@echo "  install       install package in editable mode"
	@echo "  install-dev   install with dev dependencies (pytest, ruff, etc.)"
	@echo "  download      fetch T-Drive, GeoLife, Porto into data/"
	@echo "  reproduce     run the full pipeline, write tables and figures"
	@echo "  tables        regenerate Tables 1 and 2 only"
	@echo "  figures       regenerate Figures 3 and 4 only"
	@echo "  test          run all unit tests"
	@echo "  test-fast     run unit tests, skip slow ones"
	@echo "  lint          run ruff linter"
	@echo "  format        run black formatter"
	@echo "  clean         remove build artifacts"
	@echo "  clean-results remove tables, figures, logs"
	@echo "  clean-all     clean + remove downloaded datasets"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev,osm]"

download:
	$(PYTHON) scripts/01_download_data.py

reproduce: download
	$(PYTHON) scripts/02_run_pipeline.py
	$(PYTHON) scripts/03_make_tables.py
	$(PYTHON) scripts/04_make_figures.py
	@echo ""
	@echo "Reproduction complete. See:"
	@echo "  results/tables/   table_1_amplifiers.tex, table_2_results.tex"
	@echo "  results/figures/  figure_3_unicity.png, figure_4_broker.png"
	@echo "  results/logs/     run.log"

tables:
	$(PYTHON) scripts/03_make_tables.py

figures:
	$(PYTHON) scripts/04_make_figures.py

test:
	$(PYTEST)

test-fast:
	$(PYTEST) -m "not slow and not needs_data"

lint:
	$(PYTHON) -m ruff check src tests scripts

format:
	$(PYTHON) -m black src tests scripts

clean:
	rm -rf build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache

clean-results:
	rm -rf results/tables/* results/figures/* results/logs/*

clean-all: clean clean-results
	rm -rf data/tdrive data/geolife data/porto data/cache
