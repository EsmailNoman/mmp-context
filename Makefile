# Makefile for paper1-mmp-context
# Usage: make <target>

PYTHON    := python
PYTEST    := python -m pytest
PIP       := pip

.PHONY: help install test test-fast smoke lint clean data pipeline \
        baselines proposed evaluate tables figures report all

# ── Help ─────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "paper1-mmp-context — Available targets:"
	@echo ""
	@echo "  Setup:"
	@echo "    make install          Install package and dependencies"
	@echo "    make install-dev      Install with development tools"
	@echo ""
	@echo "  Testing:"
	@echo "    make test             Run full test suite (196 tests)"
	@echo "    make test-fast        Run tests skipping slow model tests"
	@echo "    make smoke            Run smoke test (infrastructure check)"
	@echo ""
	@echo "  Data:"
	@echo "    make data             Steps 1-4: validate, prepare, MMP, splits"
	@echo ""
	@echo "  Training:"
	@echo "    make baselines        Step 5: train all baseline models"
	@echo "    make proposed         Step 7: train CDTEP proposed model"
	@echo "    make ablations        Step 7 + ablations"
	@echo "    make ensemble         Step 7 + deep ensemble"
	@echo ""
	@echo "  Evaluation:"
	@echo "    make evaluate         Steps 9-14: evaluate, stats, tables, figures"
	@echo "    make report           Generate final report"
	@echo ""
	@echo "  Full pipeline:"
	@echo "    make pipeline         Run everything (smoke test size)"
	@echo "    make all              Full pipeline — all datasets, all seeds"
	@echo ""
	@echo "  Maintenance:"
	@echo "    make lint             Run ruff linter"
	@echo "    make clean            Remove generated outputs"
	@echo "    make clean-all        Remove outputs AND processed data"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: install
	$(PIP) install ruff pytest pytest-cov

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	$(PYTEST) tests/ -v

test-fast:
	$(PYTEST) tests/ -v -m "not slow" --ignore=tests/test_proposed.py

smoke:
	$(PYTHON) run_smoke_test.py

# ── Data pipeline ─────────────────────────────────────────────────────────────
data:
	$(PYTHON) scripts/01_validate_data.py
	$(PYTHON) scripts/02_prepare_dataset.py
	$(PYTHON) scripts/03_extract_mmps.py
	$(PYTHON) scripts/04_build_splits.py

# ── Training ──────────────────────────────────────────────────────────────────
baselines:
	$(PYTHON) scripts/05_train_baselines.py

ddl:
	$(PYTHON) scripts/06_train_ddl.py

proposed:
	$(PYTHON) scripts/07_train_proposed.py

ablations:
	$(PYTHON) scripts/07_train_proposed.py --ablations

ensemble:
	$(PYTHON) scripts/07_train_proposed.py --ensemble

llm:
	$(PYTHON) scripts/08_train_llm_variant.py

low-data:
	$(PYTHON) scripts/low_data_analysis.py

# ── Evaluation ────────────────────────────────────────────────────────────────
evaluate:
	$(PYTHON) scripts/09_evaluate.py
	$(PYTHON) scripts/11_run_ood.py
	$(PYTHON) scripts/12_statistical_analysis.py
	$(PYTHON) scripts/13_generate_tables.py
	$(PYTHON) scripts/14_generate_figures.py

tables:
	$(PYTHON) scripts/13_generate_tables.py

figures:
	$(PYTHON) scripts/14_generate_figures.py

report:
	$(PYTHON) scripts/generate_final_report.py

# ── Full pipeline ─────────────────────────────────────────────────────────────
pipeline:
	$(PYTHON) run_all.py --smoke-test

all:
	$(PYTHON) run_all.py

quick:
	$(PYTHON) run_all.py --quick

# ── Linting ───────────────────────────────────────────────────────────────────
lint:
	ruff check src/ scripts/ tests/

lint-fix:
	ruff check --fix src/ scripts/ tests/

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -rf outputs/checkpoints outputs/predictions
	rm -f outputs/tables/*.csv outputs/tables/*.tex outputs/tables/*.md
	rm -f outputs/figures/*.pdf outputs/figures/*.png
	rm -f outputs/reports/*.json
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

clean-all: clean
	rm -rf data/processed data/interim data/splits
	rm -f outputs/reports/data_validation.json

# ── Freeze reproducibility snapshot ──────────────────────────────────────────
freeze:
	$(PIP) freeze > requirements-frozen.txt
	@echo "Frozen requirements saved to requirements-frozen.txt"
