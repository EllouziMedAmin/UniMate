PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UV ?= uv

.PHONY: help setup lint test verify-slas verify-contracts verify-phase1 verify-phase3 ci cli cli-live clean

help:
	@echo "UniMate targets:"
	@echo "  make setup            Create .venv and install locked requirements.txt via uv"
	@echo "  make lint             Run ruff lint checks across the repository"
	@echo "  make test             Run automated pytest unit/integration tests"
	@echo "  make verify-slas      Run SPEC-01 Ticket 02 SLA & contract verification script"
	@echo "  make verify-contracts Run FallbackChatModel & EventBus CLI contract smoke check"
	@echo "  make verify-phase1    Run Phase 1 core + Qt offscreen baseline verification"
	@echo "  make verify-phase3    Run Phase 3 Moodle mock integration verification"
	@echo "  make ci               Run the full CI check suite (mirrors .github/workflows/ci.yml)"
	@echo "  make cli              Run offline multi-turn LangGraph Supervisor CLI smoke"
	@echo "  make cli-live         Launch interactive live Supervisor REPL (.env)"
	@echo "  make clean            Remove Python & pytest cache directories"

setup:
	$(UV) venv .venv
	$(UV) pip install --link-mode=copy --python $(PYTHON) -r requirements.txt

lint:
	$(RUFF) check .

test:
	$(PYTEST) -v

verify-slas:
	$(PYTHON) scripts/verify_spec01_slas.py
	$(PYTHON) scripts/verify_assignment_policy_critic_slas.py
	$(PYTHON) scripts/verify_hitl_runtime_slas.py
	$(PYTHON) scripts/verify_spec01_integration_smoke.py

verify-contracts:
	$(PYTHON) tests/verify_llm_adapter_contracts.py

verify-phase1:
	QT_QPA_PLATFORM=offscreen $(PYTHON) tests/verify_phase1.py

verify-phase3:
	QT_QPA_PLATFORM=offscreen $(PYTHON) tests/verify_phase3_moodle.py

ci: lint test verify-slas verify-contracts verify-phase1 verify-phase3

cli:
	$(PYTHON) scripts/run_supervisor_cli.py --prompts "List my DS201 deadlines" "Save note on SVD for DS201" --thread-id make_cli

cli-live:
	$(PYTHON) scripts/run_supervisor_cli.py --live --interactive --thread-id live_repl

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache
