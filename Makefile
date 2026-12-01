.DEFAULT_GOAL := help
PYTHON ?= python
ALGO ?= ppo

.PHONY: help install train evaluate record demo plot pipeline tensorboard lint format test check
install: ## Install CPU dependencies
	$(PYTHON) -m pip install -r requirements.txt
train: ## Train ALGO=ppo or ALGO=dqn
	$(PYTHON) -m lab06.train --config configs/$(ALGO).yaml
evaluate: ## Evaluate on 20 held-out seeds
	$(PYTHON) -m lab06.evaluate --algo $(ALGO)
record: ## Record 5 complete episodes
	$(PYTHON) -m lab06.record --algo $(ALGO)
demo: ## Open real-time demo; ALGO=ppo|dqn|random
	$(PYTHON) -m lab06.demo --algo $(ALGO)
plot: ## Plot selected runs
	$(PYTHON) -m lab06.plot
pipeline: ## Run training, evaluation, plots and video
	$(PYTHON) -m lab06.pipeline
tensorboard: ## Inspect original event logs
	$(PYTHON) -m tensorboard.main --logdir runs
lint: ## Run Ruff
	$(PYTHON) -m ruff check .
format: ## Format sources
	$(PYTHON) -m ruff format .
test: ## Run short automated tests
	$(PYTHON) -m pytest
check: lint test
help: ## Show common commands (also work without make on Windows)
	@echo "make install | train ALGO=ppo | evaluate ALGO=dqn | plot | record | demo | pipeline | check"
