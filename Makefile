# Journal: domain-level commands (delegate to service/), as in insights-discovery.

.PHONY: help
help:
	@echo "Journal commands:"
	@echo "  make install        Create .venv and install dependencies"
	@echo "  make run            Start the app on http://127.0.0.1:8000"
	@echo "  make test           Unit tests (fake Ollama, ~1 s)"
	@echo "  make e2e            End-to-end: real server + real Ollama, throwaway DB"
	@echo "  make eval           Retrieval eval (ARGS='--no-rerank' etc. to compare)"
	@echo "  make eval-answers   Retrieval + answer eval with the judge (several minutes)"

.PHONY: install
install:
	test -d .venv || python3 -m venv .venv
	.venv/bin/python -m pip install -r service/app/requirements.txt

.PHONY: run
run:
	@$(MAKE) -C service run-local

.PHONY: test
test:
	@$(MAKE) -C service test

.PHONY: e2e
e2e:
	.venv/bin/python tests/e2e/e2e_test.py

.PHONY: eval
eval:
	@$(MAKE) -C service eval ARGS="$(ARGS)"

.PHONY: eval-answers
eval-answers:
	@$(MAKE) -C service eval-answers ARGS="$(ARGS)"
