PYTHON ?= ../.venv/bin/python
RUN = PYTHONPATH=./app $(PYTHON)

.PHONY: install
install:
	$(PYTHON) -m pip install -r app/requirements.txt

.PHONY: test
test:
	$(PYTHON) -m pytest -q

.PHONY: run-local
run-local:
	$(RUN) -m uvicorn main:app --app-dir app --reload

.PHONY: eval
eval:
	$(RUN) -m evals.run $(ARGS)

.PHONY: eval-answers
eval-answers:
	$(RUN) -m evals.run --answers $(ARGS)

.PHONY: feedback-to-eval
feedback-to-eval:
	$(RUN) scripts/feedback_to_eval.py

.PHONY: clean
clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
