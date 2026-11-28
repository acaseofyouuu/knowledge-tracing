PYTHON ?= python
DATA ?= examples/synthetic_answers.jsonl

.PHONY: setup demo data-check test

setup:
	$(PYTHON) -m pip install -r requirements.txt

demo:
	$(PYTHON) demo.py

data-check:
	$(PYTHON) -m src.prepare_data "$(DATA)"

test:
	$(PYTHON) -m unittest discover -s tests -v
