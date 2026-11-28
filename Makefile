PYTHON ?= python

.PHONY: setup demo test

setup:
	$(PYTHON) -m pip install -r requirements.txt

demo:
	$(PYTHON) demo.py

test:
	$(PYTHON) -m unittest discover -s tests -v
