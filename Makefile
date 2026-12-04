PYTHON ?= python
DATA ?= examples/synthetic_answers.jsonl
COURSE_DATA ?=

.PHONY: setup demo data-check course-check train eval ablation test

setup:
	$(PYTHON) -m pip install -r requirements.txt

demo:
	$(PYTHON) demo.py

data-check:
	$(PYTHON) -m src.prepare_data "$(DATA)"

course-check:
	$(PYTHON) -m src.evaluate check $(if $(COURSE_DATA),"$(COURSE_DATA)")

train:
	$(PYTHON) -m src.evaluate train $(if $(COURSE_DATA),"$(COURSE_DATA)")

eval:
	$(PYTHON) -m src.evaluate eval $(if $(COURSE_DATA),"$(COURSE_DATA)")

ablation:
	$(PYTHON) -m src.ablation $(if $(COURSE_DATA),"$(COURSE_DATA)")

test:
	$(PYTHON) -m unittest discover -s tests -v
