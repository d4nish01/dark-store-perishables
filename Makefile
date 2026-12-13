PYTHON ?= .venv/bin/python

.PHONY: setup data explore subset plots test all

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	$(PYTHON) -m src.data_load download

explore:
	$(PYTHON) -m src.data_load explore

subset:
	$(PYTHON) -m src.data_load subset

plots:
	$(PYTHON) -m src.data_load plots

test:
	$(PYTHON) -m pytest tests/ -q

all: data explore subset plots test
