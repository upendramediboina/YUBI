PYTHON ?= python

.PHONY: run test docker

run:
	PYTHONPATH=. $(PYTHON) -m src.run_demo

test:
	PYTHONPATH=. $(PYTHON) -m pytest -q

docker:
	docker build -t yubi-mm .
	docker run --rm yubi-mm
