PYTHON ?= python
DEVICE ?= npu:0
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

.PHONY: lint test test-npu compare bench build
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test:
	MJW_TEST_DEVICE=cpu $(PYTHON) -m unittest discover -s tests -v

test-npu:
	MJW_TEST_DEVICE=$(DEVICE) $(PYTHON) -m unittest discover -s tests -v

compare:
	$(PYTHON) tools/compare_upstream.py --device $(DEVICE)

bench:
	$(PYTHON) tools/benchmark.py --graph --worlds 1024 --steps 512 --device $(DEVICE)

build:
	$(PYTHON) -m build --no-isolation
