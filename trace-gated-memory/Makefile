PYTHON ?= .venv/Scripts/python.exe

.PHONY: test bench pilot

test:
	$(PYTHON) scripts/verify_invariants.py
	$(PYTHON) -m pytest tests/ -v

bench:
	$(PYTHON) scripts/bench_throughput.py --mock

pilot:
	$(PYTHON) run_matrix.py --mode mock --steps 30 --seeds 101
