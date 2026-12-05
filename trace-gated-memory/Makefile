PYTHON ?= .venv/Scripts/python.exe

.PHONY: test bench pilot

test:
	$(PYTHON) scripts/verify_invariants.py
	$(PYTHON) -m pytest tests/ -v

bench:
	$(PYTHON) scripts/bench_throughput.py --mock

pilot:
	$(PYTHON) run_matrix.py --mode mock --steps 30 --seeds 101

.PHONY: pilot2-dry pilot2-mock pilot2-live

pilot2-dry:
	$(PYTHON) run_matrix.py --mode live --tier pilot2 --dry-run

pilot2-mock:
	$(PYTHON) run_matrix.py --mode mock --tier pilot2
	$(PYTHON) analysis/attribution_v2.py --mode mock
	$(PYTHON) analysis/pilot2_report.py --mode mock

pilot2-live:
	$(PYTHON) run_matrix.py --mode live --tier pilot2
	$(PYTHON) analysis/attribution_v2.py --mode live --max-hours 6
	$(PYTHON) analysis/pilot2_report.py --mode live
