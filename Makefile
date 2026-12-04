PY ?= python3
export PYTHONPATH := src:.

.PHONY: run test quick serve docker-build docker-run

run:            ## build nothing, run everything: benchmark + stress + sample valuation (~20 s)
	$(PY) -m illiq.cli run --out reports

quick:          ## fast smoke run (no stress/robustness/perf)
	$(PY) -m illiq.cli run --quick --out reports

serve:          ## start JSON HTTP API on 127.0.0.1:8000
	$(PY) -m illiq.cli serve --port 8000

test:           ## unit + edge-case + invariant + stress tests
	$(PY) -m unittest discover -s tests -t . -v

docker-build:
	docker build -t yubi-illiq .

docker-run:     ## writes reports/ to the host
	docker run --rm -v "$$(pwd)/reports:/app/reports" yubi-illiq
