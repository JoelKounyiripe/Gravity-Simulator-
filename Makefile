.PHONY: setup run test lint typecheck bench render
setup:
	python -m pip install -e .[dev]
run:
	gravity-sim run --config examples/two_body.yaml
bench:
	gravity-sim benchmark --max-n 4000 --theta 0.6 --json media/bench.json
render:
	gravity-sim render --frames runs/plummer/frames --fps 30 --out media/demo.mp4
lint:
	ruff check . && black --check .
typecheck:
	mypy src
test:
	pytest -q
