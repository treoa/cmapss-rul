PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
BASE_PYTHON ?= python3.12
WORKERS ?= 4
SHARDS ?= 6

# One thread per fit, as in scripts/slurm/stage.sbatch. This also avoids segmentation faults
# where pip wheels bring several OpenMP runtimes into one process (seen on macOS).
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

.PHONY: setup data sample smoke train evaluate business experiments unpack padding slurm \
	aggregate figures report test lint format

setup:
	$(BASE_PYTHON) -m venv .venv
	.venv/bin/python -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

sample:
	$(PYTHON) scripts/make_sample.py

smoke:
	$(PYTHON) scripts/smoke.py

train:
	$(PYTHON) scripts/run.py --stage 1 --experiment reproduce --workers $(WORKERS)

evaluate:
	$(PYTHON) scripts/evaluate.py

business:
	$(PYTHON) scripts/business_policy.py

experiments:
	$(PYTHON) scripts/run.py --stage 1 --workers $(WORKERS)
	$(PYTHON) scripts/run.py --stage 2 --workers $(WORKERS)

unpack:
	mkdir -p results/runs results/checkpoints/retrained
	tar -xzf results/run_records.tar.gz -C results/runs
	tar -xzf results/checkpoints/retrained_final.tar.gz -C results/checkpoints/retrained

padding:
	$(PYTHON) scripts/padding_study.py

slurm:
	bash scripts/slurm/submit.sh $(SHARDS)

aggregate:
	$(PYTHON) scripts/aggregate.py

figures:
	$(PYTHON) scripts/make_figures.py

report:
	cd report && tectonic main.tex

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .
