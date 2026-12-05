PYTHON ?= python3
RUFF ?= ruff
PREFIX ?= /usr/local
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: test lint format inputs executable release check-release wheel install source-archive clean

test:
	$(PYTHON) -m unittest discover -s tests -t . -v

lint:
	$(RUFF) check --no-cache nvparadise tools tests setup.py
	$(RUFF) format --no-cache --check nvparadise tools tests setup.py

format:
	$(RUFF) check --no-cache --select I --fix nvparadise tools tests setup.py
	$(RUFF) format --no-cache nvparadise tools tests setup.py

inputs:
	$(PYTHON) tools/fetch_build_inputs.py

executable: inputs
	$(PYTHON) tools/build_executable.py

release: test inputs
	$(PYTHON) tools/build_executable.py
	$(PYTHON) tools/check_release.py

check-release:
	$(PYTHON) tools/check_release.py

wheel: inputs
	$(PYTHON) -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist

install: executable
	install -Dm0755 dist/nvparadise $(DESTDIR)$(PREFIX)/bin/nvparadise

source-archive:
	$(PYTHON) tools/pack_source.py

clean:
	rm -rf build dist nvparadise.egg-info __pycache__ .pytest_cache .mypy_cache .ruff_cache
	find nvparadise tools tests -type d -name __pycache__ -prune -exec rm -rf {} +
