.PHONY: run test train lint format download-data seed-db install export-requirements api stop logs

install:
	poetry install

export-requirements:
	poetry export -f requirements.txt --output requirements.txt --without-hashes

run:
	docker-compose up --build

stop:
	docker-compose down

logs:
	docker-compose logs -f

test:
	poetry run pytest tests/ -v --tb=short

train:
	poetry run python scripts/run_training.py

lint:
	poetry run flake8 src/ tests/ --max-line-length=99
	poetry run black --check src/ tests/

format:
	poetry run black src/ tests/
	poetry run isort src/ tests/

download-data:
	poetry run python scripts/download_data.py

seed-db:
	poetry run python scripts/seed_db.py

api:
	poetry run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
