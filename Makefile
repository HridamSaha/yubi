.PHONY: run test api frontend build-ui docker

run:
	PYTHONPATH=src python -m illiquid.run

test:
	PYTHONPATH=src python -m pytest -q tests

api:
	PYTHONPATH=src python -m uvicorn illiquid.api:app --host 127.0.0.1 --port 8000

frontend:
	cd frontend && npm run dev

build-ui:
	cd frontend && npm ci && npm run build

docker:
	docker build -t yubi-p2 . && docker run --rm yubi-p2
