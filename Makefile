PY ?= python
export PYTHONPATH := src

.PHONY: setup generate train evaluate serve simulate dashboard test monitor all clean docker docker-demo

setup:
	$(PY) -m pip install -r requirements.txt

generate:
	$(PY) -m floodsafe.generate

train:
	$(PY) -m floodsafe.train

evaluate:
	$(PY) -m floodsafe.evaluate
	$(PY) -m floodsafe.routing_eval
	$(PY) -m floodsafe.monitoring

monitor:
	$(PY) -m floodsafe.monitoring

serve:
	$(PY) -m uvicorn floodsafe.api:app --host 0.0.0.0 --port 8000

simulate:
	$(PY) -m floodsafe.simulate --api http://localhost:8000

dashboard:
	$(PY) -m streamlit run dashboard/app.py --server.port 8501

test:
	$(PY) -m pytest -q

all: generate train evaluate test

clean:
	rm -rf data/* models/*.txt models/*.json logs reports/*.json reports/*.npy

docker:
	docker compose up --build

docker-demo:
	docker compose --profile demo up --build
