train:
	python -m src.train

predict:
	python -m src.predict --text "Free money now"

run-api:
	uvicorn app.main:app --reload

docker-build:
	docker build -t spam-classifier .

docker-run:
	docker run -p 8000:8000 spam-classifier