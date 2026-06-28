.PHONY: install train-sample predict-sample clean help

help:
	@echo "Task Time Estimator - Makefile Commands"
	@echo ""
	@echo "Available commands:"
	@echo "  make install        - Install Python dependencies"
	@echo "  make train-sample   - Train models using sample data"
	@echo "  make predict-sample - Make a sample prediction"
	@echo "  make clean          - Remove trained models and cache"
	@echo "  make help           - Show this help message"

install:
	pip install -r requirements.txt

train-sample:
	python train.py --data sample_data.csv

predict-sample:
	python predict.py --complexity 6 --developer "john" --estimated-time 10.0 --uncertainty

clean:
	rm -rf data/models/*.joblib data/models/*.pkl
	rm -rf data/processed/*
	rm -rf src/__pycache__
	rm -rf __pycache__
	@echo "Cleaned model files and cache"
