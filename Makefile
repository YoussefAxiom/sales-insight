.PHONY: install data report test

install:
	pip install -e .

data:
	python scripts/prepare_data.py --raw data/raw/Online\ Retail.xlsx

report:
	sales-insight report

test:
	pytest
