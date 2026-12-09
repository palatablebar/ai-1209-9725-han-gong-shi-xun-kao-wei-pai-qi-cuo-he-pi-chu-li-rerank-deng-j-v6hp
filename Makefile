.PHONY: test demo bench trial fault-replay serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m welder_bay_match.cli demo

bench:
	PYTHONPATH=src python3 -m welder_bay_match.cli bench --items 1500 --batch-size 50

trial:
	PYTHONPATH=src python3 -m welder_bay_match.cli trial --items 1000 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m welder_bay_match.cli fault-replay

serve:
	PYTHONPATH=src python3 -m welder_bay_match.cli serve --host 0.0.0.0 --port 8000
