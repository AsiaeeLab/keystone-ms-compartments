.PHONY: all check-data rmd test clean
all check-data rmd test:
	@./run_all.sh $@

clean:
	@find . -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
	@find . -type f -name '*.pyc' -delete
