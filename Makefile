.PHONY: all sgd rmsprop adam clean help clean-data clean-trash

all:
	python3 -m main

sgd:
	python3 -m simulations.SGDwithMomentum.simulation

rmsprop:
	python3 -m simulations.RMSProp.simulation

adam:
	python3 -m simulations.Adam.simulation

clean: clean-data clean-trash

clean-data:
	@echo "Cleaning simulation data directories..."
	rm -rf simulations/*/data/
	rm -rf data/

clean-trash:
	@echo "Cleaning project residuals..."
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete

help:
	@echo "Available make targets:"
	@echo "  all         - Clean + Execute All Simulations"
	@echo "  sgd         - SGD with Momentum Simulation"
	@echo "  rmsprop     - RMSProp Simulation"
	@echo "  adam        - Adam Simulation"
	@echo "  clean       - Remove Project Data + Residuals"
	@echo "  clean-data  - Remove Project Generated Simulation Data"
	@echo "  clean-trash - Remove Project Generated Cached Residuals"
	@echo "  help        - Helpful Commands"