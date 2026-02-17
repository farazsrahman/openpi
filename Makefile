build:
	docker build -t openpi .

run: 
	docker run --rm -it --gpus all -v $(shell pwd):/workspace openpi bash