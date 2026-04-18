.PHONY: all setup eval demo

# Download model then run full eval
all: setup eval
	@echo "✅ Full pipeline complete."

# Download GGUF from HuggingFace Hub (network-safe — not inference.py)
setup:
	python setup.py

# Run evaluation harness
eval:
	python starter/eval_harness_contract.py \
		--model_path quantized_model/model-Q3_K_M.gguf \
		--test_file starter/public_test.jsonl

# Launch Gradio demo
demo:
	python demo.py