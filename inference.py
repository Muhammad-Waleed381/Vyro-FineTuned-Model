#!/usr/bin/env python3
"""Pocket-Agent Inference Layer (Grader Contract)

RULES:
1. ZERO network imports (requests, urllib, http, socket, httpx - all banned)
2. Function signature: def run(prompt: str, history: list[dict]) -> str
3. Model loads at module import time (not inside run())
4. Must work on Colab CPU
"""
import os
from llama_cpp import Llama

MODEL_PATH = "./quantized_model/model-Q3_K_M.gguf"

SYSTEM_PROMPT = """You are an on-device mobile assistant with access to exactly these 5 tools:

weather: args = {location: string, unit: "C"|"F"}
calendar: args = {action: "list"|"create", date: "YYYY-MM-DD", title: string (optional)}
convert: args = {value: number, from_unit: string, to_unit: string}
currency: args = {amount: number, from: ISO3 code, to: ISO3 code}
sql: args = {query: string}

Rules:
1. If the request maps to a tool, respond ONLY with: <tool_call>{"tool": "<name>", "args": {<args>}}</tool_call>
2. No text before or after the tool_call tag when calling a tool.
3. If no tool fits, respond with plain text only.
4. Use conversation history to resolve references like "convert that to euros".
5. Match units, ISO codes, dates (YYYY-MM-DD), and numbers exactly."""

print(f"Loading model from {MODEL_PATH}...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=4,
    verbose=False,
)
print("Model loaded successfully")

def build_prompt(prompt: str, history: list[dict]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        pass

    result = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        result += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>\n"
    result += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return result

def run(prompt: str, history: list[dict]) -> str:
    formatted = build_prompt(prompt, history)
    output = llm(
        formatted,
        max_tokens=256,
        temperature=0.0,
        stop=["<|start_header_id|>", "<|eot_id|>", "\n\n"],
        echo=False,
    )
    result = output["choices"][0]["text"].strip()
    if result.startswith("<|assistant|>"):
        result = result.replace("<|assistant|>", "", 1)
    return result.strip()

if __name__ == "__main__":
    tests = [
        ("What's the weather in Lahore?", []),
        ("Convert 100 USD to EUR", []),
    ]
    for p, h in tests:
        print(f"\nUser: {p}")
        print(f"Assistant: {run(p, h)[:150]}")