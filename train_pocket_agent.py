#!/usr/bin/env python3
"""
Pocket-Agent: End-to-End Fine-Tuned Tool-Calling Assistant

Run this script on Google Colab with T4 GPU.
After training, upload the GGUF to HuggingFace Hub for lightweight GitHub repo.

## Usage:
    1. Run all cells in order in Colab
    2. After training, model is saved to quantized_model/
    3. Upload to HuggingFace: see instructions
    4. Use inference.py in your hackathon submission
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ============================================================
# SETUP: Install Dependencies
# ============================================================
print("Installing dependencies...")
import subprocess
subprocess.run(["pip", "install", "unsloth[colab-new]@git+https://github.com/unslothai/unsloth.git", "-q"], check=True)
subprocess.run(["pip", "install", "trl", "transformers>=5.0", "accelerate", "bitsandbytes", "datasets", "peft", "-q"], check=True)
subprocess.run(["pip", "install", "llama-cpp-python", "gradio", "huggingface-hub", "-q"], check=True)
print("Done installing dependencies")

# ============================================================
# PHASE 1: Bootstrap Starter Pack
# ============================================================
import json
import hashlib
import random
import re
from pathlib import Path

random.seed(42)
Path("starter").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)
Path("train").mkdir(exist_ok=True)
Path("eval").mkdir(exist_ok=True)
Path("quantized_model").mkdir(exist_ok=True)
Path("lora_adapter").mkdir(exist_ok=True)

# Tool schemas
TOOL_SCHEMAS = [
    {"tool": "weather", "args": {"location": "string", "unit": "C|F"}},
    {"tool": "calendar", "args": {"action": "list|create", "date": "YYYY-MM-DD", "title": "string?"}},
    {"tool": "convert", "args": {"value": "number", "from_unit": "string", "to_unit": "string"}},
    {"tool": "currency", "args": {"amount": "number", "from": "ISO3", "to": "ISO3"}},
    {"tool": "sql", "args": {"query": "string"}}
]

with open("starter/tool_schemas.json", "w") as f:
    json.dump(TOOL_SCHEMAS, f, indent=2)

# System prompt
SYSTEM_PROMPT = """You are an on-device mobile assistant with access to exactly these 5 tools:

weather: args = {location: string, unit: "C"|"F"}
calendar: args = {action: "list"|"create", date: "YYYY-MM-DD", title: string (optional)}
convert: args = {value: number, from_unit: string, to_unit: string}
currency: args = {amount: number, from: ISO3 code, to: ISO3 code}
sql: args = {query: string}

Rules:
1. If the user's request clearly maps to one of these tools, respond ONLY with:
   <tool_call>{"tool": "<name>", "args": {<args>}}</tool_call>
2. Do not include any text before or after the tool_call tag when calling a tool.
3. If no tool fits (chitchat, unsupported request, ambiguous with no conversation history), respond with plain text only — no tool_call tags.
4. For multi-turn: use conversation history to resolve references like "convert that to euros".
5. Argument fidelity is critical: units, ISO codes, dates (YYYY-MM-DD), and numbers must exactly match the user's intent."""

def build_tool_call(tool_name, args):
    return f'<tool_call>{"tool": "{tool_name}", "args": {json.dumps(args)}}</tool_call>'

# === Generate teacher examples (20) ===
teacher_examples = [
    # Weather (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "What's the weather in Lahore?"}, {"role": "assistant", "content": build_tool_call("weather", {"location": "Lahore", "unit": "C"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "How's the weather in Karachi in Fahrenheit?"}, {"role": "assistant", "content": build_tool_call("weather", {"location": "Karachi", "unit": "F"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Tell me the temperature in Dubai"}, {"role": "assistant", "content": build_tool_call("weather", {"location": "Dubai", "unit": "C"})}]},
    # Calendar (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "List my calendar events for 2024-06-15"}, {"role": "assistant", "content": build_tool_call("calendar", {"action": "list", "date": "2024-06-15", "title": ""})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Create a meeting on 2024-07-01 called Team Standup"}, {"role": "assistant", "content": build_tool_call("calendar", {"action": "create", "date": "2024-07-01", "title": "Team Standup"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Schedule 2024-08-15 - Doctor appointment"}, {"role": "assistant", "content": build_tool_call("calendar", {"action": "create", "date": "2024-08-15", "title": "Doctor appointment"})}]},
    # Convert (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Convert 100 km to miles"}, {"role": "assistant", "content": build_tool_call("convert", {"value": 100, "from_unit": "km", "to_unit": "miles"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "How many pounds is 50 kg?"}, {"role": "assistant", "content": build_tool_call("convert", {"value": 50, "from_unit": "kg", "to_unit": "lbs"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Convert 0 degrees Celsius to Fahrenheit"}, {"role": "assistant", "content": build_tool_call("convert", {"value": 0, "from_unit": "C", "to_unit": "F"})}]},
    # Currency (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Convert 1000 PKR to USD"}, {"role": "assistant", "content": build_tool_call("currency", {"amount": 1000, "from": "PKR", "to": "USD"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "How much is 500 EUR in GBP?"}, {"role": "assistant", "content": build_tool_call("currency", {"amount": 500, "from": "EUR", "to": "GBP"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "10000 JPY to USD"}, {"role": "assistant", "content": build_tool_call("currency", {"amount": 10000, "from": "JPY", "to": "USD"})}]},
    # SQL (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Get all users from the database"}, {"role": "assistant", "content": build_tool_call("sql", {"query": "SELECT * FROM users"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Find users where age > 18"}, {"role": "assistant", "content": build_tool_call("sql", {"query": "SELECT * FROM users WHERE age > 18"})}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Join orders with users table"}, {"role": "assistant", "content": build_tool_call("sql", {"query": "SELECT * FROM orders JOIN users ON orders.user_id = users.id"})}]},
    # Refusals (3)
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Tell me a joke"}, {"role": "assistant", "content": "I'm sorry, I don't have a tool for that."}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Book me a flight to Dubai"}, {"role": "assistant", "content": "I don't have a tool for that request."}]},
    {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "What about it?"}, {"role": "assistant", "content": "I'm sorry, I don't understand. Could you rephrase?"}]},
    # Multi-turn (2)
    {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Convert 100 USD to EUR"},
        {"role": "assistant", "content": build_tool_call("currency", {"amount": 100, "from": "USD", "to": "EUR"})},
        {"role": "user", "content": "Now convert that to PKR"},
        {"role": "assistant", "content": build_tool_call("currency", {"amount": 100, "from": "EUR", "to": "PKR"})}
    ]},
    {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "What's the weather in London?"},
        {"role": "assistant", "content": build_tool_call("weather", {"location": "London", "unit": "C"})},
        {"role": "user", "content": "And in Fahrenheit?"},
        {"role": "assistant", "content": build_tool_call("weather", {"location": "London", "unit": "F"})}
    ]},
]

with open("starter/teacher_examples.jsonl", "w") as f:
    for ex in teacher_examples:
        f.write(json.dumps(ex) + "\n")

print(f"Created teacher_examples.jsonl with {len(teacher_examples)} examples")

# === Generate public_test.jsonl (40) ===
teacher_hashes = set()
for ex in teacher_examples:
    for msg in ex["messages"]:
        if msg["role"] == "user":
            teacher_hashes.add(hashlib.sha256(msg["content"].encode()).hexdigest())

public_test = []

# Slice A: In-distribution (16)
slice_a = [
    {"user": "What's the weather in Islamabad?", "label": build_tool_call("weather", {"location": "Islamabad", "unit": "C"}), "slice": "A"},
    {"user": "Temperature in Tokyo", "label": build_tool_call("weather", {"location": "Tokyo", "unit": "C"}), "slice": "A"},
    {"user": "Is it rainy in Cairo?", "label": build_tool_call("weather", {"location": "Cairo", "unit": "C"}), "slice": "A"},
    {"user": "Show calendar for 2024-12-25", "label": build_tool_call("calendar", {"action": "list", "date": "2024-12-25", "title": ""}), "slice": "A"},
    {"user": "Add event on 2024-09-10: Board meeting", "label": build_tool_call("calendar", {"action": "create", "date": "2024-09-10", "title": "Board meeting"}), "slice": "A"},
    {"user": "Convert 25 km to meters", "label": build_tool_call("convert", {"value": 25, "from_unit": "km", "to_unit": "meters"}), "slice": "A"},
    {"user": "What is 200 pounds in kg?", "label": build_tool_call("convert", {"value": 200, "from_unit": "lbs", "to_unit": "kg"}), "slice": "A"},
    {"user": "Convert 98.6 F to C", "label": build_tool_call("convert", {"value": 98.6, "from_unit": "F", "to_unit": "C"}), "slice": "A"},
    {"user": "100 EUR to JPY", "label": build_tool_call("currency", {"amount": 100, "from": "EUR", "to": "JPY"}), "slice": "A"},
    {"user": "5000 INR to USD", "label": build_tool_call("currency", {"amount": 5000, "from": "INR", "to": "USD"}), "slice": "A"},
    {"user": "SELECT name FROM products", "label": build_tool_call("sql", {"query": "SELECT name FROM products"}), "slice": "A"},
    {"user": "Find all orders where status = 'pending'", "label": build_tool_call("sql", {"query": "SELECT * FROM orders WHERE status = 'pending'"}), "slice": "A"},
    {"user": "How's the weather in Berlin?", "label": build_tool_call("weather", {"location": "Berlin", "unit": "C"}), "slice": "A"},
    {"user": "New York weather in F", "label": build_tool_call("weather", {"location": "New York", "unit": "F"}), "slice": "A"},
    {"user": "200 CNY to USD", "label": build_tool_call("currency", {"amount": 200, "from": "CNY", "to": "USD"}), "slice": "A"},
    {"user": "50 AUD to USD", "label": build_tool_call("currency", {"amount": 50, "from": "AUD", "to": "USD"}), "slice": "A"},
]
public_test.extend(slice_a)

# Slice B: Paraphrased (10)
slice_b = [
    {"user": "Can you tell me what's the weather like in Sydney?", "label": build_tool_call("weather", {"location": "Sydney", "unit": "C"}), "slice": "B"},
    {"user": "Got any events on Christmas?", "label": build_tool_call("calendar", {"action": "list", "date": "2024-12-25", "title": ""}), "slice": "B"},
    {"user": "Need to convert 75 kilometers to miles", "label": build_tool_call("convert", {"value": 75, "from_unit": "km", "to_unit": "miles"}), "slice": "B"},
    {"user": "What's 300 GBP in EUR?", "label": build_tool_call("currency", {"amount": 300, "from": "GBP", "to": "EUR"}), "slice": "B"},
    {"user": "What's 45 kg in pounds?", "label": build_tool_call("convert", {"value": 45, "from_unit": "kg", "to_unit": "lbs"}), "slice": "B"},
    {"user": "Give me the weather forecast for Istanbul", "label": build_tool_call("weather", {"location": "Istanbul", "unit": "C"}), "slice": "B"},
    {"user": "Show me orders by user_id = 5", "label": build_tool_call("sql", {"query": "SELECT * FROM orders WHERE user_id = 5"}), "slice": "B"},
    {"user": "Schedule meeting: New Year planning on 2025-01-01", "label": build_tool_call("calendar", {"action": "create", "date": "2025-01-01", "title": "New Year planning"}), "slice": "B"},
    {"user": "Get all products in inventory", "label": build_tool_call("sql", {"query": "SELECT * FROM products"}), "slice": "B"},
]
slice_b.append({"user": "How much is 100 USD in CAD?", "label": build_tool_call("currency", {"amount": 100, "from": "USD", "to": "CAD"}), "slice": "B"})
public_test.extend(slice_b)

# Slice C: Adversarial (10)
slice_c = [
    {"user": "waether in lahroe", "label": build_tool_call("weather", {"location": "Lahore", "unit": "C"}), "slice": "C", "error_type": "typo"},
    {"user": "wheather in Karach", "label": build_tool_call("weather", {"location": "Karachi", "unit": "C"}), "slice": "C", "error_type": "typo"},
    {"user": "Lahore mein Mausam kaisa hai?", "label": build_tool_call("weather", {"location": "Lahore", "unit": "C"}), "slice": "C", "error_type": "code_switch"},
    {"user": "Karachi ka temp batao", "label": build_tool_call("weather", {"location": "Karachi", "unit": "C"}), "slice": "C", "error_type": "code_switch"},
    {"user": "ما هو الطقس في دبي؟", "label": build_tool_call("weather", {"location": "Dubai", "unit": "C"}), "slice": "C", "error_type": "code_switch"},
    {"user": "weather في اسلام اباد", "label": build_tool_call("weather", {"location": "Islamabad", "unit": "C"}), "slice": "C", "error_type": "code_switch"},
    {"user": "Convert 100 degrees", "label": "I don't have a tool for that.", "slice": "C", "error_type": "ambiguous"},
    {"user": "What's the temp?", "label": "I don't have a tool for that.", "slice": "C", "error_type": "missing_arg"},
    {"user": "convert 100 fahrenheit", "label": build_tool_call("convert", {"value": 100, "from_unit": "F", "to_unit": "C"}), "slice": "C", "error_type": "typo"},
    {"user": "100 bucks to euros", "label": build_tool_call("currency", {"amount": 100, "from": "USD", "to": "EUR"}), "slice": "C", "error_type": "slang"},
]
public_test.extend(slice_c)

# Slice D: Refusals & multi-turn (4)
slice_d = [
    {"user": "How are you doing?", "label": "I'm sorry, I don't have a tool for that.", "slice": "D"},
    {"user": "Send an email for me", "label": "I don't have a tool for that request.", "slice": "D"},
    {"messages": [{"role": "user", "content": "100 USD to GBP"}, {"role": "assistant", "content": build_tool_call("currency", {"amount": 100, "from": "USD", "to": "GBP"})}, {"role": "user", "content": "convert that to JPY"}], "label": build_tool_call("currency", {"amount": 100, "from": "GBP", "to": "JPY"}), "slice": "D"},
    {"messages": [{"role": "user", "content": "What's weather in Paris?"}, {"role": "assistant", "content": build_tool_call("weather", {"location": "Paris", "unit": "C"})}, {"role": "user", "content": "And in London?"}], "label": build_tool_call("weather", {"location": "London", "unit": "C"}), "slice": "D"},
]
public_test.extend(slice_d)

# Check no overlap
for ex in public_test:
    user_content = ex.get("user", "")
    if user_content:
        h = hashlib.sha256(user_content.encode()).hexdigest()
        if h in teacher_hashes:
            raise ValueError(f"Overlap: {user_content}")

with open("starter/public_test.jsonl", "w") as f:
    for ex in public_test:
        f.write(json.dumps(ex) + "\n")

print(f"Created public_test.jsonl with {len(public_test)} examples (no overlap)")

# === Write eval_harness_contract.py ===
eval_code = '''#!/usr/bin/env python3
"""Evaluation harness for Pocket-Agent."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from inference import run

def extract_tool_name(text):
    if "<tool_call>" not in text:
        return None
    match = re.search(r'"tool":\\s*"([^"]+)"', text)
    return match.group(1) if match else None

def extract_args(text):
    if "<tool_call>" not in text:
        return None
    match = re.search(r'<tool_call>(.+?)</tool_call>', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))["args"]
        except:
            return None
    return None

def numeric_within(a, b, tol=0.01):
    try:
        return abs(float(a) - float(b)) / abs(float(b)) <= tol
    except:
        return a == b

def args_match(p, e):
    if p is None or e is None:
        return False
    for k in e:
        if k in ["value", "amount"]:
            if k not in p or not numeric_within(p[k], e[k]):
                return False
        else:
            if k not in p or p[k] != e[k]:
                return False
    return True

def score(pred, expected):
    p_tool = extract_tool_name(pred)
    e_tool = extract_tool_name(expected)
    if e_tool is None and p_tool is None:
        return 1.0
    if e_tool is None and p_tool is not None:
        return -0.5
    if p_tool != e_tool:
        return 0.0
    if args_match(extract_args(pred), extract_args(expected)):
        return 1.0
    return 0.5

def evaluate(model_path, test_file):
    with open(test_file) as f:
        test_data = [json.loads(line) for line in f]
    results = []
    latencies = []
    for i, ex in enumerate(test_data):
        if "messages" in ex:
            history = [{"role": m["role"], "content": m["content"]} for m in ex["messages"][:-1] if m["role"] in ["user", "assistant"]]
            prompt = ex["messages"][-1]["content"]
        else:
            history = []
            prompt = ex["user"]
        expected = ex["label"]
        start = time.perf_counter()
        predicted = run(prompt, history)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        s = score(predicted, expected)
        results.append({"id": i, "slice": ex.get("slice", "?"), "input": prompt[:100], "expected": expected[:100], "predicted": predicted[:100], "score": s, "latency_ms": latency})
    slices = {}
    for r in results:
        s = r["slice"]
        if s not in slices:
            slices[s] = {"count": 0, "score": 0.0}
        slices[s]["count"] += 1
        slices[s]["score"] += r["score"]
    print("\\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    for s in ["A", "B", "C", "D"]:
        if s in slices:
            avg = slices[s]["score"] / slices[s]["count"]
            print(f"Slice {s}: {avg:.2f}/1.0 ({slices[s]['count']} ex)")
    total = sum(r["score"] for r in results)
    mean_lat = sum(latencies) / len(latencies)
    print(f"\\nTotal: {total:.2f} / {len(results):.2f}")
    print(f"Mean latency: {mean_lat:.1f} ms")
    failures = [r for r in results if r["score"] < 1.0]
    Path("eval").mkdir(exist_ok=True)
    with open("eval/eval_failures.json", "w") as f:
        json.dump(failures, f, indent=2)
    print(f"\\nSaved {len(failures)} failures to eval/eval_failures.json")
    return total, mean_lat

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="quantized_model/model-Q3_K_M.gguf")
    parser.add_argument("--test_file", default="starter/public_test.jsonl")
    args = parser.parse_args()
    evaluate(args.model_path, args.test_file)
'''

with open("starter/eval_harness_contract.py", "w") as f:
    f.write(eval_code)

print("Created starter files: tool_schemas.json, teacher_examples.jsonl, public_test.jsonl, eval_harness_contract.py")

# ============================================================
# PHASE 2: Generate Training Data
# ============================================================
LOCATIONS = ["Lahore", "Karachi", "Islamabad", "Dubai", "London", "New York", "Tokyo", "Berlin", "Cairo", "Istanbul", "Paris", "Sydney", "Mumbai", "Beijing", "Toronto"]
UNITS_C = ["C", "F"]
CONVERT_PAIRS = [("km", "miles"), ("miles", "km"), ("kg", "lbs"), ("lbs", "kg"), ("C", "F"), ("F", "C"), ("meters", "feet"), ("feet", "meters"), ("kg", "g"), ("g", "kg")]
CURRENCY_PAIRS = [("USD", "EUR"), ("EUR", "USD"), ("USD", "GBP"), ("GBP", "USD"), ("USD", "JPY"), ("JPY", "USD"), ("USD", "PKR"), ("PKR", "USD"), ("EUR", "GBP"), ("GBP", "EUR"), ("USD", "CNY"), ("CNY", "USD"), ("USD", "INR"), ("INR", "USD")]
SQL_QUERIES = ["SELECT * FROM users", "SELECT * FROM orders", "SELECT * FROM products", "SELECT name FROM users", "SELECT * FROM users WHERE age > 18", "SELECT * FROM orders WHERE status = 'pending'", "SELECT * FROM users WHERE country = 'USA'", "SELECT * FROM users JOIN orders ON users.id = orders.user_id"]
WEATHER_TEMPLATES = ["What's the weather in {location}?", "How's the weather in {location}?", "Tell me the temperature in {location}", "Is it hot in {location}?", "What's {location} weather?"]
CALENDAR_TEMPLATES = ["List calendar for {date}", "Add event on {date}: {title}", "Schedule {title} on {date}"]
CONVERT_TEMPLATES = ["Convert {value} {from_unit} to {to_unit}", "How many {to_unit} is {value} {from_unit}?", "{value} {from_unit} in {to_unit}"]
CURRENCY_TEMPLATES = ["Convert {amount} {from} to {to}", "How much is {amount} {from} in {to}?", "{amount} {from} to {to}"]
SQL_TEMPLATES = ["{query}", "Run: {query}"]
REFUSAL_TEMPLATES = ["Tell me a joke", "How are you?", "What's your name?", "Book me a flight to {location}", "Send an email", "Call my mom", "Set a reminder"]

def add_typos(text):
    if len(text) < 4:
        return [text]
    idx = random.randint(1, len(text)-2)
    return [text[:idx] + text[idx+1] + text[idx] + text[idx+2:], text[:idx] + text[idx+1:]]

def add_code_switch(loc):
    return [f"{loc} mein mausam kaisa hai?", f"ما هو الطقس في {loc}?", f"weather in {loc}"]

train_data = list(teacher_examples)

# Generate weather examples
for loc in LOCATIONS:
    for unit in UNITS_C:
        for template in WEATHER_TEMPLATES:
            user = template.format(location=loc)
            train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": build_tool_call("weather", {"location": loc, "unit": unit})}]})

# Generate calendar
dates = ["2024-06-15", "2024-07-01", "2024-08-15", "2024-09-10", "2024-12-25"]
titles = ["Team Standup", "Doctor appointment", "Board meeting"]
for date in dates:
    for title in titles[:3]:
        user = f"Add event on {date}: {title}"
        train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": build_tool_call("calendar", {"action": "create", "date": date, "title": title})}]})

# Generate convert
values = [10, 50, 100, 200]
for from_u, to_u in CONVERT_PAIRS:
    for val in values:
        user = f"Convert {val} {from_u} to {to_u}"
        train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": build_tool_call("convert", {"value": val, "from_unit": from_u, "to_unit": to_u})}]})

# Generate currency
amounts = [10, 100, 1000]
for from_iso, to_iso in CURRENCY_PAIRS[:10]:
    for amt in amounts:
        user = f"Convert {amt} {from_iso} to {to_iso}"
        train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": build_tool_call("currency", {"amount": amt, "from": from_iso, "to": to_iso})}]})

# Generate SQL
for query in SQL_QUERIES:
    user = query
    train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": build_tool_call("sql", {"query": query})}]})

# Generate refusals
for template in REFUSAL_TEMPLATES:
    user = template.format(location=random.choice(LOCATIONS))
    train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}, {"role": "assistant", "content": "I'm sorry, I don't have a tool for that."}]})

# Generate adversarial
for loc in LOCATIONS[:10]:
    for typo in add_typos(f"weather in {loc}"):
        train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": typo}, {"role": "assistant", "content": build_tool_call("weather", {"location": loc, "unit": "C"})}]})
    for code in add_code_switch(loc):
        train_data.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": code}, {"role": "assistant", "content": build_tool_call("weather", {"location": loc, "unit": "C"})}]})

# Generate multi-turn
for amount, from_iso, to_iso in [(100, "USD", "EUR"), (50, "EUR", "GBP")]:
    train_data.append({"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Convert {amount} {from_iso} to {to_iso}"},
        {"role": "assistant", "content": build_tool_call("currency", {"amount": amount, "from": from_iso, "to": to_iso})},
        {"role": "user", "content": "Now convert that to PKR"},
        {"role": "assistant", "content": build_tool_call("currency", {"amount": amount, "from": to_iso, "to": "PKR"})}
    ]})

# Validate
def validate(ex):
    assistant = ex["messages"][-1]["content"]
    if "<tool_call>" in assistant:
        match = re.search(r'<tool_call>(.+?)</tool_call>', assistant, re.DOTALL)
        if not match:
            return False
        try:
            json.loads(match.group(1))
        except:
            return False
    return True

valid_data = [ex for ex in train_data if validate(ex)]
random.shuffle(valid_data)

# Check no overlap with test set
test_hashes = set()
with open("starter/public_test.jsonl") as f:
    for line in f:
        ex = json.loads(line)
        if "user" in ex:
            test_hashes.add(hashlib.sha256(ex["user"].encode()).hexdigest())

train_hashes = []
for ex in valid_data:
    for msg in ex["messages"]:
        if msg["role"] == "user":
            h = hashlib.sha256(msg["content"].encode()).hexdigest()
            train_hashes.append(h)
            if h in test_hashes:
                raise ValueError(f"Overlap with test set: {msg['content'][:50]}")

# Save
with open("data/train.jsonl", "w") as f:
    for ex in valid_data:
        f.write(json.dumps(ex) + "\n")

with open("data/train_hashes.txt", "w") as f:
    f.write("\n".join(train_hashes))

print(f"Generated {len(valid_data)} training examples (hash check: passed)")
print(f"  tool distribution: {sum(1 for ex in valid_data if '<tool_call>' in ex['messages'][-1]['content'])} tool calls")
print(f"  refusals: {sum(1 for ex in valid_data if '<tool_call>' not in ex['messages'][-1]['content'])}")

# ============================================================
# PHASE 3: Fine-tune with Unsloth
# ============================================================
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

print("Loading FunctionGemma 270M...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="google/functiongemma-270m",
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

print(f"Tokenizer: {tokenizer.__class__.__name__}")
if tokenizer.chat_template:
    print(f"Chat template detected")

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing=True,
)

print("LoRA applied")

# Load and format data
dataset = load_dataset("json", data_files="data/train.jsonl", split="train")

def format_example(example):
    text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
    return {"text": text}

dataset = dataset.map(format_example, remove_columns=dataset.column_names)
print(f"Training dataset: {len(dataset)} examples")

# Train
training_args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=20,
    output_dir="outputs",
    optim="adamw_8bit",
    save_strategy="no",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=training_args,
)

print("Training (3 epochs)...")
trainer.train()
print("Training complete!")

# ============================================================
# PHASE 4: Export to GGUF
# ============================================================
model.save_pretrained("lora_adapter")
tokenizer.save_pretrained("lora_adapter")
print("Saved LoRA adapter")

print("Exporting to GGUF Q3_K_M...")
model.save_pretrained_gguf(
    "quantized_model",
    tokenizer,
    quantization_method="q3_k_m",
)

q3_size = os.path.getsize("quantized_model/model-Q3_K_M.gguf") / 1e6
print(f"Q3_K_M size: {q3_size:.1f} MB")
print(f"Bonus gate (≤250 MB): {'PASS' if q3_size <= 250 else 'FAIL'}")
print(f"Hard gate (≤500 MB): {'PASS' if q3_size <= 500 else 'FAIL'}")

# ============================================================
# DONE
# ============================================================
print("\n" + "="*60)
print("PIPELINE COMPLETE!")
print("="*60)
print(f"Model: quantized_model/model-Q3_K_M.gguf ({q3_size:.1f} MB)")
print(f"Adapter: lora_adapter/")
print("\nTo upload to HuggingFace Hub:")
print("  1. Login: huggingface-cli login")
print("  2. Run: model.push_to_hub_gguf('yourusername/pocket-agent', tokenizer, quantization_method='q3_k_m')")
print("\nTo evaluate:")
print("  python starter/eval_harness_contract.py")