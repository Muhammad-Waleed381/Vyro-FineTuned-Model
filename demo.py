#!/usr/bin/env python3
"""Pocket-Agent Gradio Demo

A simple Gradio chatbot that loads the quantized model and shows tool calls.
Runs on Colab CPU out of the box.
"""
import gradio as gr
import sys
sys.path.insert(0, ".")
from inference import run

_history = []

def chat(user_message: str, chat_display):
    global _history
    try:
        response = run(user_message, _history)
    except Exception as e:
        response = f"Error: {str(e)}"
    _history.append({"role": "user", "content": user_message})
    _history.append({"role": "assistant", "content": response})
    chat_display.append((user_message, response))
    return "", chat_display

def clear():
    global _history
    _history = []
    return [], []

with gr.Blocks(title="Pocket Agent") as demo:
    gr.Markdown("""
## Pocket-Agent: On-Device Tool Calling Assistant

**Available tools:** `weather` · `calendar` · `convert` · `currency` · `sql`

Tool calls appear as `<tool_call>{...}</tool_call>`. Unsupported requests get plain-text refusals.
""")
    
    chatbot = gr.Chatbot(label="Conversation", height=450)
    msg = gr.Textbox(
        placeholder='Try: "What\'s the weather in Lahore?" or "Convert 100 USD to EUR"',
        label="Your message",
        lines=1,
    )
    
    with gr.Row():
        send = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear History")
    
    send.click(chat, [msg, chatbot], [msg, chatbot])
    msg.submit(chat, [msg, chatbot], [msg, chatbot])
    clear_btn.click(clear, outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch(share=False)