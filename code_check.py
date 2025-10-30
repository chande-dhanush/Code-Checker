import gradio as gr
import json
import re
from groq import Groq

# API Key (Make sure to keep this secure in production - consider environment variables)
GROQ_API_KEY = "your_groq_api_key_here"
client = Groq(api_key=GROQ_API_KEY)

# Initial chat history
INITIAL_CHAT_HISTORY = [
    {"role": "system", "content": "You're a code reviewer, and your task is to verify the logic and test for the correctness of the code. The key to check here is the logic of the code primarily, the syntax comes later and finally the efficiency. Award points for them individually and return the score earned by the test taker out of 10 independently for each and the overall score awarded out of 100, Only give me the scores as output"}
]

# Function to process user input and get response
def chat_with_ai(user_input, history_json):
    global chat_history

    if not user_input.strip():
        return history_json, "Oops! You didn't type anything. Try again!", "", ""

    # Load chat history from JSON
    try:
        if history_json:
            chat_history = json.loads(history_json)
        else:
            chat_history = list(INITIAL_CHAT_HISTORY)
    except Exception as e:
        return history_json, f"Error loading chat history: {e}", "", ""

    chat_history.append({"role": "user", "content": user_input})

    # Send request to API
    try:
        print(f"\n==== Sending to API ====\n{json.dumps(chat_history, indent=2)}\n")

        completion = client.chat.completions.create(
            model="deepseek-r1-distill-llama-70b",
            messages=chat_history,
            temperature=0.6,
            max_completion_tokens=1024,
            top_p=0.95,
            stream=False
        )

        if completion and completion.choices:
            bot_response = completion.choices[0].message.content.strip()
        else:
            bot_response = "Hmm, I seem speechless..."

        # Extract <think> content separately
        think_match = re.search(r"<think>(.*?)</think>", bot_response, re.DOTALL)
        think_text = think_match.group(1).strip() if think_match else ""

        # Remove <think> tags from final response
        final_response = re.sub(r"<think>.*?</think>", "", bot_response, flags=re.DOTALL).strip()

        # Append only the final response to chat history (not the thoughts)
        chat_history.append({"role": "assistant", "content": final_response})

        updated_history_json = json.dumps(chat_history)

        print(f"\n==== Bot Response ====\n{bot_response}\n")

        return updated_history_json, think_text, final_response, final_response

    except Exception as e:
        return history_json, f"Oops! Something went wrong: {e}", "", ""

# Gradio Chat UI
with gr.Blocks(title="Code Checker", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 👨‍💻 Code Checker
    Submit your code and the specific question you're trying to solve for feedback.
    """)
    with gr.Row():
            question_input = gr.Textbox(label="Problem Question", placeholder="Describe the coding problem...", lines=10, min_width=100)    
    with gr.Row():
            code_input = gr.Code(label="Your Code", language="python", lines=15)
    with gr.Row():
        submit_button = gr.Button("Submit", variant="primary")
        clear_button = gr.Button("Clear", variant="secondary")
    with gr.Row():
        thoughts_output = gr.Textbox(label="🧐 Reviewer's Thoughts", interactive=False, placeholder="AI's internal reasoning will appear here...", lines=8)
    with gr.Row():
        evaluation_output = gr.Textbox(label="📊 Evaluation Results", interactive=False)

    history_state = gr.State(json.dumps(INITIAL_CHAT_HISTORY))

    def process_code(question, code, history_json):
        if not code.strip() or not question.strip():
            return history_json, "Please enter both the question and the code.", "", ""

        user_prompt = f"Question: {question}\n\nCode:\n```\n{code}\n```"
        updated_history, think_text, final_response, _ = chat_with_ai(user_prompt, history_json)
        return updated_history, think_text, final_response

    def clear_interface():
        return "", "", json.dumps(INITIAL_CHAT_HISTORY), "", ""

    submit_button.click(
        process_code,
        inputs=[question_input, code_input, history_state],
        outputs=[history_state, thoughts_output, evaluation_output]
    )

    question_input.submit(
        process_code,
        inputs=[question_input, code_input, history_state],
        outputs=[history_state, thoughts_output, evaluation_output]
    )
    clear_button.click(
        clear_interface,
        outputs=[question_input, code_input, history_state, thoughts_output, evaluation_output]
    )

# Launch the app
demo.launch()