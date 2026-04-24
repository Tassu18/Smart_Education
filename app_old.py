"""
app.py - Super Simplified Kannada AI
"""

import os
import sys
import gradio as gr
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))
from rag_pipeline import KannadaRAG

_rag_instance = None

def get_rag():
    global _rag_instance
    api_key = os.getenv("GROQ_API_KEY")
    if _rag_instance is None and api_key:
        _rag_instance = KannadaRAG(groq_api_key=api_key)
    return _rag_instance, api_key

def ask_question(question: str):
    rag, api_key = get_rag()
    
    if not api_key:
        return "⚠️ GROQ_API_KEY not found! Please set it in the .env file."
    if not question.strip():
        return "⚠️ Please type a question."

    try:
        # We enforce "auto" since the radio buttons were removed
        result = rag.answer(question, language="auto")
        return result["answer"]
    except FileNotFoundError as e:
        return f"❌ Index not found. Please run `python src/ingest.py` first.\n\n{e}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

def clear_chat():
    return "", ""

CSS = """
#header-banner {
    background: linear-gradient(135deg, #FFEFBA 0%, #FFFFFF 100%);
    border: 1px solid #e0e0e0;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    text-align: center;
    color: #333;
}
#header-banner h1 { font-size: 2rem; margin: 0; color: #e56c1c; }
#header-banner p  { color: #666; margin: 4px 0 0; }
"""

with gr.Blocks(title="ಕನ್ನಡ AI") as demo:
    gr.HTML("""
    <div id="header-banner">
        <h1>🌟 ಕನ್ನಡ AI</h1>
        <p>A super-fast, laser-focused AI trained perfectly on your knowledge base.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=3):
            question_input = gr.Textbox(
                label="Your Question (ನಿಮ್ಮ ಪ್ರಶ್ನೆ)",
                placeholder="Ask your question here...",
                lines=3,
                interactive=True,
            )
            with gr.Row():
                ask_btn   = gr.Button("🔍 Ask (ಕೇಳಿ)", variant="primary", scale=3)
                clear_btn = gr.Button("🗑️ Clear", variant="secondary", scale=1)

        with gr.Column(scale=2):
            answer_output = gr.Markdown(
                label="Answer (ಉತ್ತರ)",
                value="*Your simplified, perfect answer will appear here…*",
            )

    ask_btn.click(fn=ask_question, inputs=[question_input], outputs=[answer_output])
    question_input.submit(fn=ask_question, inputs=[question_input], outputs=[answer_output])
    clear_btn.click(fn=clear_chat, inputs=[], outputs=[question_input, answer_output])

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        inbrowser=True, 
        css=CSS, 
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="slate")
    )
