"""
app.py - Smart Education E-Learning Portal (Restored Tab Layout)
"""

import os
import sys
import gradio as gr
from dotenv import load_dotenv
import json
import time
import requests
from indic_transliteration import sanscript

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))
from rag_pipeline import KannadaRAG

# --- DATABASE LOGIC ---
DB_FILE = os.path.join(os.path.dirname(__file__), "..", "users.json")

def load_db():
    if not os.path.exists(DB_FILE):
        return {"admin": {"password": "smartai", "data": ""}}
    with open(DB_FILE, "r") as f:
        return json.load(f)

def save_db(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f, indent=4)

# --- ENGINE ---
_rag_instance = None
def get_rag():
    global _rag_instance
    api_key = os.getenv("GROQ_API_KEY")
    if _rag_instance is None and api_key:
        _rag_instance = KannadaRAG(groq_api_key=api_key)
    return _rag_instance, api_key

def transliterate_kn(text):
    if not text or not text.strip(): return ""
    try:
        url = f"https://inputtools.google.com/request?text={text}&itc=kn-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8&app=test"
        r = requests.get(url, timeout=2)
        if r.status_code == 200:
            data = r.json()
            if data[0] == "SUCCESS":
                return data[1][0][1][0]
    except:
        pass
    return sanscript.transliterate(text, sanscript.ITRANS, sanscript.KANNADA)

def chat_response(message, history, current_user, response_lang):
    rag, api_key = get_rag()
    if not api_key: return "⚠️ API Key missing."
    if not current_user: return "⚠️ Please login first."
    
    response = ""
    for chunk in rag.answer_stream(message, language=response_lang.lower()):
        response += chunk
        yield response

def handle_login(u, p):
    db = load_db()
    if u in db and db[u]["password"] == p:
        rag, _ = get_rag()
        rag.reindex_from_text(db[u]["data"])
        nodes = len(db[u]["data"].split()) // 5 if db[u]["data"] else 0
        return (
            gr.update(visible=False), # auth_gate
            gr.update(visible=True),  # main_app
            u,                        # current_user_state
            f"Welcome to the Hub, {u}",# welcome_msg
            f"{nodes} Nodes"          # node_count
        )
    return gr.update(visible=True), gr.update(visible=False), None, "❌ Invalid Login", "0 Nodes"

def handle_register(u, p, p2):
    if not u or not p: return "⚠️ Fields required."
    if p != p2: return "⚠️ Passwords mismatch."
    db = load_db()
    if u in db: return "⚠️ Username exists."
    db[u] = {"password": p, "data": ""}
    save_db(db)
    return f"✅ Registered '{u}'! Log in below."

def save_user_data(new_text, current_user):
    if not current_user: return "⚠️ Session expired."
    db = load_db()
    db[current_user]["data"] = new_text
    save_db(db)
    rag, _ = get_rag()
    rag.reindex_from_text(new_text)
    return "✅ Personal Knowledge Vault Synchronized!"

def logout():
    return gr.update(visible=True), gr.update(visible=False), None

# --- STYLING ---
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
body { font-family: 'Outfit', sans-serif !important; background-color: #f8fafc; }
#gate-container { max-width: 450px; margin: 80px auto; padding: 40px; background: white; border-radius: 30px; box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.1); border: 1px solid #f1f5f9; }
.header-box { background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%); color: white; padding: 30px; border-radius: 24px; text-align: center; margin-bottom: 20px; }
.metric-card { background: white; padding: 15px; border-radius: 16px; border: 1px solid #e2e8f0; text-align: center; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05); }
.metric-val { font-size: 20px; font-weight: 600; color: #4338ca; }
.metric-label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
.chatbot-container { border-radius: 20px; border: 1px solid #e2e8f0; background: white; }
"""

LOGO_PATH = os.path.join(os.path.dirname(__file__), "logo.png")

with gr.Blocks(title="SMART EDUCATION: Pro Hub", css=CSS) as demo:
    current_user_state = gr.State(None)

    # 1. AUTH GATEWAY
    with gr.Column(visible=True, elem_id="gate-container") as auth_gate:
        if os.path.exists(LOGO_PATH):
            gr.Image(LOGO_PATH, show_label=False, container=False, height=120)
        gr.Markdown("<h2 style='text-align:center; color:#1e1b4b;'>Smart Education AI</h2>")
        gr.Markdown("<p style='text-align:center; color:#64748b;'>Unified Neural Learning Portal</p>")
        
        with gr.Tabs():
            with gr.Tab("🔐 Secure Login"):
                login_u = gr.Textbox(label="Username")
                login_p = gr.Textbox(label="Password", type="password")
                login_btn = gr.Button("Initialize Session", variant="primary")
                login_out = gr.Markdown("")
            
            with gr.Tab("🛡️ Register"):
                reg_u = gr.Textbox(label="New ID")
                reg_p = gr.Textbox(label="Access Key", type="password")
                reg_p2 = gr.Textbox(label="Verify Key", type="password")
                reg_btn = gr.Button("Create Profile", variant="secondary")
                reg_out = gr.Markdown("")

    # 2. PRO HUB DASHBOARD
    with gr.Column(visible=False) as main_app:
        # Header
        with gr.Row(elem_classes="header-box"):
            with gr.Column(scale=1):
                if os.path.exists(LOGO_PATH):
                    gr.Image(LOGO_PATH, show_label=False, container=False, height=100)
            with gr.Column(scale=4):
                welcome_msg = gr.HTML("<h1 style='color:white; margin-bottom:5px;'>Smart Education Neural Hub</h1>")
                gr.HTML("<p style='color:rgba(255,255,255,0.8); font-size:1.1em;'>Elite Kannada Language Cognitive Engine</p>")

        # Real-time Metrics Row
        with gr.Row():
            with gr.Column():
                node_count = gr.Markdown("<div class='metric-card'><div class='metric-val'>0 Nodes</div><div class='metric-label'>Knowledge Density</div></div>")
            with gr.Column():
                gr.Markdown("<div class='metric-card'><div class='metric-val' style='color:#10b981;'>Optimal</div><div class='metric-label'>System Health</div></div>")
            with gr.Column():
                gr.Markdown("<div class='metric-card'><div class='metric-val' style='color:#f59e0b;'>Groq LPU</div><div class='metric-label'>Accelerator</div></div>")

        with gr.Tabs():
            # Tab A: AI TUTOR CHAT
            with gr.Tab("💬 AI Tutor Chatbot"):
                gr.Markdown("### 🤖 Neural Study Assistant")
                lang_select = gr.Dropdown(label="Response Language", choices=["Auto", "Kannada", "English"], value="Auto")
                
                # CHATBOT COMPONENT
                chatbot = gr.Chatbot(elem_classes="chatbot-container", height=400)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        phonetic_in = gr.Textbox(label="Type in English (Phonetic)", placeholder="e.g. karnataka", lines=1)
                    with gr.Column(scale=3):
                        q_in = gr.Textbox(label="Query (Kannada Script)", placeholder="Automated transliteration...", lines=1)
                
                with gr.Row():
                    ask_btn = gr.Button("🚀 Ask Tutor", variant="primary")
                    clr_btn = gr.Button("🗑️ Clear Chat")

            # Tab B: Personal Knowledge Vault
            with gr.Tab("🏫 Personal Knowledge Vault"):
                gr.Markdown("### 🗄️ Cognitive Asset Management")
                gr.Markdown("Sync your Kannada datasets into your private vector space.")
                user_data_input = gr.Textbox(label="Dataset Content (Kannada Text)", lines=12, placeholder="Paste Kannada lessons here...")
                save_data_btn = gr.Button("🔄 Synchronize Vault", variant="primary")
                save_out = gr.Markdown("")

            # Tab C: Configuration
            with gr.Tab("⚙️ Profile"):
                gr.Markdown("Connected to: **Groq LPU Accelerator**")
                gr.Button("🚪 Terminate Session", variant="stop").click(fn=logout, outputs=[auth_gate, main_app, current_user_state])

    # --- CALLBACKS ---
    login_btn.click(
        fn=handle_login, 
        inputs=[login_u, login_p], 
        outputs=[auth_gate, main_app, current_user_state, welcome_msg, node_count]
    ).then(
        fn=lambda u: load_db()[u]["data"] if u else "",
        inputs=[current_user_state],
        outputs=[user_data_input]
    )

    reg_btn.click(fn=handle_register, inputs=[reg_u, reg_p, reg_p2], outputs=[reg_out])
    
    phonetic_in.change(fn=transliterate_kn, inputs=phonetic_in, outputs=q_in)
    
    def chat_wrapper(msg, history, user, lang):
        # Generator for streaming
        part = ""
        for chunk in chat_response(msg, history, user, lang):
            part += chunk
            yield history + [[msg, part]]

    ask_btn.click(fn=chat_wrapper, inputs=[q_in, chatbot, current_user_state, lang_select], outputs=[chatbot])
    clr_btn.click(fn=lambda: [], outputs=[chatbot])
    
    save_data_btn.click(
        fn=save_user_data, 
        inputs=[user_data_input, current_user_state], 
        outputs=[save_out]
    ).then(
        fn=lambda d: f"<div class='metric-val'>{len(d.split())//5} Nodes</div><div class='metric-label'>Knowledge Density</div>",
        inputs=[user_data_input],
        outputs=[node_count]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
