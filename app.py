"""
app.py - Smart Education E-Learning Portal (Premium Hub Layout)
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
# Ensure console output handles emojis and Kannada characters
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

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

def process_query_logic(query, current_user, response_lang):
    rag, api_key = get_rag()
    if not api_key: return "⚠️ API Key missing.", "0.00s"
    if not current_user: return "⚠️ Please login first.", "0.00s"
    if not query: return "⚠️ Please enter a query.", "0.00s"
    
    start_time = time.time()
    response_text = ""
    for chunk in rag.answer_stream(query, language=response_lang.lower()):
        response_text += chunk
        yield f"### 💡 Result for {current_user}\n\n{response_text}", f"{time.time() - start_time:.2f}s"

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
            f"<div style='text-align:right;'><p style='margin:0; font-weight:600; color:white;'>Welcome to the Hub, {u}!</p></div>", # welcome_msg
            f"{nodes} Nodes"          # node_count
        )
    return gr.update(visible=True), gr.update(visible=False), None, "❌ Invalid Name or Password", "0 Nodes"

def handle_register(u, p, p2):
    if not u or not p: return "⚠️ Name and Password required."
    if p != p2: return "⚠️ Passwords mismatch."
    db = load_db()
    if u in db: return "⚠️ Name already exists."
    db[u] = {"password": p, "data": ""}
    save_db(db)
    return f"✅ Registered '{u}'! You can log in now."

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
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

:root {
    --primary: #4f46e5;
    --primary-dark: #3730a3;
    --secondary: #0ea5e9;
    --accent: #f59e0b;
    --bg: #f8fafc;
}

body { 
    font-family: 'Outfit', sans-serif !important; 
    background-color: var(--bg);
}

/* Premium Auth Gate */
#gate-container { 
    max-width: 460px; 
    margin: 80px auto; 
    padding: 50px; 
    background: white; 
    border-radius: 32px; 
    box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.05); 
    border: 1px solid #f1f5f9; 
}

#gate-container h2 {
    font-weight: 700;
    color: #1e1b4b;
    margin-bottom: 20px;
}

/* Premium Header mesh */
.header-box { 
    background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%);
    background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.4) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(14, 165, 233, 0.4) 0px, transparent 50%);
    color: white; 
    padding: 30px 45px; 
    border-radius: 24px; 
    margin-bottom: 24px; 
    min-height: 140px; 
    display: flex; 
    align-items: center; 
    justify-content: space-between;
    box-shadow: 0 10px 30px -10px rgba(79, 70, 229, 0.3);
}

/* Modern Dashboard Cards */
.metric-card { 
    background: white; 
    padding: 20px; 
    border-radius: 20px; 
    border: 1px solid #eef2ff; 
    text-align: center; 
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02); 
    transition: all 0.3s ease;
}
.metric-card:hover { 
    transform: translateY(-4px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
}

.metric-val { font-size: 24px; font-weight: 700; color: var(--primary); display: block; }
.metric-label { font-size: 11px; color: #94a3b8; text-transform: uppercase; font-weight: 600; letter-spacing: 0.1em; }

/* Interface Styling */
.interface-header { 
    background: linear-gradient(to right, #4f46e5, #0ea5e9); 
    padding: 14px 20px; 
    border-radius: 14px 14px 0 0; 
    font-weight: 600; 
    color: white; 
}
.content-area { 
    background: white; 
    border: 1px solid #e2e8f0; 
    border-radius: 0 0 14px 14px; 
    padding: 24px; 
}

.result-box { 
    border-left: 4px solid var(--accent); 
    padding: 20px; 
    background: #fffcf0;
    border-radius: 0 14px 14px 0;
    color: #1e293b;
}

input, textarea {
    border-radius: 12px !important;
}
"""

LOGO_PATH = os.path.join(os.path.dirname(__file__), "logo.png")

with gr.Blocks(title="SMART EDUCATION: Pro Hub", css=CSS) as demo:
    current_user_state = gr.State(None)

    # 1. AUTH GATEWAY
    with gr.Column(visible=True, elem_id="gate-container") as auth_gate:
        if os.path.exists(LOGO_PATH):
            gr.Image(LOGO_PATH, show_label=False, container=False, height=100)
        gr.Markdown("<h2 style='text-align:center;'>Smart Education AI</h2>")
        gr.Markdown("<p style='text-align:center; color:#64748b; margin-top:-15px;'>Unified Neural Learning Portal</p>")
        
        with gr.Tabs():
            with gr.Tab("🔐 Secure Login"):
                login_u = gr.Textbox(label="Name")
                login_p = gr.Textbox(label="Password", type="password")
                login_btn = gr.Button("Initialize Session", variant="primary")
                login_out = gr.Markdown("")
            
            with gr.Tab("🛡️ Register"):
                reg_u = gr.Textbox(label="Name")
                reg_p = gr.Textbox(label="Password", type="password")
                reg_p2 = gr.Textbox(label="Confirm Password", type="password")
                reg_btn = gr.Button("Create Profile", variant="secondary")
                reg_out = gr.Markdown("")

    # 2. PRO HUB DASHBOARD
    with gr.Column(visible=False) as main_app:
        # Header
        with gr.Row(elem_classes="header-box"):
            with gr.Column(scale=1):
                if os.path.exists(LOGO_PATH):
                    gr.Image(LOGO_PATH, show_label=False, container=False, height=80)
            with gr.Column(scale=4):
                welcome_msg = gr.HTML("")
                gr.HTML("<div style='text-align:right;'><p style='color:rgba(255,255,255,0.9); font-size:1.1em; font-weight:500; letter-spacing:1px; text-transform:uppercase;'>Elite Kannada Language Cognitive Engine</p></div>")

        # Real-time Metrics Row
        with gr.Row():
            with gr.Column(scale=1):
                node_count = gr.Markdown("<div class='metric-card'><div class='metric-val'>0</div><div class='metric-label'>Nodes</div></div>")
            with gr.Column(scale=2):
                lpu_latency = gr.Markdown("<div class='metric-card'><div class='metric-val'>0.00s</div><div class='metric-label'>LPU LATENCY</div></div>")
            with gr.Column(scale=2):
                sys_health = gr.Markdown("<div class='metric-card'><div class='metric-val' style='color:#10b981;'>Optimal</div><div class='metric-label'>SYSTEM HEALTH</div></div>")

        with gr.Tabs():
            # Tab A: Neural Query Hub
            with gr.Tab("💬 Neural Query Hub"):
                with gr.Row():
                    # Left Side: Inputs
                    with gr.Column(scale=1):
                        gr.HTML("<div class='interface-header'>Keyboard Interface</div>")
                        with gr.Column(elem_classes="content-area"):
                            phonetic_in = gr.Textbox(label="Type in English (Phonetic)", placeholder="e.g. karnataka", lines=1)
                            q_in = gr.Textbox(label="Kannada Script", placeholder="Automated...", lines=1)
                            lang_select = gr.Dropdown(label="Response Language", choices=["Auto", "Kannada", "English"], value="Auto")
                            
                            with gr.Row():
                                ask_btn = gr.Button("🚀 Process Query", variant="primary")
                                export_btn = gr.Button("📥 Export Transcript")

                    # Right Side: Output
                    with gr.Column(scale=1):
                        ans_md = gr.Markdown("*Neural Engine standby...*", elem_classes="result-box")
                        latency_mini = gr.Markdown("")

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
    
    def hub_process(msg, user, lang):
        for result, time_str in process_query_logic(msg, user, lang):
            yield (
                result, 
                f"<div class='metric-card'><div class='metric-val'>{time_str}</div><div class='metric-label'>LPU LATENCY</div></div>",
                f"⚡ System Latency: {time_str}"
            )

    ask_btn.click(
        fn=hub_process, 
        inputs=[q_in, current_user_state, lang_select], 
        outputs=[ans_md, lpu_latency, latency_mini]
    )
    
    save_data_btn.click(
        fn=save_user_data, 
        inputs=[user_data_input, current_user_state], 
        outputs=[save_out]
    ).then(
        fn=lambda d: f"<div class='metric-card'><div class='metric-val'>{len(d.split())//5}</div><div class='metric-label'>Nodes</div></div>",
        inputs=[user_data_input],
        outputs=[node_count]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
