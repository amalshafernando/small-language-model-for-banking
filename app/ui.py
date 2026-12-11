"""Enterprise Gradio web UI for Amana Bank. Talks to the FastAPI service - never loads the model itself."""

import html

import gradio as gr
import requests

from .config import settings


HEADERS = {"X-API-Key": settings.api_key} if settings.api_key else {}

QUICK_ACTIONS = [
    ("Block lost debit card", "How do I block my lost debit card?"),
    ("Activate credit card", "I want to activate my new credit card."),
    ("Check account balance", "How can I check my account balance?"),
    ("Close savings account", "I want to close my savings account."),
]

AMANA_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "Inter", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#F8F7FD",
    body_background_fill_dark="#F8F7FD",
    body_text_color="#1E1B4B",
    body_text_color_dark="#1E1B4B",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#FBFAFF",
    background_fill_secondary_dark="#FBFAFF",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#E7E1F5",
    block_border_color_dark="#E7E1F5",
    block_border_width="1px",
    block_radius="16px",
    block_shadow="0 8px 24px rgba(109, 40, 217, 0.06)",
    border_color_primary="#E7E1F5",
    border_color_primary_dark="#E7E1F5",
    button_primary_background_fill="#6D28D9",
    button_primary_background_fill_dark="#6D28D9",
    button_primary_background_fill_hover="#5B21B6",
    button_primary_background_fill_hover_dark="#5B21B6",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#FBFAFF",
    button_secondary_background_fill_dark="#FBFAFF",
    button_secondary_background_fill_hover="#F3E8FF",
    button_secondary_background_fill_hover_dark="#F3E8FF",
    button_secondary_text_color="#4C1D95",
    button_secondary_text_color_dark="#4C1D95",
    button_secondary_border_color="#E7E1F5",
    button_secondary_border_color_dark="#E7E1F5",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#DDD6FE",
    input_border_color_focus="#7C3AED",
    input_border_color_focus_dark="#7C3AED",
)

CUSTOM_CSS = """
:root, html, body, .dark, .gradio-container, gradio-app {
    color-scheme: light !important;
    --body-background-fill: #F8F7FD !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #FBFAFF !important;
    --block-background-fill: #FFFFFF !important;
    --panel-background-fill: #FFFFFF !important;
    --input-background-fill: #FFFFFF !important;
    --body-text-color: #1E1B4B !important;
    --body-text-color-subdued: #64748B !important;
    --block-title-text-color: #1E1B4B !important;
    --block-label-text-color: #4C1D95 !important;
    --border-color-primary: #E7E1F5 !important;
    --border-color-accent: #7C3AED !important;
    --color-accent: #6D28D9 !important;
    --color-accent-soft: #F3E8FF !important;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 100dvh !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
    background: linear-gradient(180deg, #F8F7FD 0%, #F4F1FF 100%) !important;
}

.gradio-container {
    max-width: 1400px !important;
    min-height: 100dvh !important;
    height: auto !important;
    margin: 0 auto !important;
    padding: 14px 18px !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: visible !important;
    box-sizing: border-box !important;
    background: transparent !important;
}

.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container .contain {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}

footer {
    display: none !important;
}

/* Top Header */
.amana-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(135deg, #FFFFFF 0%, #FAF7FF 100%);
    border: 1px solid #E7E1F5;
    border-radius: 18px;
    padding: 14px 18px;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(30, 27, 75, 0.05);
    flex-shrink: 0;
}

.amana-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.amana-logo {
    width: 36px;
    height: 36px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6D28D9 0%, #8B5CF6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 10px rgba(109, 40, 217, 0.22);
}

.amana-title-row {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
}

.amana-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #1E1B4B;
    letter-spacing: -0.02em;
}

.amana-subtitle {
    font-size: 0.8rem;
    color: #64748B;
    font-weight: 500;
}

.amana-badges {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.pill-violet {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: #F3E8FF;
    color: #5B21B6;
    border: 1px solid #DDD6FE;
}

.pill-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: #F8FAFC;
    color: #334155;
    border: 1px solid #E2E8F0;
}

.dot-online {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
}

.dot-offline {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #EF4444;
}

/* Main Workspace Row */
.workspace-row {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: calc(100dvh - 92px) !important;
    gap: 12px !important;
    align-items: stretch !important;
}

/* Left Sidebar */
.amana-sidebar {
    background: #FFFFFF !important;
    border: 1px solid #E7E1F5 !important;
    border-radius: 18px !important;
    padding: 14px !important;
    height: 100% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    box-shadow: 0 8px 24px rgba(30, 27, 75, 0.05) !important;
    overflow: hidden !important;
}

.amana-sidebar > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.section-kicker {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #6D28D9;
    margin: 2px 0 8px 2px;
}

.quick-btn {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: #FBFAFF !important;
    border: 1px solid #E7E1F5 !important;
    color: #1E1B4B !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 10px 12px !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease !important;
}

.quick-btn:hover {
    background: #F3E8FF !important;
    border-color: #C4B5FD !important;
    color: #4C1D95 !important;
    transform: translateY(-1px);
}

.compliance-card {
    background: #FBFAFF;
    border: 1px solid #E7E1F5;
    border-radius: 12px;
    padding: 11px 12px;
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.45;
}

.compliance-card strong {
    color: #1E1B4B;
    display: block;
    margin-bottom: 3px;
    font-size: 0.82rem;
}

.pii-pill {
    margin-top: 8px;
    padding: 6px 10px;
    border-radius: 10px;
    font-size: 0.73rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
}

.pii-clean {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
}

.pii-masked {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FDE68A;
}

.sidebar-actions {
    gap: 8px !important;
    margin-top: 10px !important;
}

.action-btn {
    font-size: 0.78rem !important;
    border-radius: 10px !important;
    padding: 7px 10px !important;
    background: #FBFAFF !important;
    border: 1px solid #E7E1F5 !important;
    color: #3B0764 !important;
}

.action-btn:hover {
    background: #F3E8FF !important;
    border-color: #C4B5FD !important;
}

/* Main Chat Card */
.amana-chat-panel {
    background: #FFFFFF !important;
    border: 1px solid #E7E1F5 !important;
    border-radius: 18px !important;
    padding: 14px !important;
    height: 100% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    box-shadow: 0 8px 24px rgba(30, 27, 75, 0.05) !important;
    overflow: hidden !important;
}

.amana-chatbot {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    border: 1px solid #EDE9FE !important;
    border-radius: 16px !important;
    background: #FBFAFF !important;
    background-color: #FBFAFF !important;
}

.amana-chatbot > div,
.amana-chatbot .wrapper,
.amana-chatbot .wrap,
.amana-chatbot .bubble-wrap,
.amana-chatbot .message-wrap {
    background: #FBFAFF !important;
    background-color: #FBFAFF !important;
    color: #1E1B4B !important;
}

.amana-chatbot .message.user {
    background: #6D28D9 !important;
    color: #FFFFFF !important;
    border-color: #6D28D9 !important;
}

.amana-chatbot .message.bot {
    background: #FFFFFF !important;
    color: #1E1B4B !important;
    border: 1px solid #E8E4F3 !important;
}

.composer-row {
    margin-top: 10px !important;
    gap: 8px !important;
    align-items: center !important;
    flex-shrink: 0 !important;
}

.composer-row textarea,
.composer-row input {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    color: #1E1B4B !important;
    border: 1px solid #DDD6FE !important;
    border-radius: 12px !important;
}

.composer-row textarea::placeholder {
    color: #94A3B8 !important;
}

.send-btn {
    height: 42px !important;
    min-width: 96px !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    background: #6D28D9 !important;
    color: #FFFFFF !important;
    border: none !important;
}

.send-btn:hover {
    background: #5B21B6 !important;
}

.disclaimer-bar {
    text-align: center;
    font-size: 0.72rem;
    color: #64748B;
    margin-top: 6px;
    flex-shrink: 0;
}

/* Responsive */
@media (max-width: 960px) {
    .amana-header {
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
    }

    .workspace-row {
        height: auto !important;
        min-height: calc(100dvh - 180px) !important;
    }

    .amana-sidebar {
        min-height: auto !important;
    }
}
"""

HEADER_TEMPLATE = """
<div class="amana-header">
  <div class="amana-brand">
    <div class="amana-logo" aria-hidden="true">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none">
        <path d="M12 3L3 8V10.5H21V8L12 3Z" fill="#FFFFFF"/>
        <path d="M5.5 12.5V18M9.8 12.5V18M14.2 12.5V18M18.5 12.5V18" stroke="#EDE9FE" stroke-width="2" stroke-linecap="round"/>
        <path d="M3 20H21" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
      </svg>
    </div>
    <div class="amana-title-row">
      <span class="amana-title">Amana Bank</span>
      <span class="amana-subtitle">Virtual Banking Assistant</span>
    </div>
  </div>
  <div class="amana-badges">
    <span class="pill-violet">Local &bull; Offline Mode</span>
    <span class="pill-status">{api_badge}</span>
  </div>
</div>
"""


def _to_messages(history):
    """Normalize Gradio history (messages dicts or [user, bot] pairs) into API message dicts."""
    msgs = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant"):
                if isinstance(content, str):
                    msgs.append({"role": role, "content": content})
                elif isinstance(content, list):
                    text_parts = [
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    joined = "".join(text_parts).strip()
                    if joined:
                        msgs.append({"role": role, "content": joined})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user, bot = item
            if user:
                msgs.append({"role": "user", "content": str(user)})
            if bot:
                msgs.append({"role": "assistant", "content": str(bot)})
    return msgs


def check_api_health():
    """Probe the FastAPI service so the header reflects live connectivity."""
    try:
        r = requests.get(f"{settings.api_url}/health", headers=HEADERS, timeout=2)
        if r.status_code < 500:
            return HEADER_TEMPLATE.format(api_badge='<span class="dot-online"></span>API Connected')
    except requests.RequestException:
        pass
    return HEADER_TEMPLATE.format(api_badge='<span class="dot-offline"></span>API Unreachable')


def call_backend(message, history):
    """Send message and history to FastAPI and return (reply_text, pii_fields)."""
    try:
        r = requests.post(
            f"{settings.api_url}/generate",
            json={"message": message, "history": _to_messages(history)},
            headers=HEADERS,
            timeout=180,
        )
    except requests.exceptions.ConnectionError:
        return (
            "**Connection Error:** Unable to reach the Amana AI service. "
            "Start the backend first with `python -m app.api`.",
            None,
        )
    except requests.exceptions.Timeout:
        return (
            "**Request Timed Out:** The local model took too long to respond. "
            "Please try again.",
            None,
        )

    if r.status_code != 200:
        is_json = r.headers.get("content-type", "").startswith("application/json")
        detail = r.json().get("detail", r.text) if is_json else r.text
        return f"**Service Error ({r.status_code}):** {detail}", None

    data = r.json()
    reply = data["response"]
    pii = data.get("pii_detected") or []
    if pii:
        reply += f"\n\n> **Privacy Guard:** Possible `{', '.join(pii)}` detected and masked before processing."
    return reply, pii


def respond(message, history):
    text = (message or "").strip()
    if not text:
        return "", history, gr.update()

    history = list(history or [])
    reply, pii = call_backend(text, history)
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})

    if pii:
        safe_pii = html.escape(", ".join(pii))
        pii_html = f'<div class="pii-pill pii-masked">PII Masked: {safe_pii}</div>'
    else:
        pii_html = '<div class="pii-pill pii-clean">PII Guard Active &bull; No PII Flagged</div>'

    return "", history, pii_html


def reset_session():
    return [], "", '<div class="pii-pill pii-clean">PII Guard Active &bull; Ready</div>'


with gr.Blocks(title="Amana Bank — Virtual Assistant") as demo:
    header_html = gr.HTML(HEADER_TEMPLATE.format(api_badge='<span class="dot-online"></span>Checking API...'))

    with gr.Row(elem_classes=["workspace-row"]):
        # Left Light Sidebar
        with gr.Column(scale=1, min_width=280, elem_classes=["amana-sidebar"]):
            with gr.Column():
                gr.HTML('<div class="section-kicker">Quick Actions</div>')
                prompt_buttons = []
                for label, prompt_text in QUICK_ACTIONS:
                    btn = gr.Button(
                        label,
                        variant="secondary",
                        size="sm",
                        elem_classes=["quick-btn"],
                    )
                    prompt_buttons.append((btn, prompt_text))

            with gr.Column():
                gr.HTML(
                    '<div class="compliance-card">'
                    "<strong>On-Premise Inference</strong>"
                    "Runs locally on synthetic retail-banking data. No data leaves this machine."
                    "</div>"
                )
                pii_status = gr.HTML(
                    '<div class="pii-pill pii-clean">PII Guard Active &bull; Ready</div>'
                )
                with gr.Row(elem_classes=["sidebar-actions"]):
                    clear_btn = gr.Button("New Chat", variant="secondary", size="sm", elem_classes=["action-btn"])
                    refresh_btn = gr.Button("Check API", variant="secondary", size="sm", elem_classes=["action-btn"])

        # Main Chat Workspace
        with gr.Column(scale=3, elem_classes=["amana-chat-panel"]):
            chatbot = gr.Chatbot(
                show_label=False,
                placeholder=(
                    "<div style='text-align:center; padding:32px 16px;'>"
                    "<div style='font-size:1.05rem; font-weight:700; color:#4C1D95; margin-bottom:6px;'>"
                    "Welcome to Amana Bank Assistant"
                    "</div>"
                    "<div style='color:#64748B; font-size:0.86rem;'>"
                    "Choose a quick action on the left or ask a banking question below."
                    "</div></div>"
                ),
                elem_classes=["amana-chatbot"],
            )

            with gr.Row(elem_classes=["composer-row"]):
                msg_input = gr.Textbox(
                    placeholder="Ask Amana about cards, accounts, or banking services...",
                    show_label=False,
                    lines=1,
                    max_lines=3,
                    scale=6,
                    container=False,
                    autofocus=True,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, elem_classes=["send-btn"])

            gr.HTML(
                '<div class="disclaimer-bar">'
                "Demo environment only &mdash; do not enter real customer account numbers or personal details."
                "</div>"
            )

    # Event Wiring
    msg_input.submit(respond, [msg_input, chatbot], [msg_input, chatbot, pii_status])
    send_btn.click(respond, [msg_input, chatbot], [msg_input, chatbot, pii_status])
    clear_btn.click(reset_session, None, [chatbot, msg_input, pii_status])
    refresh_btn.click(check_api_health, None, [header_html])
    demo.load(check_api_health, None, [header_html])

    for btn, prompt_text in prompt_buttons:
        btn.click(
            lambda h, p=prompt_text: respond(p, h),
            inputs=[chatbot],
            outputs=[msg_input, chatbot, pii_status],
        )


if __name__ == "__main__":
    demo.launch(
        server_name=settings.ui_host,
        server_port=settings.ui_port,
        theme=AMANA_THEME,
        css=CUSTOM_CSS,
    )