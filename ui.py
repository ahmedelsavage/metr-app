import html
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="metr - Contract Analysis", page_icon="⚖️", layout="wide")

# ----------------------------------------------------------------------------
# Styling (CSS only - no extra packages, no config files)
# Palette: ink #1B2A41 | page #F4F5F7 | accent #0F766E | risk #B42318 | safe #067647
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root { color-scheme: light; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: #F4F5F7;
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1000px; padding-top: 1.6rem; padding-bottom: 4rem; }

.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3 {
    color: #1B2A41;
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;
}

/* ---------- header ---------- */
.hero {
    background: #1B2A41;
    border-radius: 18px;
    padding: 2rem 2.2rem 1.8rem 2.2rem;
    margin-bottom: 1.4rem;
}
.brand { display: flex; align-items: center; gap: .65rem; }
.stApp .hero .hero-title { color: #FFFFFF; font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -.3px; line-height: 1; }
.stApp .hero .hero-line { color: #FFFFFF; font-size: 1.75rem; font-weight: 600; line-height: 1.35; margin: 1.3rem 0 0 0; max-width: 640px; }
.stApp .hero .hero-sub { color: #C3CEDF; font-size: 1rem; margin: .6rem 0 0 0; max-width: 620px; line-height: 1.65; }
.hero-gauge { display: flex; gap: 4px; margin-top: 1.3rem; max-width: 260px; }
.hero-gauge div { height: 6px; flex: 1; border-radius: 3px; }

.brand-icon { font-size: 1.6rem; line-height: 1; }

.site-foot { text-align: center; color: #6B7689; font-size: .88rem; margin-top: 3rem; }
.site-foot .hero-gauge { margin: .8rem auto 0 auto; max-width: 120px; }

/* ---------- tabs ---------- */
[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #DDE1E8; }
button[data-baseweb="tab"] { padding: .6rem 0; background: transparent; }
button[data-baseweb="tab"] p { font-size: 1.02rem; font-weight: 500; color: #5B6678; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #0F766E; font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: #0F766E; height: 3px; }
[data-baseweb="tab-border"] { display: none; }

/* ---------- input card ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E1E5EB;
    border-radius: 16px;
    padding: .5rem .6rem;
}

/* radio as pills */
[data-testid="stRadio"] > div { gap: .5rem; }
[data-testid="stRadio"] label {
    background: #F4F5F7; border: 1px solid #DDE1E8; border-radius: 999px;
    padding: .3rem 1rem; cursor: pointer;
}
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label:has(input:checked) { background: #1B2A41; border-color: #1B2A41; }
.stApp [data-testid="stRadio"] label:has(input:checked) p { color: #FFFFFF; }

/* text inputs */
[data-baseweb="textarea"], [data-baseweb="input"] {
    background: #FFFFFF !important; border: 1px solid #CBD2DC !important; border-radius: 12px !important;
}
[data-baseweb="base-input"] {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
[data-baseweb="textarea"]:focus-within, [data-baseweb="input"]:focus-within {
    border-color: #0F766E !important; box-shadow: 0 0 0 3px rgba(15,118,110,.15) !important;
}
textarea, input { color: #1B2A41 !important; -webkit-text-fill-color: #1B2A41 !important; background: transparent !important; }
textarea::placeholder, input::placeholder { color: #8A94A6 !important; -webkit-text-fill-color: #8A94A6 !important; }

/* file uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #F8FAFB; border: 2px dashed #B8C1CE; border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"] *  { color: #3C4A5E !important; }
[data-testid="stFileUploaderDropzone"] button { background: #FFFFFF; border: 1px solid #CBD2DC; border-radius: 10px; }

/* buttons */
[data-testid="baseButton-primary"], button[kind="primary"] {
    background: #0F766E; border: none; border-radius: 12px; padding: .55rem 1.8rem; font-weight: 600;
}
[data-testid="baseButton-primary"]:hover, button[kind="primary"]:hover { background: #0B5E58; }
.stApp [data-testid="baseButton-primary"] p, .stApp button[kind="primary"] p { color: #FFFFFF; font-weight: 600; }

/* ---------- result cards ---------- */
.card {
    background: #FFFFFF; border: 1px solid #E1E5EB; border-radius: 14px;
    padding: 1.1rem 1.3rem; margin: .7rem 0; color: #1B2A41; line-height: 1.75;
}
.card-title { font-size: 1.15rem; font-weight: 600; margin: 1.6rem 0 .3rem 0; color: #1B2A41; }
.lbl { font-size: .85rem; color: #6B7689; margin-bottom: .15rem; font-weight: 500; }

.verdict { border-radius: 16px; padding: 1.3rem 1.5rem; margin: 1rem 0; color: #1B2A41; }
.v-safe  { background: #ECFDF3; border: 1px solid #A6E9C4; }
.v-risky { background: #FEF3F2; border: 1px solid #FDC9C4; }
.v-head { display: flex; align-items: baseline; gap: .8rem; flex-wrap: wrap; }
.v-title { font-size: 1.9rem; font-weight: 700; margin: 0; }
.v-safe .v-title { color: #067647; }
.v-risky .v-title { color: #B42318; }
.v-count { font-size: .95rem; color: #5B6678; }
.gauge { position: relative; height: 8px; border-radius: 4px; margin: .9rem 0 1rem 0; max-width: 320px;
         background: linear-gradient(90deg, #12B76A 0%, #F5B400 50%, #D92D20 100%); }
.gauge-pin { position: absolute; top: -5px; width: 6px; height: 18px; border-radius: 3px; background: #1B2A41; border: 2px solid #FFFFFF; }
.v-advice { font-size: 1rem; }

.risk { background: #FFFFFF; border: 1px solid #E1E5EB; border-left: 5px solid #D92D20;
        border-radius: 12px; padding: 1rem 1.3rem; margin: .7rem 0; color: #1B2A41; line-height: 1.75; }
.risk .clause { background: #F4F5F7; border-radius: 8px; padding: .55rem .8rem; margin-bottom: .7rem; font-weight: 500; }
.chip { display: inline-block; background: #E6F4F2; color: #0B5E58; border-radius: 999px;
        padding: .15rem .8rem; font-size: .88rem; margin-top: .3rem; }
.chip-score { background: #EEF1F6; color: #3C4A5E; margin-inline-start: .4rem; }

.law { font-weight: 600; margin-bottom: .3rem; }
.txt { white-space: normal; }
.empty { color: #6B7689; padding: .4rem 0; }

/* ---------- legal sources (RAG context) ---------- */
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #E1E5EB; border-radius: 14px; }
[data-testid="stExpander"] summary p { font-weight: 600; }
.src { border-top: 1px solid #EDF0F4; padding: .85rem .2rem; color: #1B2A41; }
.src:first-child { border-top: none; }
.src-head { display: flex; justify-content: space-between; align-items: center; gap: .8rem; margin-bottom: .35rem; }
.src-name { font-weight: 600; font-size: .98rem; }
.src-score { background: #EEF1F6; color: #3C4A5E; border-radius: 999px; padding: .08rem .65rem; font-size: .82rem; white-space: nowrap; }
.src-text { font-size: .92rem; line-height: 1.7; color: #3C4A5E; max-height: 7.5rem; overflow-y: auto; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def esc(value) -> str:
    """Escape text coming from the API and keep line breaks (single-line HTML)."""
    return html.escape("" if value is None else str(value)).replace("\r", "").replace("\n", "<br>")


def render_verdict(analysis: dict) -> None:
    is_safe = analysis.get("verdict", "") == "safe"
    risks = analysis.get("risks", []) or []
    cls = "v-safe" if is_safe else "v-risky"
    title = "Safe" if is_safe else "Risky"
    pin_left = "4%" if is_safe else "92%"
    count = "" if is_safe else f'<div class="v-count">{len(risks)} risky clause(s) found</div>'
    advice = esc(analysis.get("advice", ""))
    st.markdown(
        f'<div class="verdict {cls}">'
        f'<div class="v-head"><div class="v-title">{title}</div>{count}</div>'
        f'<div class="gauge"><div class="gauge-pin" style="left:{pin_left}"></div></div>'
        f'<div class="v-advice" dir="auto"><b>Advice:</b> {advice}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_summary(summary) -> None:
    st.markdown('<div class="card-title">Summary</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card" dir="auto">{esc(summary)}</div>', unsafe_allow_html=True)


def render_risks(risks: list) -> None:
    st.markdown('<div class="card-title">Risks</div>', unsafe_allow_html=True)
    for r in risks:
        ref = esc(r.get("legal_reference", "N/A"))
        st.markdown(
            '<div class="risk">'
            '<div class="lbl">Clause</div>'
            f'<div class="clause" dir="auto">{esc(r.get("clause"))}</div>'
            '<div class="lbl">Reason</div>'
            f'<div dir="auto">{esc(r.get("reason"))}</div>'
            f'<div class="chip" dir="auto">Reference: {ref}</div>'
            "</div>",
            unsafe_allow_html=True,
        )


def render_chunk(c: dict) -> None:
    law = esc(c.get("law_name"))
    article = esc(c.get("article_number", ""))
    score = round(c.get("score", 0), 2)
    st.markdown(
        '<div class="card">'
        f'<div class="law" dir="auto">{law} - Article {article}</div>'
        f'<div class="txt" dir="auto">{esc(c.get("text"))}</div>'
        f'<div class="chip chip-score">Score: {score}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_sources(chunks: list) -> None:
    """Compact list of the legal sources the analysis was based on."""
    rows = []
    for c in chunks:
        name = esc(c.get("law_name"))
        article = c.get("article_number", "")
        title = f"{name} - Article {esc(article)}" if article not in ("", None) else name
        score = round(c.get("score", 0), 2)
        rows.append(
            '<div class="src">'
            f'<div class="src-head"><div class="src-name" dir="auto">{title}</div>'
            f'<div class="src-score">{score}</div></div>'
            f'<div class="src-text" dir="auto">{esc(c.get("text"))}</div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    '<div class="brand"><div class="brand-icon">⚖️</div>'
    '<div class="hero-title">metr</div></div>'
    '<div class="hero-line">Contract analysis in Arabic, trained on Egyptian law.</div>'
    '<div class="hero-sub">Paste a contract or upload it as a PDF or image. '
    "metr flags risky clauses and backs every finding with legal references.</div>"
    '<div class="hero-gauge">'
    '<div style="background:#12B76A"></div><div style="background:#F5B400"></div><div style="background:#D92D20"></div>'
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Analyze Contract", "Legal Search"])

# ----------------------------------------------------------------------------
# Tab 1 - Analyze
# ----------------------------------------------------------------------------
with tab1:
    with st.container(border=True):
        input_type = st.radio("Input method:", ["Text", "File Upload"], horizontal=True, label_visibility="collapsed")

        contract_text = ""
        uploaded_file = None

        if input_type == "Text":
            contract_text = st.text_area("Contract text:", height=220, placeholder="Paste the contract text here")
        else:
            uploaded_file = st.file_uploader("Upload file", type=["pdf", "png", "jpg", "jpeg"])

        analyze_clicked = st.button("Analyze", type="primary")

    if analyze_clicked:
        with st.spinner("Analyzing..."):
            files = None
            data = {"language": "ar", "limit_per_clause": 5}

            if input_type == "Text" and contract_text.strip():
                data["text"] = contract_text
            elif input_type == "File Upload" and uploaded_file is not None:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            else:
                st.error("Please provide text or upload a file.")
                st.stop()

            try:
                resp = requests.post(f"{API_URL}/analyze", data=data, files=files)
                if resp.status_code == 200:
                    result = resp.json()
                    analysis = result.get("analysis", {})

                    render_verdict(analysis)
                    render_summary(analysis.get("summary", ""))

                    risks = analysis.get("risks", [])
                    if risks:
                        render_risks(risks)

                    legal_context = result.get("legal_context", []) or []
                    with st.expander(f"Legal sources used ({len(legal_context)})"):
                        if legal_context:
                            render_sources(legal_context)
                        else:
                            st.markdown('<div class="empty">No legal sources were retrieved.</div>', unsafe_allow_html=True)
                else:
                    st.error(f"Server error: {resp.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

# ----------------------------------------------------------------------------
# Tab 2 - Search
# ----------------------------------------------------------------------------
with tab2:
    with st.container(border=True):
        query = st.text_input("Search query:", placeholder="Search the legal sources")
        search_clicked = st.button("Search", type="primary")

    if search_clicked:
        if not query.strip():
            st.error("Please enter a search query.")
            st.stop()
        with st.spinner("Searching..."):
            try:
                resp = requests.post(f"{API_URL}/search", data={"query": query, "limit": 5})
                if resp.status_code == 200:
                    chunks = resp.json()
                    if not chunks:
                        st.markdown('<div class="empty">No results. Try different wording.</div>', unsafe_allow_html=True)
                    for c in chunks:
                        render_chunk(c)
                else:
                    st.error("Search error.")
            except Exception as e:
                st.error(f"Connection failed: {e}")

# ----------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="site-foot">metr - Arabic contract analysis, built on Egyptian law'
    '<div class="hero-gauge">'
    '<div style="background:#12B76A"></div><div style="background:#F5B400"></div><div style="background:#D92D20"></div>'
    "</div></div>",
    unsafe_allow_html=True,
)
