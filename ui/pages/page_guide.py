import streamlit as st
from pathlib import Path

def render_guide_page():
    st.markdown("<h1 class='main-title'>📖 System Pipeline Guide</h1>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Detailed document describing the processing pipeline, algorithmic structure, and mathematical parameters of the system.</div>", unsafe_allow_html=True)

    # Use PROJECT_DESCRIPTION.md as the main guide
    pipeline_file = Path(__file__).parent.parent.parent / "PROJECT_DESCRIPTION.md"
    if pipeline_file.exists():
        with open(pipeline_file, "r", encoding="utf-8") as f:
            readme_text = f.read()
        st.markdown(readme_text)
    else:
        st.error("⚠️ Document file `PROJECT_DESCRIPTION.md` not found!")
