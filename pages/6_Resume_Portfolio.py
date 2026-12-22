"""Resume & Portfolio. All personal details come from config/profile.json - nothing is pre-filled."""
import base64
import html

import streamlit as st

from src import config, utils

utils.setup_page("Resume & Portfolio", "👤")
utils.page_title("About Me & Resume", "Profile details are read from config/profile.json.")

profile = utils.load_profile()
EMPTY = "Not configured yet. Add it in config/profile.json."


def show(label, value):
    st.markdown(f"**{label}:** {html.escape(str(value)) if value else '_' + EMPTY + '_'}")


# ---------------------------------------------------------------- profile --
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader(profile.get("name") or "Your name")
    if profile.get("headline"):
        st.write(profile["headline"])
    else:
        st.caption(EMPTY)
    if profile.get("summary"):
        st.write(profile["summary"])
    show("Education", profile.get("education"))
    show("Location", profile.get("location"))

with right:
    st.markdown("##### Links")
    links = {"GitHub": profile.get("github"), "LinkedIn": profile.get("linkedin"), "Email": profile.get("email")}
    shown = False
    for label, url in links.items():
        if url:
            shown = True
            target = f"mailto:{url}" if label == "Email" else url
            if label == "Email" or url.startswith("http"):
                st.markdown(f"- [{label}]({target})")
    if not shown:
        st.caption(EMPTY)

st.divider()
st.subheader("Skills")
if profile.get("skills"):
    utils.chips(profile["skills"])
else:
    st.caption(EMPTY)

st.subheader("Projects")
projects = profile.get("projects") or []
if projects:
    cols = st.columns(2)
    for i, project in enumerate(projects):
        with cols[i % 2]:
            utils.card(project.get("title", "Untitled"), project.get("description", ""), "📁")
            if str(project.get("link", "")).startswith("http"):
                st.markdown(f"[Open project]({project['link']})")
else:
    st.caption(EMPTY)

st.subheader("About this project")
st.markdown(
    "**Gurgaon Real Estate Intelligence** combines a data-science capstone (listing data → cleaning → feature "
    "engineering → model selection) with a Streamlit app. It predicts prices with a Random Forest pipeline, "
    "explores the market with Plotly, and recommends similar apartment projects with TF-IDF and cosine "
    "similarity. The original notebook logic is preserved in `src/`.")
if profile.get("project_note"):
    st.write(profile["project_note"])

# ----------------------------------------------------------------- resume --
st.divider()
st.subheader("Resume")
st.caption("The uploaded file is kept in memory for this browser session only and is not written to disk or logged, "
           "unless you tick the local-save box below.")

uploaded = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
if uploaded is not None:
    data = uploaded.getvalue()
    valid = data[:5] == b"%PDF-"
    if not valid:
        st.error("This file does not look like a valid PDF.")
    else:
        st.session_state["resume_bytes"] = data
        st.session_state["resume_name"] = uploaded.name

resume = st.session_state.get("resume_bytes")
local_copy = config.PRIVATE_DIR / "resume.pdf"
if resume is None and local_copy.exists():       # previously saved local copy (local runs only)
    resume = local_copy.read_bytes()
    st.session_state["resume_name"] = "resume.pdf"

if resume:
    name = st.session_state.get("resume_name", "resume.pdf")
    try:
        from pypdf import PdfReader
        import io
        pages = len(PdfReader(io.BytesIO(resume)).pages)
        st.success(f"Loaded **{name}** ({pages} page(s)).")
    except Exception:
        st.warning("The PDF loaded, but its pages could not be read. Preview may not work.")

    st.download_button("Download resume", resume, file_name=name, mime="application/pdf", type="primary")

    with st.expander("Preview", expanded=True):
        try:
            st.pdf(resume, height=700)            # available in recent Streamlit versions
        except Exception:
            encoded = base64.b64encode(resume).decode()
            st.markdown(f"<iframe src='data:application/pdf;base64,{encoded}' width='100%' height='700'></iframe>",
                        unsafe_allow_html=True)
            st.caption("If the preview is blank, use the download button.")

    c1, c2 = st.columns(2)
    save_local = c1.checkbox("Save a copy to private/resume.pdf (local runs only, ignored by Git)")
    if save_local:
        config.PRIVATE_DIR.mkdir(exist_ok=True)
        local_copy.write_bytes(resume)
        c1.caption("Saved locally.")
    if c2.button("Remove resume from this session"):
        st.session_state.pop("resume_bytes", None)
        if local_copy.exists():
            local_copy.unlink()
        st.rerun()
else:
    st.info("No resume uploaded yet. Upload a PDF above to preview or download it here.")

with st.expander("Deployment note"):
    st.markdown(
        "On Streamlit Community Cloud the file system is temporary, so uploads last only for the session. "
        "To show a permanent resume on the public site, a download link to a PDF you choose to publish "
        "(for example in a GitHub release) is safer than committing a personal document to the repository.")
