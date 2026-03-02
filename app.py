import os
import re
import json
import pandas as pd
import streamlit as st
from collections import Counter
from dotenv import load_dotenv
from groq import Groq

# ---------------- Config ----------------
FILE_PATH = "D:\Project\Dataset.xlsx"
SHEET_NAME = "Final_df"

#draft model is cheap model for reflection loops to reduce token burn
DRAFT_MODEL = "llama-3.1-8b-instant"
FINAL_MODEL = "llama-3.3-70b-versatile"

BASE_GEN_SYSTEM = """You are a rigorous academic writing assistant.
Write clearly, avoid hallucinations, and ground claims in the provided evidence bundle.
If you receive critique, output ONLY the revised section text.
"""

BASE_REFLECT_SYSTEM = """You are a strict reviewer for an academic review paper section.
If the section is strong and needs no changes, output exactly: <OK>
Otherwise output a short bullet list of concrete improvements focusing on:
- missing coverage given the evidence
- overclaiming / unsupported claims
- structure and clarity
- redundancy
- academic tone
"""

load_dotenv()

# Styling (minimalistic for now)
st.markdown("""
<style>
/* Full dark minimalist theme */
.stApp {
    background-color: #000000;
    color: #ffffff;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

/* Typography */
h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
    font-weight: 600;
}

body, p, span, label, div {
    color: #e6e6e6 !important;
    font-size: 15px;
}

/* Buttons */
.stButton > button {
    background-color: #111111;
    color: #ffffff;
    border: 1px solid #333333;
    border-radius: 8px;
    padding: 0.5rem 1rem;
}
.stButton > button:hover {
    background-color: #1a1a1a;
    border-color: #555555;
}

/* Inputs */
textarea, input, [data-baseweb="select"] {
    background-color: #111111 !important;
    color: #ffffff !important;
    border: 1px solid #333333 !important;
    border-radius: 8px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #0d0d0d;
    border: 1px solid #333333;
    border-radius: 10px;
}

/* Expander */
.streamlit-expanderHeader {
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Helpers ----------------
def require_api_key():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY. Put it in your .env file.")
    return api_key

def split_keywords_cell(cell: str) -> list[str]:
    parts = re.split(r"[;,]", str(cell or ""))
    return [p.strip().lower() for p in parts if p and p.strip()]

@st.cache_data
def load_df():
    df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
    for col in ["Keywords", "Abstract", "Title", "Publication Name", "DOI", "Url"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    df["Publication Year"] = pd.to_numeric(df.get("Publication Year", None), errors="coerce")
    return df

def top_keywords(df: pd.DataFrame, top_n: int = 20) -> list[tuple[str, int]]:
    all_kws = []
    for cell in df["Keywords"]:
        all_kws.extend(split_keywords_cell(cell))
    return Counter(all_kws).most_common(top_n)

def filter_papers(df: pd.DataFrame, selected_keywords: list[str], max_papers: int = 15) -> pd.DataFrame:
    hay = (df["Keywords"].fillna("") + " " + df["Abstract"].fillna("")).str.lower()
    mask = pd.Series(True, index=df.index)
    for kw in selected_keywords:
        mask &= hay.str.contains(kw.lower(), na=False)
    out = df[mask].copy()
    out["abs_len"] = out["Abstract"].str.len()
    out = out.sort_values(by=["abs_len"], ascending=False).head(max_papers)
    return out.drop(columns=["abs_len"])

def build_evidence_bundle(df_subset: pd.DataFrame, max_chars: int = 9000) -> str:
    lines = []
    for _, r in df_subset.iterrows():
        item = f"""- Title: {str(r.get("Title","")).strip()}
  Year: {r.get("Publication Year","")}
  Venue: {str(r.get("Publication Name","")).strip()}
  DOI: {str(r.get("DOI","")).strip()}
  URL: {str(r.get("Url","")).strip()}
  Abstract: {str(r.get("Abstract","")).strip()}
"""
        lines.append(item)

    bundle = "\n".join(lines)
    if len(bundle) > max_chars:
        bundle = bundle[:max_chars] + "\n... [truncated evidence bundle]\n"
    return bundle

# LLM integration happens here. 
def llm_chat(client: Groq, model: str, messages, temperature: float = 0.4) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content

def generate_outline(client: Groq, selected_keywords: list[str], evidence: str, user_instruction: str) -> dict:
    prompt = f"""
Plan an academic review paper.

Focus keywords: {", ".join(selected_keywords)}

User instruction:
{user_instruction}

Evidence bundle (titles+abstracts):
{evidence}

Return ONLY valid JSON:
{{
  "title": "string",
  "sections": [{{"name": "string", "goal": "string"}}]
}}

Make 6–9 sections: Introduction, Methods/Selection Criteria, 3–5 thematic sections, Discussion/Future Work, Conclusion.
"""
    text = llm_chat(
        client,
        model=DRAFT_MODEL,
        messages=[
            {"role": "system", "content": "You are a meticulous research planner who needs to create a research quality scoping review paper. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    ).strip()

    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("Outline generation did not return JSON.")
    return json.loads(m.group(0))
def strip_leading_heading(text: str, section_name: str) -> str:
    t = (text or "").lstrip()

    # removing excess markdown headings
    t = re.sub(r"^(#{1,6}\s+.*\n+)", "", t)
    t = re.sub(rf"^({re.escape(section_name)}\s*\n+)", "", t, flags=re.IGNORECASE)

    return t.lstrip()

def section_prompt(paper_title: str, section_name: str, section_goal: str,
                   selected_keywords: list[str], evidence: str) -> str:
    return f"""
Write the section: "{section_name}" for the review paper titled "{paper_title}".


Section goal:
{section_goal}

Focus keywords: {", ".join(selected_keywords)}

Evidence bundle:
{evidence}

Rules:
Rules:
- Write ONLY the body text for this section.
- DO NOT include the section title or any markdown headings.
- Do not repeat the section name at the beginning.
- Ground claims in the evidence bundle; do not invent citations.
- Use cautious academic language when unsure.
- Also factor in latest research on these keywords if verified citatations exist. 
- Aim for ~200–500 words."""

def critique_section(client: Groq, draft_text: str, user_changes: str, temperature: float) -> str:
    review_prompt = f"""
You are reviewing a draft section of an academic review paper.

Draft section:
{draft_text}

Author requested changes (must consider these in your critique):
{user_changes.strip() if user_changes.strip() else "No specific requests."}

If the draft already satisfies the requested changes and is strong, output exactly: <OK>
Otherwise output concise bullet points that prioritize the requested changes first,
then other improvements (coverage, structure, clarity, academic tone, no overclaims).
"""
    return llm_chat(
        client,
        model=DRAFT_MODEL,
        messages=[
            {"role": "system", "content": BASE_REFLECT_SYSTEM},
            {"role": "user", "content": review_prompt},
        ],
        temperature=temperature,
    )
def revise_section(client: Groq, base_prompt: str, current_text: str, critique: str,
                   user_changes: str, temperature: float) -> str:
    user_note = f"\n\nUser requested changes:\n{user_changes}\n" if user_changes.strip() else ""
    return llm_chat(
        client,
        model=DRAFT_MODEL,
        messages=[
            {"role": "system", "content": BASE_GEN_SYSTEM},
            {"role": "user", "content": base_prompt + user_note},
            {"role": "assistant", "content": current_text},
            {"role": "user", "content": f"Critique:\n{critique}\n\nRevise accordingly. Output ONLY the revised section text."},
        ],
        temperature=temperature,
    )


# ---------------- Streamlit App ----------------
st.set_page_config(page_title="Literature Review Synthesis Tool", layout="wide")
st.title("Literature Review Synthesis Tool")
st.caption("Draft a high quality scoping Paper Review with the help of a LLM Reflection Agent.")

df = load_df()
top20 = top_keywords(df, 20)
options = [k for k, _ in top20]

with st.sidebar:
    st.subheader("Controls")
    selected = st.multiselect("Select up to 3 keywords", options=options)
    max_papers = st.slider("Max evidence papers", 5, 30, 12)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.4)
    user_instruction = st.text_area(
        "Overall instruction (Add your modifications)",
        value="Produce a structured review paper that synthesizes themes, highlights gaps, and proposes future directions.",
        height=120,
    )

    start = st.button("1) Build outline", type="primary", disabled=(len(selected) == 0))

if len(selected) > 3:
    st.warning("Select at most 3 keywords.")
    selected = selected[:3]

# Session state init
for key, default in {
    "client": None,
    "evidence": None,
    "subset": None,
    "outline": None,
    "paper_title": None,
    "sections": None,
    "section_index": 0,
    "section_texts": {},       
    "section_approved": {},    
    "section_critiques": {},   
    "section_baseprompts": {}, 
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Building the outline
if start:
    try:
        api_key = require_api_key()
        st.session_state.client = Groq(api_key=api_key)

        subset = filter_papers(df, selected, max_papers=max_papers)
        st.session_state.subset = subset
        st.session_state.evidence = build_evidence_bundle(subset)
        outline = generate_outline(st.session_state.client, selected, st.session_state.evidence, user_instruction)
        st.session_state.outline = outline
        st.session_state.paper_title = outline.get("title", "Review Paper")
        st.session_state.sections = outline.get("sections", [])
        st.session_state.section_index = 0
        st.session_state.section_texts = {}
        st.session_state.section_approved = {}
        st.session_state.section_critiques = {}
        st.session_state.section_baseprompts = {}

    except Exception as e:
        st.error(str(e))

if st.session_state.outline:
    st.subheader("Evidence papers used")
    st.dataframe(
        st.session_state.subset[["Title", "Publication Year", "Publication Name", "DOI", "Url"]],
        use_container_width=True
    )

    st.subheader("Outline")
    st.json(st.session_state.outline)

    sections = st.session_state.sections or []
    if not sections:
        st.stop()

    idx = st.session_state.section_index
    idx = max(0, min(idx, len(sections) - 1))
    st.session_state.section_index = idx

    sec = sections[idx]
    sec_name = sec.get("name", f"Section {idx+1}")
    sec_goal = sec.get("goal", "")

    st.markdown("---")
    st.subheader(f"Section {idx+1}/{len(sections)}: {sec_name}")
    st.write(sec_goal)

    if sec_name not in st.session_state.section_baseprompts:
        st.session_state.section_baseprompts[sec_name] = section_prompt(
            st.session_state.paper_title,
            sec_name,
            sec_goal,
            selected,
            st.session_state.evidence
        )

    base_prompt = st.session_state.section_baseprompts[sec_name]

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])

    with c1:
        gen_draft = st.button("Generate draft", disabled=(sec_name in st.session_state.section_texts))
    with c2:
        reflect_btn = st.button("Reflect + revise", disabled=(sec_name not in st.session_state.section_texts))
    with c3:
        approve_btn = st.button("Approve section", disabled=(sec_name not in st.session_state.section_texts))
    with c4:
        next_btn = st.button("Next section →", disabled=(idx >= len(sections) - 1))

    prev_btn = st.button("← Previous section", disabled=(idx <= 0))

    # Generate draft
    if gen_draft:
        try:
            draft = llm_chat(
                st.session_state.client,
                model=DRAFT_MODEL,
                messages=[
                    {"role": "system", "content": BASE_GEN_SYSTEM},
                    {"role": "user", "content": base_prompt},
                ],
                temperature=temperature,
            )
            st.session_state.section_texts[sec_name] = strip_leading_heading(draft, sec_name)
            st.session_state.section_approved[sec_name] = False
        except Exception as e:
            st.error(str(e))

    # User edits + change requests
    if sec_name in st.session_state.section_texts:
        st.markdown("#### Edit this section (your edits are what get approved)")
        edited = st.text_area(
            "Section text",
            value=st.session_state.section_texts[sec_name],
            height=320,
            key=f"edit_{sec_name}"
        )
        st.session_state.section_texts[sec_name] = edited

        user_changes = st.text_area(
            "Optional: tell the reviewer what to change (fed into the LLM Agent's reflection loop)",
            value="",
            height=90,
            key=f"changes_{sec_name}"
        )

        # Reflect + revise
        if reflect_btn:
            try:
                current = st.session_state.section_texts[sec_name]
                critique = critique_section(st.session_state.client,draft_text=current,user_changes=user_changes,temperature=temperature)
                st.session_state.section_critiques[sec_name] = critique

                if "<OK>" not in critique:
                    revised = revise_section(
                        st.session_state.client,
                        base_prompt=base_prompt,
                        current_text=current,
                        critique=critique,
                        user_changes=user_changes,
                        temperature=temperature
                    )
                    st.session_state.section_texts[sec_name] = revised
                    st.session_state.section_approved[sec_name] = False
                # If <OK>, keep current text; user can still edit and approve.
            except Exception as e:
                st.error(str(e))

        # show last critique (if any)
        if sec_name in st.session_state.section_critiques:
            st.markdown("#### Latest critique")
            st.write(st.session_state.section_critiques[sec_name])

        # approve section
        if approve_btn:
            st.session_state.section_approved[sec_name] = True
            st.success(f"Approved: {sec_name}")

    if next_btn:
        st.session_state.section_index = min(len(sections) - 1, idx + 1)
        st.rerun()
    if prev_btn:
        st.session_state.section_index = max(0, idx - 1)
        st.rerun()

    # final assembly of paper
    st.markdown("---")
    st.subheader("Assembled paper (approved sections marked)")

    assembled = [f"# {st.session_state.paper_title}\n"]
    for s in sections:
        name = s.get("name", "Section")
        text = st.session_state.section_texts.get(name, "")
        approved = st.session_state.section_approved.get(name, False)
        badge = " ✅" if approved else " (draft)"
        if text:
            assembled.append(f"## {name}{badge}\n\n{text}\n")
        else:
            assembled.append(f"## {name} (Awaiting generation)\n")

    final_paper_md = "\n".join(assembled)
    st.markdown(final_paper_md)

    st.download_button(
        "Download Markdown",
        data=final_paper_md.encode("utf-8"),
        file_name="review_paper.md",
        mime="text/markdown",
    )

    # Optional: final polish pass once (uses bigger model)
    st.markdown("---")
    if st.button("Optional: Final polish (one pass)", type="secondary"):
        try:
            client = st.session_state.client
            prompt = f"""Polish this academic review paper for clarity and cohesion.
Do not add new claims beyond the text.
Return Markdown.

{final_paper_md}
"""
            polished = llm_chat(
                client,
                model=FINAL_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert academic editor."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            st.subheader("Polished version")
            st.markdown(polished)
            st.download_button(
                "Download polished Markdown",
                data=polished.encode("utf-8"),
                file_name="review_paper_polished.md",
                mime="text/markdown",
            )
        except Exception as e:
            st.error(str(e))