# Scoping Paper Review Generation via a LLM powered Reflection Agent

This is an AI-powered paper review assistant that analyzes research papers, generates structured reviews, and iteratively improves them using a reflection-based critique loop.

This project is a work in progress designed to support researchers in quickly evaluating academic papers by providing:
- Summary
- Strengths & Weaknesss
- Methodology critique
- Clarity & novelty assessment
- Suggested improvements

Built as part of my research on LLM-based agents for scholarly workflows and human-AI collaboration.

---

## Features

- Automated academic paper analysis
- Reflection-based iterative review improvement
- Structured peer-review style feedback
- Configurable critique depth and steps
- Supports research workflows (NeurIPS / CHI-style reviews)

---

## Architecture

The system follows a **Generator → Critic → Refiner** loop:
### Components
- **Generator Agent**: Produces initial paper review
- **Reflection Agent**: Critiques the draft review
- **Revision Loop**: Improves review iteratively until quality is high
- **UI (optional)**: Simple interface for inputting paper text and viewing feedback

This design is inspired by self-reflection LLM agents and aligns with research on generative agents for academic evaluation.

---

## Tech Stack

- Python
- LLM API (Groq / OpenAI compatible)
- VS Code
- Markdown rendering
- Optional: Streamlit / simple web UI


