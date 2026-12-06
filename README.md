# Visual Task Factory — Synthetic ChartQA & Telemetry Reasoning Pipeline

Automated pipeline for **Track 2 (Visual Task Factory)** of the Innodata AI Hackathon.

## Problem & Practical Impact
Frontier Vision-Language Models (VLMs) suffer from benchmark contamination on public chart datasets and frequently hallucinate multi-step arithmetic over dense multi-series plots. This factory programmatically synthesizes uncontaminated multi-series telemetry charts paired with **deterministically verified ground-truth Q&A pairs**.

## Pipeline Architecture
1. **`generate_tasks.py`**: Synthesizes high-resolution multi-series line charts (`1200x750`) directly from NumPy arrays across two distinct reasoning families:
   - `temporal_delta_comparison`: Maximum single-interval drop ($Q_2 \rightarrow Q_3$).
   - `multi_step_aggregation`: Highest cumulative 4-quarter sum ($\sum_{i=1}^4 Q_i$).
2. **`validate_tasks.py`**: Independently verifies image integrity/resolution and cross-checks every ground-truth answer directly against raw underlying data arrays (`100%` pass rate).
3. **`evaluate_vlm.py`**: Evaluates multimodal models (supports live `gemini-2.5-flash` via `GEMINI_API_KEY` or offline baseline audit) and logs per-category failure modes.

## Quickstart
```bash
pip install -r requirements.txt
python generate_tasks.py
python validate_tasks.py
python evaluate_vlm.py
```
