#!/usr/bin/env python3
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
import pandas as pd

def push_metrics(results_file, gateway_url):
    df = pd.read_csv(results_file)

    registry = CollectorRegistry()
    g_quality = Gauge("genai_quality_score", "Quality Score", registry=registry)
    g_hallucination = Gauge("genai_hallucination", "Hallucination Rate", registry=registry)

    g_quality.set(df["correctness"].mean())
    g_hallucination.set(df["hallucination_score"].mean())

    push_to_gateway(gateway_url, job="genai_eval", registry=registry)

def generate_pdf_report(csv_file, output_file):

    df = pd.read_csv(csv_file)

    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("GenAI Quality Evaluation Report", styles['Title']))
    elements.append(Spacer(1, 20))

    summary = [
        ["Metric", "Average Score"],
        ["ROUGE-L", round(df["rougeL"].mean(), 3)],
        ["BLEU", round(df["bleu"].mean(), 3)],
        ["BERTScore", round(df["bertscore_f1"].mean(), 3)],
        ["Correctness", round(df["judge_correctness"].mean(), 3)],
        ["Relevance", round(df["judge_relevance"].mean(), 3)],
        ["Hallucination", round(df["hallucination"].mean(), 3)],
    ]
    table = Table(summary)

    elements.append(table)
    elements.append(Spacer(1, 30))

    elements.append(
        Paragraph(
            f"Total Evaluations: {len(df)}",
            styles['Normal']
        )
    )

    doc = SimpleDocTemplate(output_file)
    doc.build(elements)
