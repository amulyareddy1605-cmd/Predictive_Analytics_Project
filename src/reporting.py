import pandas as pd
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from pptx import Presentation
from pptx.util import Inches


def save_cleaned_dataset(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def export_forecast(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)


def generate_pdf_report(path: str, summary: str, dataset_info: dict, model_scores: dict):
    c = canvas.Canvas(path, pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, height - 60, "Sales Forecasting Project Report")
    c.setFont("Helvetica", 12)
    c.drawString(40, height - 90, "Project overview and business insights")
    c.drawString(40, height - 120, "")
    c.drawString(40, height - 140, "Summary:")
    text = c.beginText(40, height - 160)
    text.textLines(summary)
    c.drawText(text)
    c.drawString(40, height - 320, "Dataset summary:")
    y = height - 340
    for key, value in dataset_info.items():
        c.drawString(40, y, f"{key}: {value}")
        y -= 20
    c.drawString(40, y - 10, "Model evaluation scores:")
    y -= 30
    for model, scores in model_scores.items():
        c.drawString(40, y, f"{model}: {scores}")
        y -= 20
    c.save()


def generate_presentation(path: str, title: str, slides: list):
    prs = Presentation()
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    slide.shapes.title.text = title
    slide.placeholders[1].text = "Predictive Analytics Sales Forecasting Project"

    for heading, content in slides:
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        slide.shapes.title.text = heading
        slide.placeholders[1].text = content

    prs.save(path)
