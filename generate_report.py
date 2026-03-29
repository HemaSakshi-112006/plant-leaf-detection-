# generate_report.py

import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import io
import matplotlib.pyplot as plt

def generate_pdf_report(plant, disease, status, confidence, severity, leaf_image, disease_info=None, logo_image=None):
    """
    Generate a professional PDF report for plant disease prediction and provide Streamlit download.
    
    Args:
        plant (str): Plant name
        disease (str): Disease name
        status (str): Healthy/Diseased
        confidence (float): Model confidence in %
        severity (str): Severity level
        leaf_image (PIL.Image): Uploaded leaf image
        disease_info (dict, optional): Dictionary containing disease info
        logo_image (PIL.Image, optional): Optional logo image
    """
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50

    # Logo
    if logo_image:
        c.drawImage(ImageReader(logo_image), 40, y-80, width=100, preserveAspectRatio=True)

    # Title
    c.setFont("Helvetica-Bold", 24)
    c.drawCentredString(width/2, y, "Plant Disease Detection Report")
    y -= 50

    # Leaf image
    if leaf_image:
        c.drawImage(ImageReader(leaf_image), 50, y-250, width=200, height=200)

    # Prediction summary
    x_text = 300
    y_text = y - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(x_text, y_text, "Prediction Summary:")
    c.setFont("Helvetica", 12)
    y_text -= 20
    c.drawString(x_text, y_text, f"Plant: {plant}")
    y_text -= 20
    c.drawString(x_text, y_text, f"Disease: {disease}")
    y_text -= 20
    c.drawString(x_text, y_text, f"Status: {status}")
    y_text -= 20
    c.drawString(x_text, y_text, f"Confidence: {confidence:.2f}%")
    y_text -= 20
    c.drawString(x_text, y_text, f"Severity: {severity}")

    # Disease info
    if disease_info:
        y_text -= 30
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y_text, "Disease Information:")
        c.setFont("Helvetica", 12)
        info = disease_info
        y_text -= 20
        c.drawString(50, y_text, "Description: " + info.get("description","N/A"))
        y_text -= 20
        c.drawString(50, y_text, "Symptoms: " + info.get("symptoms","N/A"))
        y_text -= 20
        c.drawString(50, y_text, "Precautions: " + info.get("precautions","N/A"))
        y_text -= 20
        c.drawString(50, y_text, "Treatment: " + info.get("treatment","N/A"))
        y_text -= 20
        c.drawString(50, y_text, "Causing Agent: " + info.get("pathogen","N/A"))
        y_text -= 20
        c.drawString(50, y_text, "Mode of Transmission: " + info.get("mode_of_transmission","N/A"))

    # Confidence bar chart
    fig, ax = plt.subplots(figsize=(4,1))
    ax.barh(["Confidence"], [confidence], color="green" if confidence > 75 else "orange" if confidence > 50 else "red")
    ax.set_xlim(0,100)
    ax.set_xlabel("%")
    ax.set_title("Prediction Confidence")
    plt.tight_layout()
    chart_buffer = io.BytesIO()
    plt.savefig(chart_buffer, format='PNG')
    plt.close(fig)
    chart_buffer.seek(0)
    c.drawImage(ImageReader(chart_buffer), 50, 50, width=300, height=50)

    # Watermark
    c.setFont("Helvetica-Oblique", 40)
    c.setFillAlpha(0.1)
    c.drawCentredString(width/2, height/2, "AI-Powered Plant Disease Detector")

    # Footer
    c.setFont("Helvetica", 10)
    c.setFillAlpha(1)
    c.drawCentredString(width/2, 30, "© 2025 Plant Disease Detection System | Hema Sakshi S & Team")

    c.save()
    buffer.seek(0)

    # Streamlit download button
    st.download_button(
        label="📄 Download PDF Report",
        data=buffer,
        file_name=f"{plant}_{disease}_report.pdf",
        mime="application/pdf"
    )
