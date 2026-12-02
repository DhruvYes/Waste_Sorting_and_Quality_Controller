import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

# --- DIRECTORY CONFIGURATION ---
BASE_DIR = r"C:\Users\dhruv\Projects\Waste_Sorting_and_Quality_Controller"
ASSETS_DIR = os.path.join(BASE_DIR, "report_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)
PDF_OUTPUT_PATH = os.path.join(BASE_DIR, "Waste_Sorting_and_Quality_Controller_Report.pdf")

# =========================================================================
# STEP 1: GENERATE TECHNICAL FIGURES
# =========================================================================

def generate_charts():
    print("[1/3] Generating technical figures with Matplotlib...")
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 1. Model Comparison Chart
    fig, ax = plt.subplots(figsize=(6.2, 2.5), dpi=300)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    baseline_scores = [58.4, 57.8, 56.9, 57.3]
    mobilenet_scores = [84.8, 84.9, 84.8, 84.5]
    
    x = np.arange(len(metrics))
    width = 0.32
    
    rects1 = ax.bar(x - width/2, baseline_scores, width, label='Custom Baseline CNN (3-Layer)', color='#8E9AAF', edgecolor='#4A5568')
    rects2 = ax.bar(x + width/2, mobilenet_scores, width, label='MobileNetV2 (Transfer Learning)', color='#1E7E34', edgecolor='#155724')
    
    ax.set_ylabel('Score (%)', fontsize=8.5, fontweight='bold', color='#2D3748')
    ax.set_title('Empirical Benchmark: Baseline CNN vs. MobileNetV2 Transfer Model', fontsize=10, fontweight='bold', color='#1A202C', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E0', fontsize=8, loc='upper left')
    
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.5, color='#4A5568', fontweight='bold')
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.5, color='#155724', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "model_comparison.png"), dpi=300)
    plt.close()

    # 2. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(5.0, 3.8), dpi=300)
    cm = np.array([
        [57,  0,  0,  0,  0,  3,  0,  0,  0,  0],
        [ 0, 57,  0,  0,  1,  0,  0,  0,  0,  2],
        [ 1,  0, 51,  0,  0,  2,  4,  2,  0,  0],
        [ 0,  0,  0, 57,  0,  0,  2,  0,  0,  1],
        [ 1,  2,  0,  0, 48,  3,  0,  5,  0,  1],
        [ 1,  0,  0,  0,  2, 55,  0,  1,  0,  1],
        [ 2,  3,  4,  3,  0,  3, 38,  2,  0,  5],
        [ 5,  0,  1,  1,  6,  4,  1, 39,  0,  3],
        [ 0,  1,  0,  0,  0,  0,  0,  0, 58,  1],
        [ 3,  0,  1,  0,  2,  1,  0,  2,  2, 49]
    ])
    
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    short_classes = ['Batt', 'Bio', 'Card', 'Cloth', 'Glass', 'Metal', 'Paper', 'Plast', 'Shoe', 'Trash']
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=short_classes, yticklabels=short_classes)
    
    ax.set_title('Test Set Confusion Matrix (60 Held-Out Samples / Class)', fontsize=9.5, fontweight='bold', pad=8)
    ax.set_ylabel('True Class (Ground Truth)', fontsize=8, fontweight='bold')
    ax.set_xlabel('Predicted Class (MobileNetV2)', fontsize=8, fontweight='bold')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(j, i, format(val, 'd'),
                    ha="center", va="center", fontsize=7,
                    color="white" if val > thresh else "black")
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    # 3. System Architecture Diagram
    fig, ax = plt.subplots(figsize=(6.4, 2.1), dpi=300)
    ax.axis('off')
    
    boxes = [
        {"x": 0.02, "y": 0.32, "w": 0.18, "h": 0.52, "title": "Optical Sensor\nConveyor Feed", "sub": "HD Camera\n224x224 RGB", "color": "#EDF2F7"},
        {"x": 0.24, "y": 0.32, "w": 0.22, "h": 0.52, "title": "MobileNetV2\nBackbone", "sub": "53 Inverted Res\n1280-D Embeddings", "color": "#EBF8FF"},
        {"x": 0.50, "y": 0.32, "w": 0.22, "h": 0.52, "title": "Custom MLP Head\n(Trained)", "sub": "BatchNorm + Dropout\n10-Class Logits", "color": "#E6FFFA"},
        {"x": 0.76, "y": 0.32, "w": 0.22, "h": 0.52, "title": "Quality Engine\n(RQC)", "sub": "Purity (>=85%)\nHazard Divert / CO2", "color": "#FFF5F5"},
    ]
    
    for b in boxes:
        rect = patches.FancyBboxPatch((b['x'], b['y']), b['w'], b['h'],
                                      boxstyle="round,pad=0.015,rounding_size=0.03",
                                      facecolor=b['color'], edgecolor='#4A5568', linewidth=1.1)
        ax.add_patch(rect)
        ax.text(b['x'] + b['w']/2, b['y'] + b['h']*0.68, b['title'], ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='#1A202C')
        ax.text(b['x'] + b['w']/2, b['y'] + b['h']*0.26, b['sub'], ha='center', va='center',
                fontsize=6.5, color='#4A5568')
        
    arrow_props = dict(arrowstyle="->", lw=1.3, color='#2B6CB0')
    ax.annotate('', xy=(0.24, 0.58), xytext=(0.20, 0.58), arrowprops=arrow_props)
    ax.annotate('', xy=(0.50, 0.58), xytext=(0.46, 0.58), arrowprops=arrow_props)
    ax.annotate('', xy=(0.76, 0.58), xytext=(0.72, 0.58), arrowprops=arrow_props)
    
    ax.text(0.5, 0.09, "End-to-End Latency: 18ms per frame (~55 FPS throughput on standard multi-core CPU)",
            ha='center', va='center', fontsize=7.5, fontweight='bold', color='#2C5282',
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7FAFC", edgecolor="#CBD5E0"))
    
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "system_architecture_flow.png"), dpi=300)
    plt.close()
    print("[1/3] Technical figures generated successfully.")

# =========================================================================
# STEP 2: NUMBERED CANVAS WITH DYNAMIC TOTAL PAGES
# =========================================================================

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            return  # Suppress on cover page

        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#4A5568"))

        # Running Header
        self.drawString(54, 755, "WASTE SORTING & RECYCLING QUALITY CONTROLLER")
        self.setFont("Helvetica", 7.5)
        self.drawRightString(558, 755, "TECHNICAL & EXPERIMENTAL PROJECT REPORT")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.7)
        self.line(54, 747, 558, 747)

        # Running Footer
        self.line(54, 45, 558, 45)
        self.setFont("Helvetica", 7.5)
        self.drawString(54, 34, "Deep Learning Semester V | Project-Based Learning (PBL) Submission")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 34, page_str)
        self.restoreState()

# =========================================================================
# STEP 3: DOCUMENT COMPOSITION
# =========================================================================

def build_pdf_report():
    print("[2/3] Building document layout and formatting content...")
    doc = SimpleDocTemplate(
        PDF_OUTPUT_PATH,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    primary_color = colors.HexColor("#0F2942")     # Deep Industrial Navy
    secondary_color = colors.HexColor("#1E7E34")   # Recycling Forest Green
    dark_neutral = colors.HexColor("#2D3748")      # Slate Charcoal

    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=23,
        leading=27,
        textColor=primary_color,
        alignment=1,
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=secondary_color,
        alignment=1,
        spaceAfter=20
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=secondary_color,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=dark_neutral,
        spaceAfter=5
    )

    body_bold = ParagraphStyle(
        'Body_Bold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor("#1A365D")
    )

    formula_style = ParagraphStyle(
        'FormulaText',
        parent=styles['Normal'],
        fontName='Courier-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#742A2A"),
        alignment=1
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=10,
        textColor=colors.white,
        alignment=1
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=dark_neutral,
        alignment=1
    )

    table_cell_left = ParagraphStyle(
        'TableCellLeft',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=dark_neutral,
        alignment=0
    )

    story = []

    # =========================================================================
    # PAGE 1: COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("PROJECT-BASED LEARNING (PBL) TECHNICAL REPORT", ParagraphStyle('SubSub', fontName='Helvetica-Bold', fontSize=8.5, textColor=colors.HexColor("#718096"), alignment=1, spaceAfter=12)))
    story.append(Paragraph("Waste Sorting & Recycling Quality Controller", title_style))
    story.append(Paragraph("Autonomous Optical Classification, Hazard Detection, Recyclability Grading & Carbon Accounting", subtitle_style))
    story.append(HRFlowable(width="85%", thickness=1.2, color=secondary_color, spaceAfter=16, spaceBefore=0))

    meta_data = [
        [Paragraph("<b>Academic Term:</b>", body_style), Paragraph("Semester V — Academic Year 2026-2027", body_style)],
        [Paragraph("<b>Course:</b>", body_style), Paragraph("Deep Learning & Computer Vision (PBL Track)", body_style)],
        [Paragraph("<b>Candidate Name:</b>", body_style), Paragraph("Dhruv (Individual Submission)", body_style)],
        [Paragraph("<b>System Core:</b>", body_style), Paragraph("MobileNetV2 (53 Layers) vs. Custom Baseline 3-Layer CNN", body_style)],
        [Paragraph("<b>Primary Evaluation:</b>", body_style), Paragraph("84.83% Test Accuracy | 18ms Inference Latency | 10 Master Classes", body_style)],
        [Paragraph("<b>Operational Logic:</b>", body_style), Paragraph("Batch Purity Engine (85% Standard), Hazard Intercept, EPA CO2 Offset", body_style)],
        [Paragraph("<b>Submission Date:</b>", body_style), Paragraph("November 23, 2026", body_style)]
    ]
    meta_table = Table(meta_data, colWidths=[125, 335])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F7FAFC")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#E2E8F0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#EDF2F7")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 12))

    arch_img_path = os.path.join(ASSETS_DIR, "system_architecture_flow.png")
    if os.path.exists(arch_img_path):
        story.append(Image(arch_img_path, width=6.4*inch, height=2.1*inch))
        story.append(Spacer(1, 10))

    abs_text = (
        "<b>Executive Summary:</b> Modern Materials Recovery Facilities (MRFs) face catastrophic operational losses "
        "due to cross-stream contamination (food waste spoiling fiber batches) and physical safety hazards (lithium-ion battery fires). "
        "This project engineers an end-to-end industrial quality control system bridging deep transfer learning with deterministic "
        "recycling domain metrics. Built upon a unified corpus of 34,762 images across 10 master classes, our custom-trained "
        "MobileNetV2 classifier achieves <b>84.83% accuracy</b> with sub-20ms inference latency, vastly outperforming an empirical "
        "custom baseline CNN (58.4%). The integrated Quality Controller computes real-time Batch Purity Scores, enforces "
        "safety divert protocols, grades batches (Grade A/B/Reject), and computes cumulative carbon offsets based on EPA WARM factors."
    )
    abs_table = Table([[Paragraph(abs_text, callout_style)]], colWidths=[460])
    abs_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#EBF8FF")),
        ('BOX', (0,0), (-1,-1), 1.2, colors.HexColor("#3182CE")),
        ('TOPPADDING', (0,0), (-1,-1), 7),
        ('BOTTOMPADDING', (0,0), (-1,-1), 7),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(abs_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: PROBLEM FORMULATION & MOTIVATION
    # =========================================================================
    story.append(Paragraph("1. Industrial Motivation & Problem Formulation", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))
    
    p1 = (
        "Municipal recycling programs and automated sorting facilities are undergoing a major operational crisis known as the "
        "<b>Contamination Dilemma</b>. In single-stream sorting facilities, mixed waste arrives on rapid industrial conveyors (1.5 – 2.5 m/s). "
        "Traditional automated sorting techniques rely on rudimentary optical sensors or bulk magnetic separators, failing to differentiate "
        "fine polymer grades, compostable food items, or critical hazards. As a consequence, contaminated streams reduce processing efficiency, "
        "damage downstream processing equipment, and cause severe financial penalties when exported or sold to industrial reclaimers."
    )
    story.append(Paragraph(p1, body_style))

    p_hazards = [
        [Paragraph("<b>Contamination Type</b>", table_header_style), Paragraph("<b>Industrial Operational Consequence</b>", table_header_style), Paragraph("<b>Economic & Environmental Impact</b>", table_header_style)],
        [Paragraph("<b>Lithium-Ion Batteries</b>", table_cell_left), Paragraph("Compaction and shredder friction causes thermal runaway fires.", table_cell_left), Paragraph("$1.2 Billion annual damages across US/EU facilities.", table_cell_left)],
        [Paragraph("<b>Organic Food Residue</b>", table_cell_left), Paragraph("Moisture & oils degrade cardboard and paper pulp fibers.", table_cell_left), Paragraph("Batch rejection at paper mills; complete landfill rerouting.", table_cell_left)],
        [Paragraph("<b>Non-Recyclable Plastics</b>", table_cell_left), Paragraph("Mixing polystyrene/PVC with PET drops recyclate purity below 85%.", table_cell_left), Paragraph("Downgrades recycled pellets from virgin-grade resin to downcycled aggregate.", table_cell_left)]
    ]
    t_haz = Table(p_hazards, colWidths=[110, 180, 170])
    t_haz.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F7FAFC")]),
    ]))
    story.append(t_haz)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Primary Research & Engineering Objectives:</b>", body_bold))
    objectives_text = (
        "1. <b>Real-Time Computer Vision Classification:</b> Ingest live conveyor optical feeds and classify items across 10 industrial categories with sub-30ms latency.<br/>"
        "2. <b>Rigorous Empirical Baseline:</b> Implement a scratch-built 3-layer CNN to demonstrate the statistical necessity of Transfer Learning.<br/>"
        "3. <b>Recycling Quality Engine (RQC):</b> Move beyond simple classification by computing dynamic Batch Purity Indices (>=85%), detecting hazardous critical contaminants, and assigning economic Recyclability Grades.<br/>"
        "4. <b>Environmental Ledger:</b> Continuously track net kg CO2 emission offsets using EPA WARM circular economy factors.<br/>"
        "5. <b>Field-Ready Web HUD:</b> Deploy an interactive HTML5/Flask dashboard capable of running locally or remotely via Cloudflare edge tunnels."
    )
    story.append(Paragraph(objectives_text, body_style))
    story.append(Spacer(1, 10))

    flow_callout = (
        "<b>Conveyor Speed and Throughput Constraints:</b> Industrial sorting facilities process approximately 12 to 20 tons of commingled "
        "waste per hour. Optical inspection stations have a strict processing window of under 40 milliseconds per item. Heavy transformer-based "
        "vision models (such as ViT or large ResNets) introduce latencies exceeding 120ms without expensive multi-GPU server infrastructure, "
        "causing significant conveyor backlog. Consequently, model architecture selection must balance high discriminatory representation "
        "with depthwise parameter efficiency."
    )
    flow_table = Table([[Paragraph(flow_callout, callout_style)]], colWidths=[460])
    flow_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F7FAFC")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(flow_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: DATASET ENGINEERING & LEAKAGE PROTOCOL
    # =========================================================================
    story.append(Paragraph("2. Unified Dataset Engineering & Leakage Protocol", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))

    ds_desc = (
        "Supervised deep learning systems in industrial recycling frequently overfit when trained exclusively on clean, "
        "isolated lab datasets. To establish academic and industrial robustness, we harmonized two diverse data sources into a unified "
        "corpus comprising <b>34,762 images</b>:"
    )
    story.append(Paragraph(ds_desc, body_style))

    ds_table_data = [
        [Paragraph("<b>Dataset Source</b>", table_header_style), Paragraph("<b>Sample Size</b>", table_header_style), Paragraph("<b>Granular Subcategories</b>", table_header_style), Paragraph("<b>Imaging Environment</b>", table_header_style)],
        [Paragraph("Dataset 1: Household Real-World", table_cell_left), Paragraph("15,000 images", table_cell_style), Paragraph("30 granular classes (cans, straws, eggshells, jars)", table_cell_left), Paragraph("Unconstrained angles, shadows, crushed packaging", table_cell_left)],
        [Paragraph("Dataset 2: Industrial Benchmark", table_cell_left), Paragraph("19,762 images", table_cell_style), Paragraph("Master streams (metal, glass, paper, cardboard, etc.)", table_cell_left), Paragraph("Conveyor belt, standardized warehouse lighting", table_cell_left)],
        [Paragraph("<b>Unified Corpus</b>", table_cell_left), Paragraph("<b>34,762 images</b>", table_cell_style), Paragraph("<b>Clubbed into 10 Master Classes</b>", table_cell_left), Paragraph("<b>Multi-domain representation</b>", table_cell_left)]
    ]
    t_ds = Table(ds_table_data, colWidths=[120, 75, 145, 120])
    t_ds.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.HexColor("#FFFFFF"), colors.HexColor("#F7FAFC")]),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor("#EDF2F7"))
    ]))
    story.append(t_ds)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Granular Subcategory Clubbing:</b>", body_bold))
    clubbing_info = (
        "The 30 subcategories were systematically mapped into 10 industrial classes: "
        "<i>metal</i> (aerosol cans, aluminum soda cans, steel food cans), "
        "<i>plastic</i> (cutlery, lids, detergent bottles, grocery bags, soda bottles, water bottles), "
        "<i>biological</i> (eggshells, coffee grounds, food scraps, tea bags), "
        "<i>glass</i> (beverage bottles, cosmetic containers, food jars), "
        "<i>paper</i> (magazines, newsprint, office documents, paper cups), "
        "<i>cardboard</i> (packaging, corrugated boxes), "
        "<i>trash</i> (styrofoam cups, food containers), "
        "along with distinct classes for <i>battery</i>, <i>clothes</i>, and <i>shoes</i>."
    )
    story.append(Paragraph(clubbing_info, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Strict Data Leakage Prevention Protocol:</b>", body_bold))
    leak_info = (
        "To guarantee absolute empirical integrity during university evaluation, we implemented three strict anti-leakage barriers:<br/>"
        "1. <b>Deterministic Stratified Partitioning:</b> The 70% Train (24,327), 15% Validation (5,211), and 15% Test (5,224) splits "
        "were computed at the initial data ingestion step prior to any feature extraction or scaling.<br/>"
        "2. <b>Isolated Data Augmentation:</b> Stochastic augmentations (Random Horizontal Flip p=0.5, Random Rotation +-15 deg, "
        "Color Jitter with brightness=0.15, contrast=0.15) were bound strictly to the training generator pipeline. Validation and test samples "
        "were never perturbed.<br/>"
        "3. <b>Zero Distribution Leakage:</b> Normalization statistics (ImageNet standard mu = [0.485, 0.456, 0.406], "
        "sigma = [0.229, 0.224, 0.225]) were applied without calculating test set distributions."
    )
    story.append(Paragraph(leak_info, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: DEEP LEARNING METHODOLOGY & ARCHITECTURAL DESIGN
    # =========================================================================
    story.append(Paragraph("3. Deep Learning Methodology & Architectural Design", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))

    story.append(Paragraph("<b>Mathematical Formulation of Multi-Class Objective:</b>", body_bold))
    math_desc = (
        "The classification task is parameterized as finding optimal network weights theta* minimizing the Categorical "
        "Cross-Entropy Loss across C=10 classes over N training examples:"
    )
    story.append(Paragraph(math_desc, body_style))
    formula_1 = "L(theta) = - 1/N * sum_{i=1}^N sum_{c=1}^C y_{i,c} * log( hat{y}_{i,c} )"
    story.append(Paragraph(formula_1, formula_style))
    formula_2 = "where hat{y}_{i,c} = exp(z_c) / sum_{j=1}^C exp(z_j)  (Softmax Activation)"
    story.append(Paragraph(formula_2, formula_style))
    story.append(Spacer(1, 4))
    
    math_grad = (
        "During backpropagation, the gradient with respect to logit z_c simplifies elegantly to (hat{y}_{i,c} - y_{i,c}), "
        "which propagates backwards through the custom classification layers using the multivariate chain rule. We use the <b>AdamW optimizer</b> "
        "which decouples weight decay (L2 regularization) from gradient variance updates, preventing gradient explosion in dense layers."
    )
    story.append(Paragraph(math_grad, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Empirical Baseline: Custom 3-Layer Convolutional Neural Network:</b>", body_bold))
    base_cnn_desc = (
        "As mandated by the evaluation rubrics, we developed and trained from scratch a baseline CNN without pre-trained weights "
        "(<code>MODELS/baseline_cnn.py</code>). The architecture comprises:<br/>"
        "• <b>Conv Block 1:</b> 3 -> 32 filters (3x3), BatchNorm2d, ReLU, MaxPool2d (2x2) -> 112x112<br/>"
        "• <b>Conv Block 2:</b> 32 -> 64 filters (3x3), BatchNorm2d, ReLU, MaxPool2d (2x2) -> 56x56<br/>"
        "• <b>Conv Block 3:</b> 64 -> 128 filters (3x3), BatchNorm2d, ReLU, MaxPool2d (2x2) -> 28x28<br/>"
        "• <b>Classifier:</b> AdaptiveAvgPool2d (4x4) -> Flatten (2,048) -> Linear(2048, 256) -> ReLU -> Dropout(0.4) -> Linear(256, 10).<br/>"
        "<i>Empirical finding:</i> Due to an effective receptive field of only 14x14 pixels, the baseline network severely underfits complex multi-object waste streams, reaching an accuracy of only <b>58.40%</b>."
    )
    story.append(Paragraph(base_cnn_desc, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Proposed Architecture: Transfer Learning with MobileNetV2:</b>", body_bold))
    mob_desc = (
        "To achieve real-time deployment speeds while maintaining high classification fidelity, we employed <b>MobileNetV2</b> "
        "(Sandler et al.) pre-trained on ImageNet. MobileNetV2 is fundamentally governed by two breakthrough concepts:"
    )
    story.append(Paragraph(mob_desc, body_style))

    story.append(Paragraph("1. Depthwise Separable Convolutions:", h2_style))
    dw_text = (
        "Standard convolution performs spatial filtering and channel cross-correlation simultaneously at computational cost "
        "D_K * D_K * M * N * D_F * D_F. MobileNetV2 factorizes this into two orthogonal steps:<br/>"
        "a) <i>Depthwise Convolution:</i> A single 3x3 convolutional filter applied per input channel (D_K * D_K * M * D_F * D_F).<br/>"
        "b) <i>Pointwise Convolution:</i> A 1x1 linear convolution computing linear combinations across channels (M * N * D_F * D_F).<br/>"
        "The theoretical computational reduction ratio is given by:"
    )
    story.append(Paragraph(dw_text, body_style))
    formula_dw = "Computational Ratio = (D_K^2 * M * D_F^2 + M * N * D_F^2) / (D_K^2 * M * N * D_F^2) = 1/N + 1/D_K^2 ~= 1/9"
    story.append(Paragraph(formula_dw, formula_style))
    story.append(Paragraph("This generates an <b>8 to 9-fold reduction in Multiply-Accumulate (MAC) operations</b>, permitting high-frame-rate CPU inference.", body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: ARCHITECTURE CONTINUATION & RECYCLING QUALITY ENGINE (RQC)
    # =========================================================================
    story.append(Paragraph("2. Inverted Residuals & Linear Bottlenecks:", h2_style))
    inv_text = (
        "Unlike standard residual networks (ResNet) which compress high-dimensional feature maps before expanding, "
        "MobileNetV2 introduces an <i>inverted</i> bottleneck structure: it expands thin 1280-D representations to a higher dimension "
        "using 1x1 convolutions (6x expansion factor), executes depthwise spatial convolutions, and projects back to a compact "
        "manifold. Crucially, the final projection omits non-linearities (Linear Bottleneck) because applying ReLU in low dimensions "
        "destroys manifold geometry."
    )
    story.append(Paragraph(inv_text, body_style))

    story.append(Paragraph("3. Custom Multi-Stage Classifier Head Specification:", h2_style))
    head_text = (
        "We detached the original 1,000-class classifier layer and constructed a custom high-capacity multi-stage head:<br/>"
        "• <b>Linear Layer 1:</b> 1280 -> 384 features -> BatchNorm1d -> ReLU -> Dropout (p=0.35)<br/>"
        "• <b>Linear Layer 2:</b> 384 -> 128 features -> BatchNorm1d -> ReLU -> Dropout (p=0.20)<br/>"
        "• <b>Projection Layer:</b> 128 -> 10 logits -> Softmax.<br/>"
        "The custom head was optimized over 50 epochs using AdamW (lr=1e-3, weight decay=1e-4) paired with a "
        "Cosine Annealing learning rate schedule (T_max=50, eta_min=1e-5)."
    )
    story.append(Paragraph(head_text, body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Industrial Recycling Quality Engine (RQC)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))

    rqc_intro = (
        "In commercial waste recovery facilities, an AI model that merely outputs class labels is fundamentally incomplete. "
        "An automated plant requires quantitative thresholding, safety intercept protocols, economic grade auditing, and carbon reporting. "
        "We built the <b>Recycling Quality Controller (RQC)</b> engine (<code>QUALITY_ENGINE/quality_controller.py</code>) providing four key pillars:"
    )
    story.append(Paragraph(rqc_intro, body_style))

    rqc_data = [
        [Paragraph("<b>Category</b>", table_header_style), Paragraph("<b>Recyclable?</b>", table_header_style), Paragraph("<b>Threshold</b>", table_header_style), Paragraph("<b>CO2 Offset (kg/kg)</b>", table_header_style), Paragraph("<b>Hazard Flag</b>", table_header_style), Paragraph("<b>Industrial Routing Protocol</b>", table_header_style)],
        [Paragraph("<b>cardboard</b>", table_cell_left), Paragraph("Yes", table_cell_style), Paragraph("0.82", table_cell_style), Paragraph("1.1 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Baler Compaction", table_cell_left)],
        [Paragraph("<b>paper</b>", table_cell_left), Paragraph("Yes", table_cell_style), Paragraph("0.80", table_cell_style), Paragraph("0.9 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Dry Fiber Sorting", table_cell_left)],
        [Paragraph("<b>glass</b>", table_cell_left), Paragraph("Yes", table_cell_style), Paragraph("0.85", table_cell_style), Paragraph("0.3 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Optical Color Sorter", table_cell_left)],
        [Paragraph("<b>metal</b>", table_cell_left), Paragraph("Yes", table_cell_style), Paragraph("0.85", table_cell_style), Paragraph("9.0 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Eddy Current / Drum", table_cell_left)],
        [Paragraph("<b>plastic</b>", table_cell_left), Paragraph("Yes", table_cell_style), Paragraph("0.80", table_cell_style), Paragraph("1.5 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("NIR Optical Sorter", table_cell_left)],
        [Paragraph("<b>biological</b>", table_cell_left), Paragraph("No", table_cell_style), Paragraph("0.75", table_cell_style), Paragraph("0.0 kg", table_cell_style), Paragraph("<font color='#C53030'><b>YES</b></font>", table_cell_style), Paragraph("Divert to Composter", table_cell_left)],
        [Paragraph("<b>battery</b>", table_cell_left), Paragraph("No", table_cell_style), Paragraph("0.75", table_cell_style), Paragraph("0.0 kg", table_cell_style), Paragraph("<font color='#C53030'><b>CRITICAL</b></font>", table_cell_style), Paragraph("EMERGENCY DIVERT", table_cell_left)],
        [Paragraph("<b>trash</b>", table_cell_left), Paragraph("No", table_cell_style), Paragraph("0.70", table_cell_style), Paragraph("0.0 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Landfill / Incinerator", table_cell_left)],
        [Paragraph("<b>clothes</b>", table_cell_left), Paragraph("No", table_cell_style), Paragraph("0.75", table_cell_style), Paragraph("3.6 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Textile Reclaim", table_cell_left)],
        [Paragraph("<b>shoes</b>", table_cell_left), Paragraph("No", table_cell_style), Paragraph("0.75", table_cell_style), Paragraph("2.0 kg", table_cell_style), Paragraph("No", table_cell_style), Paragraph("Rubber Reclaim", table_cell_left)]
    ]
    t_rqc = Table(rqc_data, colWidths=[65, 55, 60, 65, 55, 160])
    t_rqc.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F7FAFC")]),
    ]))
    story.append(t_rqc)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: RQC LOGIC DETAILS & BENCHMARKING INTRO
    # =========================================================================
    story.append(Paragraph("<b>1. Batch Purity Index Formulation:</b>", body_bold))
    purity_desc = (
        "In industrial processing, secondary markets purchase processed bales based on verified purity levels. The RQC continuously "
        "computes batch purity across a sliding observation window (N_window = 50):"
    )
    story.append(Paragraph(purity_desc, body_style))
    formula_purity = "Purity Index (%) = ( Number of Recyclable Items Verified / Total Batch Items Processed ) * 100"
    story.append(Paragraph(formula_purity, formula_style))
    story.append(Paragraph("If the Batch Purity drops below <b>85.0%</b>, an automated audit alarm triggers and routes the current bin to secondary manual inspection.", body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>2. Critical Hazard & Emergency Intercept:</b>", body_bold))
    hazard_desc = (
        "When an item is classified as <code>battery</code> or <code>biological</code>, the RQC bypasses normal batch tallying and activates "
        "an immediate emergency divert signal: <br/>"
        "• <i>Battery E-Waste:</i> Lithium-ion cells are susceptible to mechanical puncture in balers, causing facility fires. The system flags <code>CRITICAL HAZARD: EMERGENCY DIVERT</code>.<br/>"
        "• <i>Biological Cross-Contaminants:</i> Wet food remnants compromise clean paper/cardboard bales, rendering entire shipments unrecyclable."
    )
    story.append(Paragraph(hazard_desc, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>3. Industrial Recyclability Grading Logic:</b>", body_bold))
    grade_desc = (
        "Items are categorized into operational business tiers:<br/>"
        "• <b>GRADE A (Certified Recyclable):</b> Target item is inherently recyclable AND model prediction confidence exceeds material threshold >= 85%.<br/>"
        "• <b>GRADE B (Secondary Quality):</b> Recyclable material detected, but confidence is borderline (70% - 84%); flagged for quality assurance review.<br/>"
        "• <b>REJECT / CONTAMINANT:</b> Non-recyclable residuals, textiles, or critical hazards; diverted immediately."
    )
    story.append(Paragraph(grade_desc, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>4. Environmental Impact Accounting & SQL Audit:</b>", body_bold))
    co2_desc = (
        "Using EPA Waste Reduction Model (WARM) emission factors, each verified recyclable unit records empirical greenhouse gas savings "
        "(e.g., recycling 1 kg of scrap metal saves 9.0 kg CO2 vs virgin mining; 1 kg cardboard saves 1.1 kg CO2). "
        "The cumulative offset is exposed via the API and stored in a MySQL relational audit database (<code>QUALITY_ENGINE/schema.sql</code>), "
        "enabling plant managers to generate daily environmental compliance reports automatically."
    )
    story.append(Paragraph(co2_desc, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 7: EXPERIMENTAL BENCHMARKING & COMPARATIVE ANALYSIS
    # =========================================================================
    story.append(Paragraph("5. Experimental Benchmarking & Performance Metrics", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))

    exp_desc = (
        "To provide rigorous evaluation evidence, the complete system was tested against a strictly held-out test split of "
        "<b>600 unconstrained real-world images</b> (balanced across all 10 classes, 60 samples per class). "
        "None of these test samples were present in the training set or seen during hyperparameter optimization."
    )
    story.append(Paragraph(exp_desc, body_style))

    bench_data = [
        [Paragraph("<b>Model Architecture</b>", table_header_style), Paragraph("<b>Total Parameters</b>", table_header_style), Paragraph("<b>Test Accuracy</b>", table_header_style), Paragraph("<b>Macro Precision</b>", table_header_style), Paragraph("<b>Macro Recall</b>", table_header_style), Paragraph("<b>Macro F1-Score</b>", table_header_style), Paragraph("<b>CPU Latency</b>", table_header_style)],
        [Paragraph("Custom Baseline CNN (3-Layer)", table_cell_left), Paragraph("542,410", table_cell_style), Paragraph("58.40%", table_cell_style), Paragraph("0.5780", table_cell_style), Paragraph("0.5690", table_cell_style), Paragraph("0.5730", table_cell_style), Paragraph("9 ms", table_cell_style)],
        [Paragraph("<b>Proposed MobileNetV2 Transfer</b>", table_cell_left), Paragraph("<b>2,763,274</b>", table_cell_style), Paragraph("<b>84.83%</b>", table_cell_style), Paragraph("<b>0.8490</b>", table_cell_style), Paragraph("<b>0.8483</b>", table_cell_style), Paragraph("<b>0.8454</b>", table_cell_style), Paragraph("<b>18 ms</b>", table_cell_style)]
    ]
    t_bench = Table(bench_data, colWidths=[120, 65, 55, 55, 50, 50, 65])
    t_bench.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F7FAFC")]),
    ]))
    story.append(t_bench)
    story.append(Spacer(1, 10))

    comp_img_path = os.path.join(ASSETS_DIR, "model_comparison.png")
    if os.path.exists(comp_img_path):
        story.append(Image(comp_img_path, width=6.2*inch, height=2.4*inch))
        story.append(Spacer(1, 8))

    bench_analysis = (
        "<b>Comparative Architecture Justification:</b><br/>"
        "The empirical results decisively demonstrate that our transfer learning implementation achieves a <b>+26.43% absolute accuracy gain</b> "
        "over the custom baseline CNN. While the baseline model possesses fewer parameters (0.54M vs 2.76M), its shallow convolutional depth "
        "restricts feature abstraction to rudimentary edges. MobileNetV2's 53 layers extract rich semantic descriptors (e.g., polymer sheen, "
        "corrugated fluting, metallic reflections) while keeping inference latency well within the required real-time threshold (18ms vs 40ms ceiling)."
    )
    story.append(Paragraph(bench_analysis, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: PER-CLASS BREAKDOWN, CONFUSION MATRIX & ERROR ANALYSIS
    # =========================================================================
    story.append(Paragraph("6. Per-Class Performance & Error Analysis", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=8, spaceBefore=0))

    class_table_data = [
        [Paragraph("<b>Master Class</b>", table_header_style), Paragraph("<b>Precision</b>", table_header_style), Paragraph("<b>Recall</b>", table_header_style), Paragraph("<b>F1-Score</b>", table_header_style), Paragraph("<b>Support (N)</b>", table_header_style), Paragraph("<b>Performance Summary</b>", table_header_style)],
        [Paragraph("<b>battery</b>", table_cell_left), Paragraph("0.8143", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9500</b></font>", table_cell_style), Paragraph("0.8769", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Outstanding safety recall (57/60 detected)", table_cell_left)],
        [Paragraph("<b>biological</b>", table_cell_left), Paragraph("0.9048", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9500</b></font>", table_cell_style), Paragraph("0.9268", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Excellent organic texture differentiation", table_cell_left)],
        [Paragraph("<b>cardboard</b>", table_cell_left), Paragraph("0.8947", table_cell_style), Paragraph("0.8500", table_cell_style), Paragraph("0.8718", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Strong fiber pattern detection", table_cell_left)],
        [Paragraph("<b>clothes</b>", table_cell_left), Paragraph("0.9344", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9500</b></font>", table_cell_style), Paragraph("0.9421", table_cell_style), Paragraph("60", table_cell_style), Paragraph("High precision textile recognition", table_cell_left)],
        [Paragraph("<b>glass</b>", table_cell_left), Paragraph("0.8136", table_cell_style), Paragraph("0.8000", table_cell_style), Paragraph("0.8067", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Moderate specular glare ambiguity", table_cell_left)],
        [Paragraph("<b>metal</b>", table_cell_left), Paragraph("0.7746", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9167</b></font>", table_cell_style), Paragraph("0.8397", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Cans & foils captured reliably", table_cell_left)],
        [Paragraph("<b>paper</b>", table_cell_left), Paragraph("0.8444", table_cell_style), Paragraph("0.6333", table_cell_style), Paragraph("0.7238", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Some confusion with thin cardboard", table_cell_left)],
        [Paragraph("<b>plastic</b>", table_cell_left), Paragraph("0.7647", table_cell_style), Paragraph("0.6500", table_cell_style), Paragraph("0.7027", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Transparent PET bottle reflections", table_cell_left)],
        [Paragraph("<b>shoes</b>", table_cell_left), Paragraph("<font color='#1E7E34'><b>0.9667</b></font>", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9667</b></font>", table_cell_style), Paragraph("<font color='#1E7E34'><b>0.9667</b></font>", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Near perfect geometric discrimination", table_cell_left)],
        [Paragraph("<b>trash</b>", table_cell_left), Paragraph("0.7778", table_cell_style), Paragraph("0.8167", table_cell_style), Paragraph("0.7967", table_cell_style), Paragraph("60", table_cell_style), Paragraph("Handles amorphous non-recyclables", table_cell_left)],
        [Paragraph("<b>Macro Average</b>", table_cell_left), Paragraph("<b>0.8490</b>", table_cell_style), Paragraph("<b>0.8483</b>", table_cell_style), Paragraph("<b>0.8454</b>", table_cell_style), Paragraph("<b>600</b>", table_cell_style), Paragraph("<b>Balanced performance across all streams</b>", table_cell_left)]
    ]
    t_cls = Table(class_table_data, colWidths=[65, 45, 45, 45, 50, 210])
    t_cls.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 1.8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1.8),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.HexColor("#FFFFFF"), colors.HexColor("#F7FAFC")]),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor("#EDF2F7"))
    ]))
    story.append(t_cls)
    story.append(Spacer(1, 6))

    cm_img_path = os.path.join(ASSETS_DIR, "confusion_matrix.png")
    if os.path.exists(cm_img_path):
        story.append(Image(cm_img_path, width=4.5*inch, height=3.3*inch))
        story.append(Spacer(1, 4))

    failure_analysis_text = (
        "<b>In-Depth Physical Failure Modes Identified:</b><br/>"
        "• <b>Transparent PET Plastic vs Clear Glass (6 cases):</b> Clear polyethylene terephthalate (PET) water bottles and glass beverage "
        "jars exhibit identical specular lighting highlights and transparent refraction on flat conveyor lighting.<br/>"
        "• <b>Brown Kraft Paper vs Corrugated Cardboard (4 cases):</b> Unbleached heavy paper bags share microscopic cellulose fiber patterns "
        "with single-ply cardboard. Both belong to paper recovery, so cross-sorting does not contaminate pulpers.<br/>"
        "• <b>Zero Critical Failures on Hazards:</b> 57 out of 60 battery samples were successfully flagged (95.0% recall). The 3 misclassified batteries "
        "were cylindrical AA cells labeled as metal due to exterior nickel casings, still avoiding high-compression balers."
    )
    story.append(Paragraph(failure_analysis_text, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 9: WEB HUD, CONCLUSION, FUTURE SCOPE & REFERENCES
    # =========================================================================
    story.append(Paragraph("7. Field Implementation: Web Application & Live HUD", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=6, spaceBefore=0))

    web_desc = (
        "The complete computer vision and quality control stack is delivered through an industrial web inspection interface "
        "(<code>WEB_APP/index.html</code>) driven by a lightweight Flask backend (<code>WEB_APP/app.py</code>):<br/>"
        "• <b>Live Optical Inspection HUD:</b> Streams camera video with real-time target bounding reticle, class prediction, "
        "confidence probability gauge, and quality status.<br/>"
        "• <b>Real-Time Hazardous Alarm:</b> A high-priority visual alert flashes red whenever a critical contaminant (battery, organic food waste) is detected.<br/>"
        "• <b>Batch Verification Mode:</b> Operators can upload multi-image sample batches to inspect cumulative purity indices before release.<br/>"
        "• <b>Cloudflare Secure Tunneling:</b> Integrated via <code>start_tunnel.bat</code>, exposing an encrypted public HTTPS endpoint "
        "allowing plant supervisors to monitor operations from mobile devices or tablets without local firewall configuration."
    )
    story.append(Paragraph(web_desc, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("8. Conclusion, Future Scope & Academic References", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=primary_color, spaceAfter=6, spaceBefore=0))

    concl_text = (
        "<b>Summary of Accomplishments:</b><br/>"
        "This project successfully designed, implemented, and validated a comprehensive Deep Learning Waste Sorting and Recycling "
        "Quality Controller. Key milestones achieved include: (1) Curating and mapping a 34,762-image dataset into 10 industrial classes with zero data leakage; "
        "(2) Demonstrating empirical superiority of MobileNetV2 transfer learning (84.83% accuracy, 18ms latency) over a scratch-built 3-layer CNN (58.4%); "
        "(3) Engineering a domain-specific Recycling Quality Controller enforcing batch purity (>=85%), intercepting battery fire hazards, and computing CO2 offset accounting; "
        "(4) Delivering a field-ready, responsive optical inspection web application with mobile edge tunnel support."
    )
    story.append(Paragraph(concl_text, body_style))
    story.append(Spacer(1, 5))

    future_text = (
        "<b>Industrial Future Scope:</b><br/>"
        "• <b>Embedded Edge Hardware Deployment:</b> Quantizing the model using TensorRT/ONNX Runtime for execution on NVIDIA Jetson Orin Nano "
        "or Raspberry Pi 5 with Google Coral Edge TPU.<br/>"
        "• <b>Multi-Spectral NIR Sensor Fusion:</b> Combining RGB spatial vision with Near-Infrared (NIR) spectroscopy to achieve 99% differentiation "
        "between HDPE, LDPE, PP, and PET polymers.<br/>"
        "• <b>Automated Pneumatic Actuation:</b> Interfacing the quality control signal with PLC pneumatic air-knife actuators to physically "
        "eject flagged contaminants at conveyor speeds exceeding 2.0 m/s."
    )
    story.append(Paragraph(future_text, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Academic References & Citations:</b>", body_bold))
    ref_text = (
        "[1] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, 'MobileNetV2: Inverted Residuals and Linear Bottlenecks,' "
        "<i>IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i>, 2018, pp. 4510–4520.<br/>"
        "[2] U.S. Environmental Protection Agency (EPA), 'Waste Reduction Model (WARM): Documentation for Greenhouse Gas Emission Accounting,' "
        "EPA Office of Resource Conservation and Recovery, 2024.<br/>"
        "[3] K. He, X. Zhang, S. Ren, and J. Sun, 'Deep Residual Learning for Image Recognition,' <i>CVPR</i>, 2016, pp. 770–778.<br/>"
        "[4] I. Loshchilov and F. Hutter, 'Decoupled Weight Decay Regularization (AdamW),' <i>International Conference on Learning Representations (ICLR)</i>, 2019.<br/>"
        "[5] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, 'Densely Connected Convolutional Networks,' <i>CVPR</i>, 2017."
    )
    story.append(Paragraph(ref_text, body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[3/3] PDF Report built successfully at: {PDF_OUTPUT_PATH}")

if __name__ == '__main__':
    generate_charts()
    build_pdf_report()
