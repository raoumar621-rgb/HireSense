from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from io import BytesIO
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

def create_candidate_report_pdf(candidate_data, model, feature_importance_df):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f2937'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    normal_style = styles['Normal']
    
    story.append(Paragraph("Flowmingo Candidate Evaluation Report", title_style))
    story.append(Spacer(1, 12))
    
    report_date = datetime.now().strftime("%B %d, %Y")
    story.append(Paragraph(f"Generated: {report_date}", normal_style))
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Candidate Overview", heading_style))
    
    overview_data = [
        ['Candidate ID:', candidate_data['candidate_id']],
        ['Department:', candidate_data['department']],
        ['Role:', candidate_data['role']],
        ['Interview Date:', candidate_data['interview_date']],
        ['Overall Score:', f"{candidate_data['overall_score']:.1f}/100"],
    ]
    
    overview_table = Table(overview_data, colWidths=[2*inch, 4*inch])
    overview_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f3f4f6')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    
    story.append(overview_table)
    story.append(Spacer(1, 20))
    
    success_prob = candidate_data.get('success_percentage', 0)
    if success_prob >= 75:
        recommendation = "Strong Hire"
        rec_color = colors.HexColor('#10b981')
    elif success_prob >= 60:
        recommendation = "Hire"
        rec_color = colors.HexColor('#3b82f6')
    elif success_prob >= 45:
        recommendation = "Consider"
        rec_color = colors.HexColor('#f59e0b')
    else:
        recommendation = "Do Not Hire"
        rec_color = colors.HexColor('#ef4444')
    
    story.append(Paragraph("Prediction Summary", heading_style))
    
    prediction_data = [
        ['Success Probability:', f"{success_prob:.1f}%"],
        ['Recommendation:', recommendation],
    ]
    
    prediction_table = Table(prediction_data, colWidths=[2*inch, 4*inch])
    prediction_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f3f4f6')),
        ('BACKGROUND', (1, 1), (1, 1), rec_color),
        ('TEXTCOLOR', (0, 0), (0, 0), colors.black),
        ('TEXTCOLOR', (1, 0), (1, 0), colors.black),
        ('TEXTCOLOR', (1, 1), (1, 1), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (1, 1), (1, 1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    
    story.append(prediction_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Score Breakdown", heading_style))
    
    score_data = [
        ['Category', 'Score'],
        ['Communication', f"{candidate_data['communication_score']:.1f}/100"],
        ['Technical Skills', f"{candidate_data['technical_score']:.1f}/100"],
        ['Problem Solving', f"{candidate_data['problem_solving_score']:.1f}/100"],
        ['Domain Knowledge', f"{candidate_data['domain_knowledge_score']:.1f}/100"],
        ['Cultural Fit', f"{candidate_data['cultural_fit_score']:.1f}/100"],
    ]
    
    score_table = Table(score_data, colWidths=[3*inch, 3*inch])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('TOPPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
    ]))
    
    story.append(score_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Interview Metrics", heading_style))
    
    metrics_data = [
        ['Response Clarity:', f"{candidate_data['response_clarity']:.1f}/10"],
        ['Sentiment Score:', f"{candidate_data['sentiment_score']:.2f}"],
        ['Interview Duration:', f"{candidate_data['interview_duration_min']:.1f} minutes"],
        ['Avg Response Time:', f"{candidate_data['avg_response_time_sec']:.1f} seconds"],
    ]
    
    metrics_table = Table(metrics_data, colWidths=[2.5*inch, 3.5*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f3f4f6')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    
    story.append(metrics_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Top Predictive Features", heading_style))
    
    top_features = feature_importance_df.head(5)
    
    feature_data = [['Feature', 'Importance (%)']]
    for _, row in top_features.iterrows():
        feature_name = row['feature'].replace('_', ' ').title()
        importance = f"{row['importance'] * 100:.1f}%"
        feature_data.append([feature_name, importance])
    
    feature_table = Table(feature_data, colWidths=[3.5*inch, 2.5*inch])
    feature_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#764ba2')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('TOPPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f9fafb')),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
        ('TOPPADDING', (0, 1), (-1, -1), 6),
    ]))
    
    story.append(feature_table)
    story.append(Spacer(1, 30))
    
    footer_text = """
    <para align=center>
    <font color="#6b7280" size=8>
    This report was generated by Flowmingo Predictive Hiring Analytics<br/>
    Confidential - For internal use only
    </font>
    </para>
    """
    story.append(Paragraph(footer_text, normal_style))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def create_batch_report_pdf(candidates_df, model, feature_importance_df):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f2937'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    story.append(Paragraph("Flowmingo Batch Candidate Report", title_style))
    story.append(Spacer(1, 12))
    
    report_date = datetime.now().strftime("%B %d, %Y")
    story.append(Paragraph(f"Generated: {report_date}", styles['Normal']))
    story.append(Paragraph(f"Total Candidates: {len(candidates_df)}", styles['Normal']))
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Executive Summary", heading_style))
    
    avg_success = candidates_df['success_percentage'].mean()
    strong_hires = len(candidates_df[candidates_df['success_percentage'] >= 75])
    hires = len(candidates_df[candidates_df['success_percentage'] >= 60])
    
    summary_data = [
        ['Metric', 'Value'],
        ['Average Success Probability', f"{avg_success:.1f}%"],
        ['Strong Hire Candidates (≥75%)', str(strong_hires)],
        ['Recommended Hires (≥60%)', str(hires)],
        ['Top Department', candidates_df['department'].mode()[0] if len(candidates_df) > 0 else 'N/A'],
    ]
    
    summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
    ]))
    
    story.append(summary_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph("Top Candidates", heading_style))
    
    top_candidates = candidates_df.nlargest(10, 'success_percentage')[
        ['candidate_id', 'role', 'department', 'overall_score', 'success_percentage']
    ]
    
    candidate_data = [['ID', 'Role', 'Dept', 'Score', 'Success %']]
    for _, row in top_candidates.iterrows():
        candidate_data.append([
            row['candidate_id'],
            row['role'][:20] + '...' if len(row['role']) > 20 else row['role'],
            row['department'][:10],
            f"{row['overall_score']:.1f}",
            f"{row['success_percentage']:.1f}%"
        ])
    
    candidate_table = Table(candidate_data, colWidths=[1.2*inch, 2*inch, 1.2*inch, 0.8*inch, 1*inch])
    candidate_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#764ba2')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
    ]))
    
    story.append(candidate_table)
    story.append(Spacer(1, 20))
    
    story.append(PageBreak())
    
    story.append(Paragraph("Model Performance Insights", heading_style))
    
    top_features = feature_importance_df.head(8)
    
    feature_data = [['Feature', 'Importance']]
    for _, row in top_features.iterrows():
        feature_name = row['feature'].replace('_', ' ').title()
        importance = f"{row['importance'] * 100:.1f}%"
        feature_data.append([feature_name, importance])
    
    feature_table = Table(feature_data, colWidths=[4*inch, 2*inch])
    feature_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
    ]))
    
    story.append(feature_table)
    story.append(Spacer(1, 30))
    
    footer_text = """
    <para align=center>
    <font color="#6b7280" size=8>
    This report was generated by Flowmingo Predictive Hiring Analytics<br/>
    Confidential - For internal use only
    </font>
    </para>
    """
    story.append(Paragraph(footer_text, styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer
