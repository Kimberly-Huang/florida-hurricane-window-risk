"""Generate the two-page report and 36-by-24-inch research poster from results."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import numpy as np
import pandas as pd
from matplotlib import font_manager
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                               Table, TableStyle, FrameBreak)
from reportlab.pdfgen import canvas
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
NAVY, TEAL, GRAY = '#142f43', '#087f8c', '#526a7a'
PUBLIC_URL = 'https://github.com/Kimberly-Huang/florida-hurricane-window-risk'


def register_fonts():
    for name, family, weight in [('Sans','DejaVu Sans','normal'), ('SansBold','DejaVu Sans','bold'),
                                  ('Serif','DejaVu Serif','normal'), ('SerifBold','DejaVu Serif','bold')]:
        path = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight))
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily('Sans', normal='Sans', bold='SansBold', italic='Sans', boldItalic='SansBold')
    pdfmetrics.registerFontFamily('Serif', normal='Serif', bold='SerifBold', italic='Serif', boldItalic='SerifBold')


def read_results():
    scores = pd.read_csv(RESULTS/'comparison.csv').set_index('model')
    paired = pd.read_csv(RESULTS/'paired_comparisons.csv')
    resources = pd.read_csv(RESULTS/'resource_summary.csv').set_index('model')
    ri = pd.read_csv(RESULTS/'rapid_intensification.csv').set_index('model')
    return scores, paired, resources, ri


def report(scores, paired, resources, ri):
    out = ROOT/'report/huang_hurricane_intensity_2page_report.pdf'
    out.parent.mkdir(exist_ok=True)
    body = ParagraphStyle('body', fontName='Serif', fontSize=10, leading=12.4,
                          textColor=colors.HexColor(NAVY), spaceAfter=6)
    heading = ParagraphStyle('heading', parent=body, fontName='SansBold', fontSize=11,
                             leading=13, spaceBefore=9, spaceAfter=5, keepWithNext=True)
    small = ParagraphStyle('small', parent=body, fontSize=8.1, leading=10, spaceAfter=5)
    tablefont = ParagraphStyle('table', parent=body, fontName='Sans', fontSize=8.7, leading=11, spaceAfter=0)
    title = 'Deep Learning for Tropical Cyclone Intensity Forecasting'

    def page_header(c, doc):
        c.saveState(); c.setFillColor(colors.HexColor(NAVY))
        if doc.page == 1:
            c.setFont('SansBold', 15); c.drawString(42, 756, 'Deep Learning for Tropical Cyclone')
            c.drawString(42, 737, 'Intensity Forecasting')
            c.setFont('Sans', 9.5); c.drawString(42, 718, 'Kimberly Huang | Columbia University | STAT UN3108 | Fall 2026')
        else:
            c.setFont('SansBold', 10); c.drawString(42, 756, title)
        c.setFont('Sans', 8); c.setFillColor(colors.HexColor(GRAY))
        c.drawString(42, 27, 'Reproduction and feature-compression study | Historical 2019-2020 evaluation')
        c.drawRightString(570, 27, str(doc.page)); c.restoreState()

    # Two columns, 10 pt body, with embedded fonts; the course recommends this format.
    doc = BaseDocTemplate(str(out), pagesize=(612,792), title=title, author='Kimberly Huang',
                          leftMargin=42, rightMargin=42, topMargin=42, bottomMargin=42)
    width = 252
    first = [Frame(42,46,width,655,id='first_left',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
             Frame(318,46,width,655,id='first_right',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
    later = [Frame(42,46,width,690,id='later_left',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
             Frame(318,46,width,690,id='later_right',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
    doc.addPageTemplates([PageTemplate(id='first', frames=first, onPage=page_header, autoNextPageTemplate='later'),
                          PageTemplate(id='later',frames=later,onPage=page_header)])
    story=[]
    def h(text): story.append(Paragraph(text,heading))
    def p(text): story.append(Paragraph(text,body))
    def table(rows, widths):
        t=Table([[Paragraph(str(v),tablefont) for v in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eef2')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#9badb8')),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),
            ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)]))
        story.extend([t,Spacer(1,6)])
    main=scores.loc['compact_raw']; original=scores.loc['paper_mlp']
    diff=paired.query('model == "compact_raw" and reference == "ridge"').iloc[0]
    compressed=resources.loc['compact_pca80']; rapid=ri.loc['compact_raw']
    comparison_word = 'lower' if diff.mae_difference_kt < 0 else 'higher'
    decisive = 'excludes zero' if diff.ci_high < 0 or diff.ci_low > 0 else 'includes zero'
    h('1. Introduction')
    p('This investigation develops from historical hurricane exploration to a testable deep learning question. Sparse '
      'landfall labels and assumption-sensitive risk estimates motivate storm-level intensity prediction; annual-weather '
      'PCA raises the question of information loss. We reimplement the 24-hour multilayer perceptron (MLP) of Xu et al. [1] '
      'and test whether input compression preserves forecast skill. The experiment learns nonlinear relationships '
      'between SHIPS predictors and observed wind change in independent Atlantic seasons.')
    h('2. Chosen Result')
    p('The target is the independent 2019-2020 intensity experiment in Fig. 2 and Table 5 of [1]. Table 5 reports MLP '
      'MAE 8.22 kt and RMSE 11.07 kt on 828 cases matched across operational models. This study uses all 1,348 unique '
      'cases in the released test archive. These are different cohorts: numerical proximity is not an exact reproduction '
      'or evidence of superiority to operational forecasts. The original LOYO sweep and synthetic-track experiment are outside scope.')
    h('3. Methodology')
    p('<b>Data and target.</b> Four published tables [2] provide the 121 author-selected predictors and the target '
      'y = V(t + 24 h) - V(t), in knots. Inputs represent storm state, environmental dynamics, and ocean conditions. '
      'Operational 24-hour environmental fields are forecast predictors, not future observations. Reanalysis is restricted '
      'to training; evaluation uses archived operational inputs.')
    table([['Split','Years','Cases'],['Development','1982-2016','56,562'],['Validation','2017-2018','793'],
           ['Final refit','1982-2018','58,995'],['Independent test','2019-2020','1,348']], [96,79,77])
    p('Whole years separate development, validation, and test; archived storm-year IDs and initialization events do not cross '
      'these boundaries. Reanalysis and operational counterparts can coexist within training, following the mixed-data design. '
      'One exact cross-file duplicate is removed. Two invalid distance-to-land values (-999) are replaced with training means. '
      'Imputation, scaling, and PCA are fit on each training split. The released files were already filled upstream; this processing cannot be reversed.')
    p('<b>Networks and baselines.</b> The paper-width model is 121-2048-2048-1, with sigmoid, ReLU, and linear activations; '
      'Adam uses learning rate 10<super>-4</super> and MAE loss. The compact model uses 128 units per hidden layer, learning rate '
      '10<super>-3</super>, and three seeds (7, 23, 42). Compact variants differ only in input representation: raw, three PCs, '
      'or enough PCs for 80% variance. Persistence predicts zero change. Ridge alpha is selected from 1, 10, and 100.')
    p('<b>Selection and fidelity.</b> PyTorch [3] replaces Keras. Batch size 256, at most 80 epochs, patience 10, and a 0.05 kt '
      'early-stop threshold bound CPU cost. The best evaluated validation epoch is retained. All per-run epoch counts and ridge '
      'alpha are committed before test scoring; models are then refit through 2018. Paper-width MLP uses one seed, while compact '
      'models average three seeds. Architecture is reproduced, but tuning, framework, and cohort differ from the paper.')
    p('<b>Evaluation.</b> MAE is primary; RMSE and signed bias supplement it. Paired percentile bootstrap intervals resample '
      '73 archived storm-ID groups 5,000 times, weighting cases within each draw. These intervals condition on fitted models and '
      'two seasons. Invest IDs can be reused across disturbances or change when a storm is named; physical-storm independence is approximate. '
      'The raw-feature compact ensemble is designated as the main model before evaluation.')
    h('4. Results and Analysis')
    labels={'persistence':'Persistence','ridge':'Ridge','paper_mlp':'Paper-width MLP','compact_raw':'Compact: raw',
            'compact_pca3':'Compact: 3 PCs','compact_pca80':'Compact: 80% PCA'}
    rows=[['Model','MAE (kt)','RMSE (kt)']]
    for name,label in labels.items(): rows.append([label,f'{scores.loc[name,"mae_kt"]:.2f}',f'{scores.loc[name,"rmse_kt"]:.2f}'])
    table(rows,[123,64,65])
    p(f'The main model reaches MAE <b>{main.mae_kt:.2f} kt</b> (95% interval {main.mae_ci_low:.2f}-{main.mae_ci_high:.2f}) '
      f'and RMSE {main.rmse_kt:.2f} kt. Its MAE is {abs(diff.mae_difference_kt):.2f} kt {comparison_word} than ridge; '
      f'the paired difference is {diff.mae_difference_kt:.2f} kt (95% interval {diff.ci_low:.2f} to {diff.ci_high:.2f}), which {decisive}. '
      f'The paper-width model reaches {original.mae_kt:.2f} kt MAE on this cohort, compared with the published 8.22 kt on the smaller matched cohort.')
    width_diff=paired.query('model == "paper_mlp" and reference == "compact_raw"').iloc[0]
    p(f'The paper-width minus compact difference is {width_diff.mae_difference_kt:.2f} kt '
      f'(95% interval {width_diff.ci_low:.2f} to {width_diff.ci_high:.2f}). This does not establish a clear accuracy advantage '
      'for either architecture. The compact ensemble has substantially fewer parameters, but uses three members rather than one.')
    p(f'Three PCs retain {100*resources.loc["compact_pca3","retained_variance"]:.1f}% of predictor variance and yield '
      f'{scores.loc["compact_pca3","mae_kt"]:.2f} kt MAE. Retaining 80% requires {int(compressed.inputs)} PCs and yields '
      f'{scores.loc["compact_pca80","mae_kt"]:.2f} kt MAE. PCA preserves input variance, not necessarily information about the target. '
      f'The raw compact network has {int(resources.loc["compact_raw","parameters_per_member"]):,} parameters per member, '
      f'versus {int(resources.loc["paper_mlp","parameters_per_member"]):,} at paper width; ensemble totals are reported separately.')
    p(f'Rapid intensification (observed change at least 30 kt) includes {int(rapid.ri_cases)} test cases. The main model has '
      f'{rapid.ri_mae_kt:.2f} kt MAE and {100*rapid.recall:.1f}% threshold recall on these cases. '
      'The error plots examine extreme-change bias; the case study includes both median and maximum storm error among non-invest IDs '
      'with at least eight initializations. Average accuracy alone does not establish reliability for rare severe changes.')
    story.append(FrameBreak())
    h('5. Reflections')
    p('Historical scarcity, annual PCA information loss, and conditional-risk sensitivity lead to the neural experiment. '
      'The 44 annual records inform the question; SHIPS supplies neural inputs and labels. Predictive skill must be '
      'tested against outcomes rather than inferred from explained variance.')
    p('<b>Exploratory practical extension.</b> On 876 non-invest cases, the final compact model has 8.70 kt MAE versus '
      '10.60 kt for ridge. A separate frozen development ensemble uses a 7.5 kt review threshold selected for 80% '
      'empirical RI recall on 2017-2018 validation. In 2019-2020 it identifies 42/52 RI cases, but sends 242 cases '
      'for review, including 200 without RI. This extension follows inspection of the primary test results; '
      'fresh seasons and independent calibration are required. It demonstrates a workload tradeoff, not an operational warning policy.')
    p('Next steps are fresh-season validation, matching the paper cohort, reconciling storm IDs, and measuring analyst '
      'workload. The archived demo performs real forward passes; intensity-change regression does not supply a '
      'calibrated landfall probability or emergency spending threshold.')
    h('6. References')
    refs=[
      '[1] W. Xu, K. Balaguru, A. August, N. Lalo, N. Hodas, M. DeMaria, and D. Judi. "Deep Learning Experiments for Tropical Cyclone Intensity Forecasts." Weather and Forecasting, 36, 1453-1470, 2021. doi:10.1175/WAF-D-20-0104.1.',
      '[2] W. Xu et al. Supporting dataset, version 1, Zenodo, 2021. doi:10.5281/zenodo.4784610. Author code: github.com/DOE-ICoM/tropicalcyclone_MLP, commit 73800596.',
      '[3] PyTorch contributors. PyTorch documentation, version 2.15.0. pytorch.org/docs. Scikit-learn contributors. User Guide, version 1.8.0. scikit-learn.org/stable/user_guide.html.',
      '[4] Scientific Python contributors. NumPy 2.2.6 (numpy.org); pandas 2.3.3 (pandas.pydata.org); SciPy 1.16.2 (scipy.org); Matplotlib 3.10.7 (matplotlib.org).',
      '[5] Project tooling: Python 3.13.7 (python.org); Jupyter nbformat 5.10.4 and nbconvert 7.16.6 (jupyter.org); ReportLab 5.1.3 (reportlab.com); pypdf 7.2.0 (pypdf.readthedocs.io). Exact dependencies and attribution are in the repository.'
    ]
    for ref in refs: story.append(Paragraph(ref,small))
    doc.build(story)
    pages=len(PdfReader(out).pages)
    assert pages <= 2, f'Report exceeds two pages: {pages}'
    return out


def poster(scores, paired, resources, ri):
    out=ROOT/'poster/huang_hurricane_intensity_poster.pdf'; out.parent.mkdir(exist_ok=True)
    W,H=2592,1728
    c=canvas.Canvas(str(out),pagesize=(W,H)); c.setTitle('Deep Learning for Tropical Cyclone Intensity Forecasting'); c.setAuthor('Kimberly Huang')
    c.setFillColor(colors.HexColor(NAVY)); c.rect(0,H-300,W,300,fill=1,stroke=0)
    c.setFillColor(colors.white); c.setFont('SansBold',68)
    c.drawString(66,H-100,'Deep Learning for Tropical Cyclone Intensity Forecasting')
    c.setFont('Sans',32); c.drawString(66,H-164,'Reproducing a published MLP and testing whether PCA preserves forecast skill')
    c.setFont('Sans',27); c.drawString(66,H-231,'Kimberly Huang  |  Columbia University  |  STAT UN3108: Applied Deep Learning and AI  |  Fall 2026')
    x1,x2,x3=66,908,1750; width=776
    def block(text,x,y,size=27,bold=False,color=NAVY):
        style=ParagraphStyle('poster',fontName='SansBold' if bold else 'Sans',fontSize=size,leading=size*1.34,textColor=colors.HexColor(color))
        p=Paragraph(text,style); _,h=p.wrap(width,2000); p.drawOn(c,x,y-h); return y-h-17
    def section(text,x,y):
        c.setStrokeColor(colors.HexColor('#c8d7df')); c.setLineWidth(2); c.line(x,y+12,x+width,y+12)
        return block(text,x,y-5,36,True,TEAL)
    main=scores.loc['compact_raw']; diff=paired.query('model == "compact_raw" and reference == "ridge"').iloc[0]
    y=section('Research question',x1,1375)
    y=block('Historical event scarcity and uneven weather-factor retention motivate a test: can a compact MLP preserve forecast skill?',x1,y,29)
    y=block('Target: V(t + 24 h) - V(t), in knots.<br/>Unit: one storm initialization.',x1,y)
    y=section('Paper and data',x1,y-14)
    y=block('Xu et al. (2021), Fig. 2 and Table 5 [1]. The SHIPS archive [2] provides 121 storm, atmospheric, and ocean predictors.',x1,y)
    for label,value in [('Development / validation','56,562 / 793 cases'),('Final training through 2018','58,995 cases'),('Independent 2019-2020 test','1,348 cases')]:
        c.setFont('Sans',26); c.setFillColor(colors.HexColor(NAVY)); c.drawString(x1,y-27,label)
        c.setFont('SansBold',26); c.drawRightString(x1+width,y-27,value); y-=53
    y=block('Year-separated splits; training-only scaling, imputation, and PCA. Remove one duplicate and flag two invalid distance values.',x1,y,25)
    y=section('Model and controlled extension',x1,y-10)
    y=block('<b>Paper width:</b> 121 → 2048 sigmoid → 2048 ReLU → 1 output.<br/><b>Compact:</b> 128 units in each hidden layer.',x1,y,26)
    y=block('Compare raw inputs, 3 PCs, and 80%-variance PCA using the same compact architecture and three seeds. Adam minimizes absolute error.',x1,y,26)
    y=block('Epochs selected on 2017-2018 validation. CPU budget: batch 256, at most 80 epochs.',x1,y,25)
    assert y>175, f'Poster column 1 overflow: {y}'

    y=section('Independent test results',x2,1375)
    y=block(f'<b>{main.mae_kt:.2f} kt MAE</b> for the raw-feature compact ensemble.<br/>95% storm-ID bootstrap interval: {main.mae_ci_low:.2f}-{main.mae_ci_high:.2f} kt.',x2,y,32)
    chart_top=y-20; plot_x=x2+305; plot_w=350
    chart_labels={'persistence':'Persistence','ridge':'Ridge','paper_mlp':'Paper-width MLP','compact_raw':'Compact / raw',
                  'compact_pca3':'Compact / 3 PCs','compact_pca80':'Compact / 80% PCA'}
    maxval=max(scores.mae_ci_high)*1.04
    for i,(name,label) in enumerate(chart_labels.items()):
        yy=chart_top-i*60; row=scores.loc[name]
        c.setFillColor(colors.HexColor(NAVY)); c.setFont('Sans',25); c.drawString(x2,yy+8,label)
        c.setFillColor(colors.HexColor(TEAL if name=='compact_raw' else '#7895aa'))
        c.rect(plot_x,yy,row.mae_kt/maxval*plot_w,35,fill=1,stroke=0)
        c.setStrokeColor(colors.HexColor(NAVY)); c.setLineWidth(2)
        lo=plot_x+row.mae_ci_low/maxval*plot_w; hi=plot_x+row.mae_ci_high/maxval*plot_w
        c.line(lo,yy+17,hi,yy+17); c.line(lo,yy+11,lo,yy+23); c.line(hi,yy+11,hi,yy+23)
        c.setFillColor(colors.HexColor(NAVY)); c.setFont('SansBold',26); c.drawRightString(x2+width,yy+5,f'{row.mae_kt:.2f}')
    y=chart_top-6*60-7
    y=block('Figure 1. Test MAE (kt), with 95% intervals from 5,000 storm-ID bootstrap draws. Compact: three-seed means. Paper width: one seed.',x2,y,24)
    y=block(f'Raw compact minus ridge MAE: <b>{diff.mae_difference_kt:+.2f} kt</b><br/>Paired 95% interval: {diff.ci_low:+.2f} to {diff.ci_high:+.2f} kt.',x2,y,28)
    y=section('Compression and model size',x2,y-12)
    pca=resources.loc['compact_pca80']; pca3=resources.loc['compact_pca3']
    y=block(f'3 PCs retain {pca3.retained_variance*100:.1f}% of predictor variance.<br/>80% variance requires {int(pca.inputs)} PCs.',x2,y,28)
    y=block(f'Raw compact: <b>{int(resources.loc["compact_raw","parameters_per_member"]):,}</b> parameters per network.<br/>Paper width: <b>{int(resources.loc["paper_mlp","parameters_per_member"]):,}</b>.',x2,y,28)
    y=block('PCA retains input variance, not necessarily predictive information. The ablation tests this distinction.',x2,y,27)
    assert y>175, f'Poster column 2 overflow: {y}'

    y=section('Errors and interpretation',x3,1375)
    rapid=ri.loc['compact_raw']
    y=block(f'Rapid intensification: <b>{int(rapid.ri_cases)}</b> cases with observed change ≥30 kt.<br/>Compact raw MAE: <b>{rapid.ri_mae_kt:.2f} kt</b>.<br/>Threshold recall: <b>{rapid.recall*100:.1f}%</b>.',x3,y,29)
    y=block('A low overall MAE does not guarantee reliable forecasts of extreme changes. The repository includes both typical and high-error storm examples.',x3,y,27)
    y=section('Reproduction boundaries',x3,y-15)
    y=block(f'Published MLP: 8.22 kt MAE on 828 matched cases.<br/>Our paper-width MLP: {scores.loc["paper_mlp","mae_kt"]:.2f} kt on 1,348 archive cases.',x3,y,28)
    y=block('These cohorts are not directly comparable. PyTorch, batch size, stopping rules, and validation design also differ. This is an architectural reimplementation with a new controlled experiment.',x3,y,26)
    y=block('Only two seasons are tested. Upstream filling is inherited. Invest IDs can be reused or change when a storm is named; group independence is approximate.',x3,y,25)
    y=section('Practical significance',x3,y-14)
    y=block('Exploratory review prototype: a separate development model identifies <b>42/52 RI cases</b> among 876 non-invest cases, '
            'but flags <b>242 cases</b>, including 200 without RI.',x3,y,27)
    y=block('Its 7.5 kt review threshold is selected on 2017-2018 validation. The extension follows primary test inspection; '
            'fresh-season confirmation is required. The demo remains a historical forecast explorer.',x3,y,26)
    assert y>175, f'Poster column 3 overflow: {y}'
    c.setStrokeColor(colors.HexColor('#c8d7df')); c.line(66,166,W-66,166)
    c.setFillColor(colors.HexColor(GRAY)); c.setFont('Sans',24)
    c.drawString(66,123,'[1] Xu et al. (2021), Weather and Forecasting, 36, 1453-1470. doi:10.1175/WAF-D-20-0104.1')
    c.drawString(66,87,'[2] Xu et al., supporting data, Zenodo v1. doi:10.5281/zenodo.4784610. Tools: PyTorch, scikit-learn, NumPy, pandas, Matplotlib.')
    c.setFont('SansBold',24); c.drawString(66,43,'Code, data instructions, results, report, and demo: github.com/Kimberly-Huang/florida-hurricane-window-risk')
    c.showPage(); c.save()
    return out


def main():
    register_fonts(); results=read_results()
    paths=[report(*results),poster(*results)]
    for path in paths:
        reader=PdfReader(path)
        assert all(page.extract_text().strip() for page in reader.pages)
        print(f'{path.relative_to(ROOT)}: {len(reader.pages)} page(s)')


if __name__ == '__main__':
    main()
