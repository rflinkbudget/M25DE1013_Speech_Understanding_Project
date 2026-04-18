from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "presentation"
OUTPUT_PATH = OUTPUT_DIR / "Speech_Emotion_Project_Summary.pptx"
FIGURES_DIR = ROOT / "report" / "figures"


COLORS = {
    "navy": RGBColor(18, 35, 64),
    "blue": RGBColor(34, 82, 142),
    "teal": RGBColor(27, 122, 114),
    "orange": RGBColor(215, 126, 55),
    "gold": RGBColor(196, 154, 50),
    "cream": RGBColor(247, 244, 238),
    "light_blue": RGBColor(225, 236, 248),
    "light_teal": RGBColor(226, 242, 240),
    "light_orange": RGBColor(252, 237, 223),
    "dark": RGBColor(28, 32, 38),
    "gray": RGBColor(98, 104, 114),
    "white": RGBColor(255, 255, 255),
    "red": RGBColor(176, 52, 52),
    "green": RGBColor(46, 125, 50),
}


def set_slide_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, line_color=None, radius=False):
    shape_type = (
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    )
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = line_color or fill_color
    return shape


def add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text="",
    font_size=24,
    color=COLORS["dark"],
    bold=False,
    font_name="Aptos",
    align=PP_ALIGN.LEFT,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    p = frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.name = font_name
    run.font.color.rgb = color
    return box


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    bullets,
    font_size=21,
    color=COLORS["dark"],
    bullet_color=None,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP

    for idx, bullet in enumerate(bullets):
        p = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.level = 0
        p.space_after = Pt(8)
        p.bullet = True
        run = p.add_run()
        run.text = bullet
        run.font.size = Pt(font_size)
        run.font.name = "Aptos"
        run.font.color.rgb = color
        if bullet_color is not None:
            p.font.color.rgb = bullet_color

    return box


def add_footer(slide, text: str) -> None:
    add_textbox(
        slide,
        Inches(0.45),
        Inches(6.9),
        Inches(12.3),
        Inches(0.3),
        text=text,
        font_size=10.5,
        color=COLORS["gray"],
    )


def style_table(table, header_fill, body_fill):
    for row_idx, row in enumerate(table.rows):
        for col_idx, cell in enumerate(row.cells):
            fill = cell.fill
            fill.solid()
            fill.fore_color.rgb = header_fill if row_idx == 0 else body_fill
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = "Aptos"
                    run.font.size = Pt(12 if row_idx == 0 else 11)
                    run.font.bold = row_idx == 0
                    run.font.color.rgb = COLORS["dark"]
            if row_idx == 0:
                cell.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER


def build_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, COLORS["cream"])
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.55), COLORS["navy"])
    add_rect(slide, Inches(0), Inches(6.9), Inches(13.33), Inches(0.6), COLORS["navy"])

    add_textbox(
        slide,
        Inches(0.7),
        Inches(0.95),
        Inches(10.6),
        Inches(1.3),
        text="Speech Emotion Recognition\nProject Summary",
        font_size=28,
        bold=True,
        color=COLORS["navy"],
    )
    add_textbox(
        slide,
        Inches(0.75),
        Inches(2.3),
        Inches(5.5),
        Inches(3.2),
        text="Problem Statement",
        font_size=18,
        bold=True,
        color=COLORS["blue"],
    )
    add_bullets(
        slide,
        Inches(0.75),
        Inches(2.65),
        Inches(5.6),
        Inches(2.8),
        bullets=[
            "Infer human emotion directly from speech to support empathetic HCI, tutoring systems, and call analytics.",
            "Work on the RAVDESS speech corpus with 1,440 clips and 8 emotions: angry, calm, disgust, fearful, happy, neutral, sad, surprised.",
            "Address small-data challenges: speaker variation, class confusion, and limited generalization from acted speech.",
        ],
        font_size=19,
    )

    add_rect(slide, Inches(6.8), Inches(1.9), Inches(5.6), Inches(3.7), COLORS["light_blue"], radius=True)
    add_textbox(
        slide,
        Inches(7.1),
        Inches(2.15),
        Inches(5.0),
        Inches(0.5),
        text="Study Goal",
        font_size=18,
        bold=True,
        color=COLORS["navy"],
    )
    add_bullets(
        slide,
        Inches(7.1),
        Inches(2.55),
        Inches(4.9),
        Inches(2.2),
        bullets=[
            "Build a reproducible mel-spectrogram CNN baseline from the submitted notebook.",
            "Package code, report, and artifacts for clean professor submission.",
            "Benchmark the baseline against representative published RAVDESS SER results.",
        ],
        font_size=18,
    )

    add_textbox(
        slide,
        Inches(0.8),
        Inches(6.2),
        Inches(8.5),
        Inches(0.35),
        text="Prepared from the final GitHub submission package and CVPR-style report",
        font_size=13,
        color=COLORS["gray"],
    )
    add_footer(slide, "Speech Understanding Project | Nitin Awasthi and team")


def build_contribution_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, COLORS["white"])
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.55), COLORS["blue"])
    add_textbox(
        slide,
        Inches(0.7),
        Inches(0.75),
        Inches(6.8),
        Inches(0.6),
        text="Key Contributions and Implemented Pipeline",
        font_size=24,
        bold=True,
        color=COLORS["navy"],
    )

    add_rect(slide, Inches(0.7), Inches(1.55), Inches(12.0), Inches(1.0), COLORS["light_teal"], radius=True)
    steps = [
        ("Audio", COLORS["navy"]),
        ("Mel-spectrogram", COLORS["blue"]),
        ("3-block CNN", COLORS["teal"]),
        ("Softmax classifier", COLORS["orange"]),
        ("Emotion label", COLORS["gold"]),
    ]
    x_positions = [0.95, 3.1, 5.35, 7.55, 10.0]
    for idx, ((label, color), xpos) in enumerate(zip(steps, x_positions, strict=True)):
        add_rect(slide, Inches(xpos), Inches(1.78), Inches(1.8), Inches(0.55), color, radius=True)
        add_textbox(
            slide,
            Inches(xpos + 0.08),
            Inches(1.9),
            Inches(1.64),
            Inches(0.25),
            text=label,
            font_size=14,
            bold=True,
            color=COLORS["white"],
            align=PP_ALIGN.CENTER,
        )
        if idx < len(steps) - 1:
            add_textbox(
                slide,
                Inches(xpos + 1.92),
                Inches(1.9),
                Inches(0.3),
                Inches(0.3),
                text="→",
                font_size=20,
                bold=True,
                color=COLORS["gray"],
                align=PP_ALIGN.CENTER,
            )

    add_textbox(
        slide,
        Inches(0.8),
        Inches(2.95),
        Inches(5.3),
        Inches(0.4),
        text="What we delivered",
        font_size=18,
        bold=True,
        color=COLORS["blue"],
    )
    add_bullets(
        slide,
        Inches(0.8),
        Inches(3.3),
        Inches(5.5),
        Inches(2.4),
        bullets=[
            "Converted the Colab notebook into a reproducible Python package with training and prediction entry points.",
            "Saved report-ready plots, metrics, and a CVPR-format write-up.",
            "Uploaded codebase, README, requirements, and report to GitHub.",
        ],
        font_size=18,
    )

    add_rect(slide, Inches(6.55), Inches(2.95), Inches(5.7), Inches(2.55), COLORS["light_orange"], radius=True)
    add_textbox(
        slide,
        Inches(6.85),
        Inches(3.15),
        Inches(4.9),
        Inches(0.4),
        text="Important scope note",
        font_size=18,
        bold=True,
        color=COLORS["orange"],
    )
    add_bullets(
        slide,
        Inches(6.85),
        Inches(3.55),
        Inches(5.0),
        Inches(1.5),
        bullets=[
            "The implemented final system is the mel-spectrogram CNN baseline from the submitted notebook.",
            "The originally proposed wav2vec 2.0 and CNN-LSTM comparison was not completed experimentally.",
        ],
        font_size=17,
    )
    add_footer(slide, "Contribution emphasis: reproducibility, packaging, and honest reporting of implemented scope")


def build_results_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, COLORS["cream"])
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.55), COLORS["teal"])
    add_textbox(
        slide,
        Inches(0.7),
        Inches(0.72),
        Inches(6.0),
        Inches(0.5),
        text="Experimental Setup and Project Results",
        font_size=24,
        bold=True,
        color=COLORS["navy"],
    )

    cards = [
        ("Setup", "RAVDESS speech\n80/20 stratified split\n22050 Hz, 3.0 s clips"),
        ("Model", "3 conv blocks\nBatchNorm + Dropout\n20 epochs, batch 32"),
        ("Metrics", "Test accuracy: 42.36%\nMacro F1: 0.36\nBest val acc: 44.10%"),
    ]
    lefts = [0.72, 3.22, 5.72]
    fills = [COLORS["light_blue"], COLORS["light_teal"], COLORS["light_orange"]]
    for (title, body), left, fill in zip(cards, lefts, fills, strict=True):
        add_rect(slide, Inches(left), Inches(1.35), Inches(2.15), Inches(1.35), fill, radius=True)
        add_textbox(
            slide,
            Inches(left + 0.16),
            Inches(1.53),
            Inches(1.8),
            Inches(0.3),
            text=title,
            font_size=17,
            bold=True,
            color=COLORS["navy"],
        )
        add_textbox(
            slide,
            Inches(left + 0.16),
            Inches(1.87),
            Inches(1.82),
            Inches(0.68),
            text=body,
            font_size=13.5,
            color=COLORS["dark"],
        )

    add_textbox(
        slide,
        Inches(0.82),
        Inches(2.95),
        Inches(2.9),
        Inches(0.35),
        text="What the model learned",
        font_size=18,
        bold=True,
        color=COLORS["blue"],
    )
    add_bullets(
        slide,
        Inches(0.82),
        Inches(3.28),
        Inches(3.0),
        Inches(2.2),
        bullets=[
            "Best-recognized classes: disgust, surprised, calm.",
            "Weakest classes: neutral and happy.",
            "Moderate overfitting is visible as train accuracy rises faster than validation accuracy.",
            "Split is clip-level, so results are not speaker-independent.",
        ],
        font_size=16.5,
    )

    slide.shapes.add_picture(
        str(FIGURES_DIR / "training_accuracy.png"),
        Inches(4.3),
        Inches(2.2),
        width=Inches(4.0),
        height=Inches(2.7),
    )
    slide.shapes.add_picture(
        str(FIGURES_DIR / "confusion_matrix.png"),
        Inches(8.55),
        Inches(2.0),
        width=Inches(4.25),
        height=Inches(3.25),
    )
    add_footer(slide, "Notebook-derived figures reflect the exact submitted experiment output")


def build_comparison_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, COLORS["white"])
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.55), COLORS["orange"])
    add_textbox(
        slide,
        Inches(0.68),
        Inches(0.72),
        Inches(7.8),
        Inches(0.5),
        text="Comparison with Published RAVDESS Results",
        font_size=24,
        bold=True,
        color=COLORS["navy"],
    )

    add_textbox(
        slide,
        Inches(0.72),
        Inches(1.18),
        Inches(11.9),
        Inches(0.35),
        text="These numbers are not perfectly apples-to-apples: papers differ in label setup, normalization, and speaker/split protocol.",
        font_size=13,
        color=COLORS["red"],
    )

    table_shape = slide.shapes.add_table(5, 5, Inches(0.6), Inches(1.7), Inches(12.1), Inches(3.65))
    table = table_shape.table
    headers = ["System", "Paper / Model", "RAVDESS setup", "Metric", "Reported result"]
    rows = [
        [
            "Our project",
            "Mel-spectrogram CNN baseline",
            "8 emotions, 80/20 stratified split",
            "Accuracy",
            "42.36%",
        ],
        [
            "Issa et al. (2020)",
            "1D deep CNN + fused acoustic features",
            "8 emotions, 5-fold random CV",
            "Average recall",
            "71.6%",
        ],
        [
            "Pepino et al. (2021)",
            "wav2vec 2.0 embeddings + dense classifier",
            "Matched 8-emotion RAVDESS setup",
            "Average recall",
            "84.1 ± 1.2%",
        ],
        [
            "Mostoles et al. (2021)",
            "Transfer-learning CNN features + KNN",
            "8 emotions, RAVDESS",
            "Accuracy",
            "93.57%",
        ],
    ]

    for idx, header in enumerate(headers):
        table.cell(0, idx).text = header
    for row_idx, row in enumerate(rows, start=1):
        for col_idx, value in enumerate(row):
            table.cell(row_idx, col_idx).text = value
    style_table(table, COLORS["light_orange"], COLORS["cream"])

    # Emphasize our row.
    for col_idx in range(5):
        cell = table.cell(1, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLORS["light_blue"]

    add_textbox(
        slide,
        Inches(0.75),
        Inches(5.65),
        Inches(12.0),
        Inches(0.8),
        text=(
            "Take-away: our packaged baseline is substantially below modern published RAVDESS results, "
            "especially transfer-learning and wav2vec-based systems, which points to representation learning "
            "and evaluation protocol as the main upgrade path."
        ),
        font_size=15,
        color=COLORS["dark"],
    )
    add_footer(slide, "Metrics from primary sources: Pepino 2021, Issa 2020, Mostoles 2021, and our submitted notebook/report")


def build_observations_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, COLORS["cream"])
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.55), COLORS["navy"])
    add_textbox(
        slide,
        Inches(0.7),
        Inches(0.72),
        Inches(8.0),
        Inches(0.5),
        text="Observations and Detailed Citations",
        font_size=24,
        bold=True,
        color=COLORS["navy"],
    )

    add_textbox(
        slide,
        Inches(0.75),
        Inches(1.45),
        Inches(5.7),
        Inches(0.35),
        text="Observations",
        font_size=18,
        bold=True,
        color=COLORS["blue"],
    )
    add_bullets(
        slide,
        Inches(0.75),
        Inches(1.8),
        Inches(5.8),
        Inches(4.5),
        bullets=[
            "The largest errors are among affectively close classes: neutral/calm/sad and happy/surprised/fearful.",
            "A simple CNN on mel-spectrograms is easy to reproduce, but it leaves a large performance gap versus SSL and transfer-learning methods.",
            "Literature comparisons must be interpreted carefully because RAVDESS protocols vary: 7 vs 8 emotions, random CV vs speaker splits, and UAR vs accuracy.",
            "Best next step: add a speaker-independent evaluation and implement the planned wav2vec 2.0 baseline.",
        ],
        font_size=16.5,
    )

    add_rect(slide, Inches(6.85), Inches(1.35), Inches(5.75), Inches(5.2), COLORS["white"], radius=True)
    add_textbox(
        slide,
        Inches(7.08),
        Inches(1.55),
        Inches(5.25),
        Inches(0.35),
        text="Detailed citations used in comparison",
        font_size=17,
        bold=True,
        color=COLORS["orange"],
    )
    citations = [
        "Livingstone, S. R., and Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). PLOS ONE, 13(5), e0196391. doi:10.1371/journal.pone.0196391",
        "Issa, D., Demirci, M. F., and Yazici, A. (2020). Speech emotion recognition with deep convolutional neural networks. Biomedical Signal Processing and Control, 59, 101894. doi:10.1016/j.bspc.2020.101894",
        "Pepino, L., Riera, P., and Ferrer, L. (2021). Emotion Recognition from Speech Using wav2vec 2.0 Embeddings. Proc. Interspeech 2021, 3400-3404. doi:10.21437/Interspeech.2021-703",
        "Mostoles, R., Griol, D., Callejas, Z., and Fernandez-Martinez, F. (2021). A proposal for emotion recognition using speech features, transfer learning and convolutional neural networks. Proc. IberSPEECH 2021, 56-60. doi:10.21437/IberSPEECH.2021-12",
    ]
    add_bullets(
        slide,
        Inches(7.08),
        Inches(1.95),
        Inches(5.15),
        Inches(4.4),
        bullets=citations,
        font_size=11.6,
        color=COLORS["dark"],
    )
    add_footer(slide, "5-slide summary deck generated from the final project repository")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_title_slide(prs)
    build_contribution_slide(prs)
    build_results_slide(prs)
    build_comparison_slide(prs)
    build_observations_slide(prs)

    prs.save(OUTPUT_PATH)
    print(f"Saved presentation to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
