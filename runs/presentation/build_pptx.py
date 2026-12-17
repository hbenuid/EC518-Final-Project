"""Build the EC518 final-presentation .pptx (Dec 9) from the Google deck's PowerPoint download.

    uv run --no-project --with python-pptx --with lxml python -I runs/presentation/build_pptx.py SRC.pptx BU_LOGO.png OUT.pptx

- theme like the ME 571 deck: white backgrounds, a BU-red bar along the top, the Boston University logo at the bottom
  right, Arial titles (28 pt, near-black) below the bar
- main deck for a 5-minute talk (title, overview, 4 method, 4 results, conclusions), then a "Backup" divider and every
  other slide, nothing deleted
- new result slides from runs/presentation/slides/*.png, the 4-policy GIF and the synced real-arm clip from
  runs/presentation/media/
"""

from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.shapes.picture import CT_Picture
from pptx.util import Emu, Inches, Pt

SRC, LOGO, OUT = (Path(a) for a in sys.argv[1:4])
HERE = Path(__file__).resolve().parent
CHARTS, MEDIA = HERE / "slides", HERE / "media"

BU_RED = RGBColor(0xCC, 0x00, 0x00)
INK = RGBColor(0x1E, 0x25, 0x2B)        # the deck's dk1
MUTED = RGBColor(0x59, 0x59, 0x59)
TITLE = dict(x=0.34, y=0.45, w=9.32, size=28)
LOGO_BOX = (Emu(7600950), Emu(4342130), Emu(914400), Emu(411480))   # as on the ME 571 master
BAR_BOX = (Emu(0), Emu(-4763), Emu(9144000), Emu(368301))
LOGO_LEFT, LOGO_TOP = 8.31, 4.75        # inches: keep text and pictures out of here on the main slides
VISUAL_W = 7.86                         # a 16:9 visual from x=0.34 ends at 8.20, left of the logo

prs = Presentation(str(SRC))
orig = {i + 1: s for i, s in enumerate(prs.slides)}
layouts = {lay.name: lay for lay in prs.slide_layouts}


# ---- theme ------------------------------------------------------------------------------------------------------------

def theme() -> None:
    master = prs.slide_masters[0]
    tree = master.shapes._spTree
    next_id = max(int(e.get("id")) for e in tree.iter(qn("p:cNvPr"))) + 1
    bar = master.shapes._spTree.add_autoshape(next_id, "BU red bar", "rect", *BAR_BOX)
    from pptx.shapes.autoshape import Shape
    s = Shape(bar, master.shapes)
    s.fill.solid()
    s.fill.fore_color.rgb = BU_RED
    s.line.fill.background()
    s.shadow.inherit = False
    _, rid = master.part.get_or_add_image_part(str(LOGO))
    pic = CT_Picture.new_pic(next_id + 1, "BU logo", "Boston University", rid, *LOGO_BOX)
    tree.append(pic)
    for lay in prs.slide_layouts:   # every layout white, as in ME 571
        for clr in lay._element.findall(f"{qn('p:cSld')}/{qn('p:bg')}//{qn('a:srgbClr')}"):
            clr.set("val", "FFFFFF")
        for clr in lay._element.findall(f"{qn('p:cSld')}/{qn('p:bg')}//{qn('a:schemeClr')}"):
            clr.set("val", "lt1")


# ---- helpers ----------------------------------------------------------------------------------------------------------

def place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def style_runs(tf, size=None, bold=None, color=None, font="Arial"):
    for p in tf.paragraphs:
        for r in p.runs:
            if font:
                r.font.name = font
            if size:
                r.font.size = Pt(size)
            if bold is not None:
                r.font.bold = bold
            if color is not None:
                r.font.color.rgb = color


def set_title(slide, text=None, lines=1, size=TITLE["size"]):
    t = slide.shapes.title
    if text is not None:
        t.text_frame.text = text
    place(t, TITLE["x"], TITLE["y"], TITLE["w"], 0.62 if lines == 1 else 1.05)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.LEFT
    style_runs(tf, size=size, bold=False, color=INK)
    return t


def drop_placeholders(slide, keep_title=True):
    for ph in list(slide.placeholders):
        if keep_title and ph.placeholder_format.type == 1:
            continue
        ph._element.getparent().remove(ph._element)


def new_slide(title=None, lines=1):
    s = prs.slides.add_slide(layouts["CONTENT"])
    drop_placeholders(s, keep_title=title is not None)
    if title is not None:
        set_title(s, title, lines)
    return s


def textbox(slide, x, y, w, h, paras, size=16, color=INK, bullets=False, space_after=6):
    """paras: list of str or (str, dict(bold=..., size=..., color=...))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, item in enumerate(paras):
        text, opt = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = text
        r.font.name = "Arial"
        r.font.size = Pt(opt.get("size", size))
        r.font.bold = opt.get("bold", False)
        r.font.color.rgb = opt.get("color", color)
        p.space_after = Pt(opt.get("space_after", space_after))
        if bullets and opt.get("bullet", True):
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.22)))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
    return tb


def chart_slide(png, x=0.34, y=TITLE["y"], w=VISUAL_W):
    s = new_slide()
    s.shapes.add_picture(str(png), Inches(x), Inches(y), Inches(w))
    return s


LOGO_RECT = (8.29, 4.73, 9.33, 5.22)


def _rect(sh):
    return tuple(v / 914400 for v in (sh.left, sh.top, sh.left + sh.width, sh.top + sh.height))


def _hits_logo(r):
    return r[0] < LOGO_RECT[2] and r[2] > LOGO_RECT[0] and r[1] < LOGO_RECT[3] and r[3] > LOGO_RECT[1]


def _text_only(sh):
    """A text box with no fill: it can be narrowed instead of shrinking the whole slide."""
    if not sh.has_text_frame or sh.shape_type not in (17, 14):
        return False
    try:
        return sh.fill.type is None or sh.fill.type == 5   # none or background
    except Exception:
        return True


def _scale_fonts(sh, s):
    frames = []
    if sh.has_text_frame:
        frames.append(sh.text_frame)
    if sh.has_table:
        tbl = sh.table
        for col in tbl.columns:
            col.width = Emu(int(col.width * s))
        for row in tbl.rows:
            row.height = Emu(int(row.height * s))
            frames += [c.text_frame for c in row.cells]
    for tf in frames:
        for p in tf.paragraphs:
            for r in p.runs:
                if r.font.size:
                    r.font.size = Pt(round(r.font.size.pt * s * 2) / 2)


def bar_only(slide):
    """A slide whose content covers the logo's corner: no master graphics (a half-hidden logo looks broken), the bar
    drawn on the slide itself, behind everything."""
    slide._element.set("showMasterSp", "0")
    tree = slide.shapes._spTree
    sp = tree.add_autoshape(max(int(e.get("id")) for e in tree.iter(qn("p:cNvPr"))) + 1, "BU red bar", "rect",
                            *BAR_BOX)
    tree.remove(sp)
    tree.insert(2, sp)   # after nvGrpSpPr and grpSpPr: the bottom of the z-order
    from pptx.shapes.autoshape import Shape
    s = Shape(sp, slide.shapes)
    s.fill.solid()
    s.fill.fore_color.rgb = BU_RED
    s.line.fill.background()
    s.shadow.inherit = False


def fit_below_bar(slide):
    """Backup slides: the title under the bar, and the rest moved under it, shrunk (fonts too) only if it must be,
    and kept off the logo."""
    t = slide.shapes.title
    if t is not None:
        text = t.text_frame.text.strip()
        sizes = [r.font.size.pt for p in t.text_frame.paragraphs for r in p.runs if r.font.size]
        size = max(sizes) if sizes else 28
        per_line = 9.2 * 72 / (size * 0.52)
        lines = max(1, sum(-(-max(len(seg), 1) // int(per_line)) for seg in text.split("\n")))
        height = lines * size * 1.2 / 72 + 0.12
        t.left, t.top, t.width = Inches(TITLE["x"]), Inches(TITLE["y"]), Inches(TITLE["w"])
        t.height = Inches(height)
        t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        for p in t.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT
        style_runs(t.text_frame, color=INK, font=None)
        top = TITLE["y"] + height + 0.05
    else:
        top = 0.5
    others = []
    for sh in slide.shapes:
        if sh == t:
            continue
        if sh.is_placeholder and sh.placeholder_format.type == 13:   # slide number: right of the logo
            place(sh, 9.33, 5.1, 0.55, 0.4)
            continue
        others.append(sh)
    if not others:
        return
    x0, y0 = min(_rect(sh)[0] for sh in others), min(_rect(sh)[1] for sh in others)
    x1, y1 = max(_rect(sh)[2] for sh in others), max(_rect(sh)[3] for sh in others)
    cx = (x0 + x1) / 2

    def plan(bottom):
        if y0 >= top and y1 <= bottom:
            s, dy = 1.0, 0.0
            new = {id(sh): _rect(sh) for sh in others}
        else:
            s = min(1.0, (bottom - top) / (y1 - y0))
            new = {}
            for sh in others:
                a, b, c, d = _rect(sh)
                new[id(sh)] = (cx + (a - cx) * s, top + (b - y0) * s, cx + (c - cx) * s, top + (d - y0) * s)
        return s, new

    s, new = plan(5.45)
    blocking = [sh for sh in others if _hits_logo(new[id(sh)]) and not _text_only(sh)]
    if blocking:
        s2, new2 = plan(LOGO_RECT[1] - 0.03)
        if s2 >= 0.85 * s:   # clear the logo only when it costs little; else the slide covers it (as ME 571's do)
            s, new = s2, new2
    if any(_hits_logo(new[id(sh)]) and not _text_only(sh) for sh in others):
        bar_only(slide)
    for sh in others:
        a, b, c, d = new[id(sh)]
        if _hits_logo((a, b, c, d)) and _text_only(sh):
            c = LOGO_RECT[0] - 0.08
        unsized = sh.has_text_frame and any(r.font.size is None for p in sh.text_frame.paragraphs for r in p.runs)
        if s < 1.0 and unsized:   # a label in the inherited size keeps its box, so it doesn't wrap
            mx = (a + c) / 2
            w0 = sh.width / 914400
            a, c = mx - w0 / 2, mx + w0 / 2
        place(sh, a, b, c - a, d - b)
        if s < 1.0:
            _scale_fonts(sh, s)


# ---- main slides ------------------------------------------------------------------------------------------------------

def title_slide():
    s = orig[1]
    t, body, photo = s.shapes[0], s.shapes[1], s.shapes[2]
    place(t, 0.5, 1.0, 5.6, 2.1)
    style_runs(t.text_frame, size=32, bold=True, color=INK)
    place(body, 0.5, 3.35, 5.6, 1.1)
    paras = body.text_frame.paragraphs
    style_runs(body.text_frame, color=INK)
    for r in paras[0].runs:
        r.font.color.rgb = BU_RED
    h = 4.1
    w = h * photo.width / photo.height
    place(photo, 9.4 - w, 0.58, w, h)
    return s


def overview():
    s = orig[2]
    pic = s.shapes[0]
    place(pic, 0.34, TITLE["y"], VISUAL_W, VISUAL_W * 9 / 16)
    return s


def methods():
    s = orig[5]
    pic = next(sh for sh in s.shapes if sh.shape_type == 13)
    set_title(s, "Methods")
    crop = 0.06   # the diagram's empty band at the top, where the title sat over it
    pic.crop_top = crop
    w = VISUAL_W
    h = w * (1152 * (1 - crop)) / 2048
    y = 1.05
    place(pic, 0.34, y, w, h)
    # the outcome line still asked about encoder data (that comparison was dropped Dec 8): cover it
    sx, sy = w / 2048, h / (1152 * (1 - crop))
    px0, px1, py0, py1 = 312, 1990, 996, 1094
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.34 + px0 * sx), Inches(y + (py0 - 1152 * crop) * sy),
                             Inches((px1 - px0) * sx), Inches((py1 - py0) * sy))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    box.line.fill.background()
    box.shadow.inherit = False
    tf = box.text_frame
    tf.margin_left, tf.margin_top, tf.margin_bottom = Inches(0.02), 0, 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = "Does a delta model fitted on OptiTrack data beat domain randomization?"
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    style_runs(tf, size=9.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    return s


def asap():
    s = orig[20]
    set_title(s, "ASAP: learn a delta action, fine-tune in sim")
    shapes = {sh.shape_id: sh for sh in s.shapes}
    how, fig, res, cite = shapes[207], shapes[206], shapes[208], shapes[209]
    for sh in list(s.placeholders):
        if sh.placeholder_format.type == 13:
            sh._element.getparent().remove(sh._element)
    place(how, 0.34, 1.15, 3.7, 3.55)
    fw = 4.0
    place(fig, 4.3, 1.15, fw, fw * fig.height / fig.width)
    # result / limitation / for us: drop the empty paragraphs and say what we did
    tf = res.text_frame
    for p in list(tf.paragraphs):
        if not p.text.strip():
            p._p.getparent().remove(p._p)
    for p in tf.paragraphs:
        if p.text.startswith("For us"):
            runs = p.runs
            for r in runs[1:]:
                r._r.getparent().remove(r._r)
            runs[0].text = "For us: "
            r = p.add_run()
            r.text = "one Δ for 5 joints, from 35 min of OptiTrack data"
            r.font.bold = False
            r.font.size = runs[0].font.size
    res_y = 1.15 + fw * fig.height / fig.width + 0.12
    place(res, 4.3, res_y, LOGO_LEFT - 0.1 - 4.3, 4.70 - res_y)
    place(cite, 0.34, 4.85, 7.6, 0.45)
    style_runs(how.text_frame, size=13)    # Arial, as on every other slide of the talk
    style_runs(res.text_frame, size=12)
    return s


def old_future_work():
    """Thanu's Future work slide (backup now): its bullets sit in the title box."""
    s = orig[16]
    t = s.shapes.title
    pic = next(sh for sh in s.shapes if sh.shape_type == 13)
    place(t, TITLE["x"], TITLE["y"], TITLE["w"], 2.7)
    t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    style_runs(t.text_frame, color=INK, font=None)
    pw = 2.6
    place(pic, LOGO_LEFT - 0.1 - pw, 5.3 - pw * pic.height / pic.width, pw, pw * pic.height / pic.width)
    return s


def results():
    s = orig[15]
    set_title(s, "Results")
    tiles = s.shapes.add_picture(str(CHARTS / "tiles_results.png"), Inches(0.34), Inches(1.2), Inches(9.32))
    textbox(s, 0.34, 1.2 + tiles.height / 914400 + 0.15, 7.8, 0.7, [
        "Settled tip distance by OptiTrack, held-out targets. Δ = ASAP's delta action model."],
        size=14, color=MUTED)
    return s


def approaches():
    """Approach and literature on one slide: each method's idea, what its paper showed, what we did."""
    s = new_slide("Three approaches, two tested")
    cards = [
        ("Domain randomization\u00b9", "Train across many randomized sims",
         "Fetch arm pushing: 0.89 vs 0.0 success", "Us: tested (DR)", INK),
        ("ASAP delta model\u00b2", "Learn the gap from real data, fine-tune in sim",
         "Humanoid kick error: 61 \u2192 50\u00a0mm", "Us: tested, on OptiTrack data", INK),
        ("Actuator reality shaping\u00b3", "Make each joint track its sim model",
         "7-joint arm error: 37 \u2192 1.3\u00a0mm", "Us: skipped, out of time", BU_RED),
    ]
    w, gap, y, h = 2.9, 0.18, 1.15, 3.4
    for i, (head, idea, paper, us, col) in enumerate(cards):
        x = 0.34 + i * (w + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        box.adjustments[0] = 0.06
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xF2, 0xF2, 0xF2)
        box.line.fill.background()
        box.shadow.inherit = False
        textbox(s, x + 0.12, y + 0.12, w - 0.24, 0.75, [(head, dict(bold=True, size=19))])
        textbox(s, x + 0.12, y + 0.9, w - 0.24, 0.75, [idea], size=15)
        textbox(s, x + 0.12, y + 1.7, w - 0.24, 0.85, [("Paper: ", dict(bold=True, size=15)), paper], size=15,
                color=MUTED, space_after=0)
        textbox(s, x + 0.12, y + h - 0.62, w - 0.24, 0.5, [(us, dict(bold=True, size=15))], color=col)
    textbox(s, 0.34, 4.72, 7.8, 0.3, ["\u00b9 Peng et al., ICRA 2018.  \u00b2 He et al., RSS 2025.  "
                                      "\u00b3 Yamamori et al., arXiv 2607.02205, 2026."], size=10, color=MUTED)
    return s


def card(slide, x, y, w, h, fill=RGBColor(0xF2, 0xF2, 0xF2)):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.fill.background()
    box.shadow.inherit = False
    return box


def overview_minimal():
    s = new_slide("Overview")
    rows = [
        ("Problem", "Policies trained in sim miss their targets on our 3D-printed arm"),
        ("Approach", "Learn the gap from OptiTrack data (ASAP \u0394), fine-tune in sim"),
        ("Question", "Does it beat domain randomization on the real arm?"),
    ]
    for i, (label, text) in enumerate(rows):
        y = 1.25 + i * 1.15
        textbox(s, 0.34, y, 1.9, 0.9, [(label, dict(bold=True, size=24))], color=BU_RED)
        textbox(s, 2.3, y, 5.9, 1.0, [text], size=24)
    return s


def pipeline():
    s = new_slide("Methods")
    steps = [("Build", "printed arm"), ("Train", "reach policy, PPO in sim"), ("Collect", "OptiTrack data"),
             ("Fit \u0394", "fine-tune in sim"), ("Evaluate", "held-out targets")]
    w, gap, y, h = 1.7, 0.2, 1.45, 2.6
    for i, (head, line) in enumerate(steps):
        x = 0.34 + i * (w + gap)
        ours = head.startswith("Fit")
        card(s, x, y, w, h, RGBColor(0xFB, 0xE6, 0xE6) if ours else RGBColor(0xF2, 0xF2, 0xF2))
        textbox(s, x + 0.1, y + 0.18, w - 0.2, 0.5, [(str(i + 1), dict(bold=True, size=22))], color=BU_RED)
        textbox(s, x + 0.1, y + 0.75, w - 0.2, 0.6, [(head, dict(bold=True, size=22))])
        textbox(s, x + 0.1, y + 1.45, w - 0.2, 1.0, [line], size=17)
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.03), Inches(y + h / 2 - 0.1),
                                   Inches(gap - 0.06), Inches(0.2))
            a.fill.solid()
            a.fill.fore_color.rgb = RGBColor(0x99, 0x99, 0x99)
            a.line.fill.background()
            a.shadow.inherit = False
    # the user, 17:03: the reach policy is only a test task, chosen because it is easy to assess
    textbox(s, 0.34, y + h + 0.2, 7.8, 0.45,
            [("Why reaching: ", dict(bold=True, size=16, space_after=0))], size=16)
    tb = s.shapes[-1].text_frame.paragraphs[0]
    r = tb.add_run()
    r.text = "just an easy-to-assess task to test the method"
    r.font.name, r.font.size, r.font.bold = "Arial", Pt(16), False
    r.font.color.rgb = INK
    return s


def arm_photos():
    """The arm up close (the user's photos, Dec 7): what the encoders cannot see, and what OptiTrack tracks."""
    s = new_slide("Our 3D-printed arm, up close")
    photos = [("arm_photo_1.jpg", "Belt drives"),
              ("arm_photo_2.jpg", "Stepper motors"),
              ("arm_photo_3.jpg", "Cycloidal gearbox")]
    h, gap, y = 2.95, 0.3, 1.15
    w = h * 1200 / 1598
    for i, (name, caption) in enumerate(photos):
        x = 0.34 + i * (w + gap)
        s.shapes.add_picture(str(MEDIA / name), Inches(x), Inches(y), Inches(w), Inches(h))
        textbox(s, x, y + h + 0.03, w + gap, 0.4, [(caption, dict(bold=True, size=16))])
    textbox(s, 0.34, 4.55, 7.85, 0.7, [
        "Grey balls: OptiTrack markers on every link. The encoders sit on the motors, so they miss belt stretch "
        "and gear play."], size=15, color=MUTED)
    return s


def delta_model():
    s = new_slide("The \u0394 model learns what the sim gets wrong")
    textbox(s, 0.34, 1.2, 4.1, 3.4, [
        ("Record: ", dict(bold=True, size=17, space_after=0)),
        ("the DR policy's actions, and where OptiTrack saw the arm", dict(size=17)),
        ("Fit \u0394: ", dict(bold=True, size=17, space_after=0)),
        ("a correction added to each action, trained with PPO so the sim replays the real runs", dict(size=17)),
        ("Fine-tune: ", dict(bold=True, size=17, space_after=0)),
        ("keep training the policy in sim + \u0394", dict(size=17)),
        ("Deploy: ", dict(bold=True, size=17, space_after=0)),
        ("the policy alone; \u0394 stays in sim", dict(size=17)),
    ], size=17, space_after=12)
    fig = next(sh for sh in orig[20].shapes if sh.shape_type == 13)
    path = HERE / "media" / ("asap_fig." + fig.image.ext)
    path.write_bytes(fig.image.blob)
    fw = 4.0
    s.shapes.add_picture(str(path), Inches(4.25), Inches(1.35), Inches(fw))
    textbox(s, 4.25, 1.35 + fw * fig.height / fig.width + 0.1, 4.0, 0.5,
            ["ASAP\u2019s pipeline. He et al., RSS 2025"], size=11, color=MUTED)
    return s


def results_merged():
    """Results, like the Overview and Approaches slides (the user, 16:58): the title answers the Overview's question;
    the settled chart (its own title cropped off) beside three big-number cards. Replaces the tiles slide and the
    separate chart slide. Built on Thanu's 'Results' slide, orig[15]."""
    s = orig[15]
    set_title(s, "Δ beats domain randomization")
    textbox(s, 0.34, 1.0, 6.2, 0.35, ["Settled distance from the target, 7 held-out targets"], size=13, color=MUTED)
    crop = 0.18   # the chart's own title and subtitle
    pic = s.shapes.add_picture(str(CHARTS / "chart_e2_settled.png"), Inches(0.34), Inches(1.4), Inches(6.2))
    pic.crop_top = crop
    pic.height = Emu(int(pic.width * 900 * (1 - crop) / 1600))
    cards = [("30%", "closer: 42 vs 60 mm"),
             ("6 of 7", "targets closer, p = 0.047"),
             ("4 mm", "steadiest hold, vs 8 mm")]
    x, w, h, gap = 6.72, 2.94, 1.05, 0.12
    for i, (num, label) in enumerate(cards):
        y = 1.15 + i * (h + gap)
        card(s, x, y, w, h)
        textbox(s, x + 0.12, y + 0.06, w - 0.24, 0.55, [(num, dict(bold=True, size=30))], color=BU_RED)
        textbox(s, x + 0.12, y + 0.6, w - 0.24, 0.4, [label], size=14)
    return s


def before_after():
    """The real arm on one target, test-09, without and with Δ, side by side (the user, 17:14). Without: Lab 1
    (2026-12-08_e2, nominal r1), settled 66.7 mm by OptiTrack. With: Lab 2 (2026-12-09_e2c, nominal_delta r2),
    38.3 mm. Both from `simgap.analysis.e2_scores`; the GIFs are cut from the synced phone videos."""
    s = new_slide("Same target on the real arm: without vs with Δ")
    sides = [("Nominal, no Δ", "67 mm", MEDIA / "lab1_nominal_r1_test-09_synced_960.gif", MUTED),
             ("Nominal + Δ", "38 mm", MEDIA / "lab2_nominal_delta_r2_test-09_synced_960.gif", BU_RED)]
    w, gap = 4.55, 0.22
    for i, (label, dist, gif, col) in enumerate(sides):
        x = 0.34 + i * (w + gap)
        textbox(s, x, 1.0, w, 0.4, [(label, dict(bold=True, size=20))])
        tb = textbox(s, x, 1.38, w, 0.5, [(dist, dict(bold=True, size=26))], color=col)
        r = tb.text_frame.paragraphs[0].add_run()
        r.text = "  from the target"
        r.font.name, r.font.size, r.font.bold = "Arial", Pt(18), False
        r.font.color.rgb = INK
        s.shapes.add_picture(str(gif), Inches(x), Inches(1.95), Inches(w), Inches(w * 9 / 16))
    textbox(s, 0.34, 1.95 + w * 9 / 16 + 0.1, 7.8, 0.4,
            ["Test target 09, settled distance by OptiTrack. Left: Lab 1, Dec 8. Right: Lab 2, Dec 9."],
            size=13, color=MUTED)
    return s


def media_slide(title, path, poster=None):
    s = new_slide(title)
    w = 7.6
    h = w * 9 / 16
    if poster is None:
        s.shapes.add_picture(str(path), Inches(0.34), Inches(1.1), Inches(w), Inches(h))
    else:
        s.shapes.add_movie(str(path), Inches(0.34), Inches(1.1), Inches(w), Inches(h),
                           poster_frame_image=str(poster), mime_type="video/mp4")
    return s


def conclusions():
    s = new_slide("Conclusions and future work")
    head = dict(bold=True, size=26, bullet=False, space_after=8)
    textbox(s, 0.34, 1.05, 4.45, 3.55, [
        ("Conclusions", head),
        "Δ: 30% closer to the target",
        "Domain randomization alone didn't help",
        "OptiTrack sees what encoders miss",
    ], size=22, bullets=True, space_after=8)
    textbox(s, 4.95, 1.05, 4.6, 3.6, [   # wide enough that no bullet wraps: the last stays above the logo
        ("Future work", head),
        "More tracking data",
        "Reality shaping",
        "Δ model from encoders",
        "More policy fine-tuning",
        "Capture vibration and backlash",
        "Recheck our DR setup",
    ], size=22, bullets=True, space_after=8)
    return s


def backup_divider():
    s = prs.slides.add_slide(layouts["DIVIDER_DARK"])
    phs = {ph.placeholder_format.type: ph for ph in s.placeholders}
    t = phs[1]
    t.text_frame.text = "Backup"
    style_runs(t.text_frame, size=36, bold=True, color=INK)
    body = next((ph for k, ph in phs.items() if k != 1), None)
    if body is not None:
        body.text_frame.text = "For questions"
        style_runs(body.text_frame, size=18, color=MUTED)
    return s


def optitrack_video():
    """Backup "Data Collection using Optitrack" (Google deck slide 8): Kai's lab video in place of its still, which was
    the video's first frame and stays as the poster. The user's download is HEVC; media/optitrack_collection_h264.mp4
    is an H.264 copy (crf 22, sound kept) that PowerPoint plays on any machine. Not a GIF: the whole clip at 960 px and
    10 fps is 105 MB (handheld, so every pixel changes each frame)."""
    from io import BytesIO

    from pptx.shapes.picture import Picture
    s = orig[8]
    pic = next(sh for sh in s.shapes if isinstance(sh, Picture))
    for t in s._element.findall(qn("p:timing")):   # Google's click fade-in on the still, which goes below: drop it
        s._element.remove(t)
    s.shapes.add_movie(str(MEDIA / "optitrack_collection_h264.mp4"), pic.left, pic.top, pic.width, pic.height,
                       poster_frame_image=BytesIO(pic.image.blob), mime_type="video/mp4")
    pic._element.getparent().remove(pic._element)
    return s


# ---- build ------------------------------------------------------------------------------------------------------------

theme()
main = [
    title_slide(),
    overview_minimal(),
    approaches(),
    pipeline(),
    arm_photos(),
    media_slide("Collecting data with OptiTrack", MEDIA / "optitrack_collection_30-40s_720.gif"),   # Kai's video, 30-40 s
    media_slide("Same policy, both sims: Δ predicts the real arm", MEDIA / "sims_ghost_nominal_8x_960.gif"),
    chart_slide(CHARTS / "chart_delta_fit.png"),
    results_merged(),
    media_slide("Test target 02: nominal + Δ settles closest", MEDIA / "e2_four_policies_test-02_r1_960.gif"),
    before_after(),
    conclusions(),
]
backup = [backup_divider()]
thanu_methods = [overview(), methods(), asap()]   # Thanu's Methods diagram and ASAP slide, styled, now backup
backup += [chart_slide(CHARTS / f"chart_{n}.png") for n in ("e2_wiggle", "e2_hidden_gap", "sim_predicts_real",
                                                           "joint_gap")]
rest = [orig[i] for i in (3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21)]
for s in rest:
    if s is orig[16]:
        old_future_work()
    else:
        fit_below_bar(s)
optitrack_video()
backup += thanu_methods + rest

# A spoken draft for each main slide, about 3:50 in all at 130 words a minute with the GIF and the clip: the 5 minutes, split evenly (rubric).
NOTES = [
    "[~15 s. About 4:15 in all at an unhurried pace, about 45 s to spare. Speaker 1: slides 1–8 (~2:40); speaker 2: slides 9–12 (~1:35).]\n"
    "We're Benjamin and Thanu. Our project closes the sim-to-real gap on a low-cost robot arm we built: six joints, "
    "3D-printed, driven by steppers through belts and cycloidal gearboxes.",
    "[~25 s] Policies trained in simulation miss their targets on our 3D-printed arm: belts and gears have "
    "play, the motors lag, and the parts differ from the CAD. Our approach learns that gap from motion-capture "
    "data with ASAP's delta model and fine-tunes the policy in sim. Our question: does that beat domain randomization, the usual fix, on the real arm?",
    "[~25 s] Three ways to close the gap. Domain randomization trains across many randomized sims; on a Fetch "
    "arm it took pushing from 0 to 0.89 success. ASAP learns the gap from real data and fine-tunes in a corrected "
    "sim; on a humanoid it cut kick error from 61 to 50 mm. Actuator reality shaping makes each joint track its "
    "sim model; we planned it but ran out of time. We tested the first two.",    "[~35 s] Five steps. We built a six-joint printed arm with OptiTrack markers. We trained reaching policies "
    "with PPO in MuJoCo, a nominal one and a DR one. Reaching is just a test task: it's easy to score, by how far "
    "the tip stops from the target. We ran the DR policy on 30 training runs, recording the encoders and OptiTrack "
    "on one clock. From that we fitted the delta model for five joints, a correction added to each action so "
    "the sim replays the real arm, fine-tuned the policies in that corrected sim, and "
    "scored all four on held-out targets with OptiTrack, two to three rounds each.",
    "[~15 s] The arm up close. Steppers drive the joints through belts and, at the shoulder, a cycloidal gearbox. "
    "The encoders sit on the motors, so they miss the belts' stretch and the gears' play; the grey OptiTrack balls "
    "on each link see it.",
    "[~10 s; the GIF loops 11 s] Collecting the data in the lab: OptiTrack's cameras on the truss track the grey "
    "balls as the arm moves, and the laptop records them with the encoders on one clock.",
    "[~15 s; the GIF loops every 21 s] The nominal policy on the nine test targets, in both sims: solid with the "
    "delta, the blue ghost without. The original sim says the arm stops 33 millimeters from the target; with the "
    "delta, 61. The real arm stopped at 64.",
    "[~10 s] Over all the training runs, the original sim is off by about 6 degrees at the shoulder and elbow; with "
    "the delta, 1.5 on average.",
    "[~25 s. Speaker 2] The delta beats domain randomization. On the real arm, nominal plus delta settles 30% "
    "closer than the original policy, 42 against 60 millimeters, and closer on 6 of 7 test targets, p = 0.047. "
    "Domain randomization alone does no better than nominal, 63. And nominal plus delta holds the steadiest: 4 "
    "millimeters of tip motion against 8.",
    "[~20 s; the GIF runs 17 s] One test target, all four policies, each arm drawn where OptiTrack saw it. Watch where they settle: "
    "nominal plus delta ends 24 millimeters from the target, the others 65 to 87.",
    "[~20 s; both GIFs loop one 16 s run] The real arm on the same target, before and after. Left, the nominal "
    "policy stops 67 millimeters from the target; right, the same policy fine-tuned with the delta stops at 38. Each "
    "is our phone video beside the recording window: orange is where OptiTrack sees the arm.",
    "[~30 s] To conclude: learning the gap with the delta model put the arm 30% closer to its targets. Domain "
    "randomization alone didn't help: the gap is a steady offset the encoders cannot see, but OptiTrack can. Next: "
    "collect more tracking data, try reality shaping, fit the delta from encoders, spend more time fine-tuning "
    "the policies, capture the arm's vibration and backlash, and recheck whether "
    "our domain randomization was set up right. Thank you.",
]
assert len(NOTES) == len(main)
for s, text in zip(main, NOTES, strict=True):
    tf = s.notes_slide.notes_text_frame
    tf.text = text if not tf.text.strip() else tf.text + "\n\n" + text

every = main + backup
assert len({id(s) for s in every}) == len(every) == len(prs.slides), (len(every), len(prs.slides))
# The user, Dec 9 16:50: "delete all the extra backup slides". The deck is the talk only; Thanu's originals stay in the
# Google deck. The backup slides are still built above (so their functions keep working) and dropped here.
order = main
lst = prs.slides._sldIdLst
by_rid = {sid.rId: sid for sid in lst}
for sid in list(lst):
    lst.remove(sid)
kept = set()
for s in order:
    rid = next(r for r, sid in by_rid.items() if prs.part.related_part(r) is s.part)
    lst.append(by_rid[rid])
    kept.add(rid)
    s._element.attrib.pop("show", None)   # Thanu's skipped slides: ASAP is in the main deck now
for rid in by_rid:
    if rid not in kept:
        prs.part.drop_rel(rid)   # the slide, its notes and any media only it used leave the package
prs.save(str(OUT))
print("wrote", OUT, len(order), "slides")
