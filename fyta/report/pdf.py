# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/report/pdf.py at commit
# 4999f4b (the styles and table helper); the sections are FYTA's.
# AGPL-3.0-or-later; see NOTICE.
"""PDF rendering of a :class:`~fyta.report.model.Report` (reportlab), with the
same sections as the HTML version. Table headings repeat across pages."""
from __future__ import annotations

import io
from html import escape as esc

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    LongTable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from fyta import display_units as du
from fyta.report.model import FAIL, PASS, UNCHECKED, WARN, Report, severity_of

_SEV_COLOUR = {FAIL: colors.HexColor("#b3261e"), WARN: colors.HexColor("#8a5a00"),
               PASS: colors.HexColor("#1e6b3a"), UNCHECKED: colors.HexColor("#5f6670")}
_SEV_BG = {FAIL: colors.HexColor("#fdecea"), WARN: colors.HexColor("#fff4dc"),
           PASS: colors.HexColor("#e7f5ec"), UNCHECKED: colors.HexColor("#eef0f3")}


def _styles():
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=8.5, leading=11)
    return {
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=18, spaceAfter=2),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=10),
        "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5),
        "kicker": ParagraphStyle("k", parent=body, textColor=colors.HexColor("#5f6670"),
                                 fontSize=8),
        "body": body,
        "muted": ParagraphStyle("m", parent=body, textColor=colors.HexColor("#5f6670")),
        "cell": ParagraphStyle("c", parent=body, fontSize=7.5, leading=9),
    }


def _table(head: list[str], rows: list[list], widths=None, status_col: int | None = None,
           statuses: list[str] | None = None) -> LongTable:
    st = _styles()
    data = [[Paragraph(f"<b>{esc(h)}</b>", st["cell"]) for h in head]]
    for r in rows:
        data.append([Paragraph(esc(str(v)), st["cell"]) for v in r])
    t = LongTable(data, colWidths=widths, repeatRows=1)
    style = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
             ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dde1e6")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if status_col is not None and statuses:
        for i, s in enumerate(statuses, start=1):
            if s in _SEV_BG and s != PASS:
                style.append(("BACKGROUND", (status_col, i), (status_col, i), _SEV_BG[s]))
    t.setStyle(TableStyle(style))
    return t


def _u(v, kind: str, spec: str = ".1f") -> str:
    """An SI number in the report's units, without the unit."""
    return du.number(v, kind, spec, none="-")


def _h(name: str, kind: str) -> str:
    return du.label(name, kind)


def render_pdf(r: Report) -> bytes:
    """The report as a PDF, in the units it was built in."""
    with du.using(*r.units):
        return _render_pdf(r)


def _render_pdf(r: Report) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    page_w = landscape(A4)[0]
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=14 * mm,
                            rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"{r.project_name} - FYTA report", author=r.settings.author)
    story: list = [Paragraph("FYTA · THERMAL ASSESSMENT", st["kicker"]),
                   Paragraph(esc(r.project_name), st["h1"])]
    # The same block, in the same order, as the HTML report's header.
    meta = [["Design", r.design_file], ["Tool / variant", f"{r.tool} / {r.variant}"],
            ["Revision", r.settings.revision or "-"],
            ["Prepared by", r.settings.author or "-"], ["Generated", r.generated],
            ["FYTA", r.fyta_version], ["Units", du.describe()]]
    if r.fingerprint():
        meta.append(["Fingerprint", r.fingerprint()])
    mt = Table([[Paragraph(esc(a), st["muted"]), Paragraph(esc(b), st["body"])]
                for a, b in meta], colWidths=[35 * mm, 200 * mm])
    story += [mt, Spacer(1, 4 * mm), Paragraph("1 · Summary", st["h2"])]
    sev, head, why = r.verdict()
    banner = Table([[Paragraph(f"<b>{esc(head)}</b><br/>{esc(why)}", st["body"])]],
                   colWidths=[page_w - 28 * mm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), _SEV_BG.get(sev, _SEV_BG[UNCHECKED])),
        ("LINEBEFORE", (0, 0), (0, -1), 4, _SEV_COLOUR.get(sev, _SEV_COLOUR[UNCHECKED])),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    w, h = r.board_size_mm
    board = du.fmt_dims((w, h), du.LENGTH_BIG, ".0f", " × ")
    story += [banner, Spacer(1, 3 * mm), Paragraph(
        f"Hottest point <b>{du.fmt(r.t_max_c, du.TEMP)}</b> at "
        f"{du.fmt_g(r.ambient_c, du.TEMP)} ambient; {r.total_power_w:.3g} W in "
        f"{r.hot_count} part(s). Board "
        f"{board}, "
        f"{r.layer_count} copper layers, {du.fmt(r.board_thickness_mm, du.LENGTH, '.2f')}.",
        st["body"])]
    for f in r.findings:
        story.append(Paragraph(f"<b>[{esc(f.severity.lower())}]</b> {esc(f.title)} - "
                               f"{esc(f.detail)}", st["body"]))

    story.append(Paragraph("2 · Part temperatures and margins", st["h2"]))
    story.append(Paragraph("Budget used = (Tj - ambient) / (Tj max - ambient); over 100 % "
                           "fails, 85 % and over warns. FEM: the board model alone; FEM + 2R: "
                           "with the two-resistor package model; FEM + pad tie: no package "
                           "model, its pads tied together by a default fallback 1 K/W. ΨJT "
                           "and ΨJB are the JEDEC "
                           "characterisation parameters as mounted on this board: (Tj - T "
                           "case) / power and (Tj - the board at the package's edge) / power.",
                           st["muted"]))
    if r.parts:
        rows = [[p["designator"], p["status"],
                 "-" if p["budget_used"] is None else f"{100 * p['budget_used']:.0f} %",
                 _u(p["t_junction_c"], du.TEMP), _u(p["tj_max_c"], du.TEMP, ".0f"),
                 _u(p["t_case_c"], du.TEMP), _u(p["t_board_c"], du.TEMP),
                 _u(p.get("psi_jt"), du.TRES, ".3g"), _u(p.get("psi_jb"), du.TRES, ".3g"),
                 f"{p['power_w']:.3g}", p["level"], p["footprint"]]
                for p in r.parts]
        story.append(_table(["Part", "Status", "Budget used", _h("Tj", du.TEMP),
                             _h("Tj max", du.TEMP), _h("T case", du.TEMP),
                             _h("T board", du.TEMP), _h("ΨJT", du.TRES), _h("ΨJB", du.TRES),
                             "Power (W)", "Model", "Footprint"],
                            rows, status_col=1,
                            statuses=[severity_of(p["status"]) for p in r.parts]))
    else:
        story.append(Paragraph("No part has a power.", st["muted"]))

    story.append(Paragraph("3 · Part inputs and their sources", st["h2"]))
    if r.inputs:
        story.append(_table(
            ["Part", "Power (W)", "Power from", "Package", "Package from", _h("θJC", du.TRES),
             _h("θJB", du.TRES), _h("Tj max", du.TEMP), "Library source"],
            [[i["designator"], f"{i['power_w']:.3g}", i["power_from"], i["package"] or "-",
              i["package_from"] or "-", _u(i["theta_jc"], du.TRES, ".3g"),
              _u(i["theta_jb"], du.TRES, ".3g"), _u(i["tj_max_c"], du.TEMP, ".0f"),
              i["library_source"]] for i in r.inputs],
            widths=[16 * mm, 18 * mm, 30 * mm, 30 * mm, 30 * mm, 18 * mm, 18 * mm, 18 * mm,
                    None]))
    if r.heatsinks:
        story.append(Paragraph("Heatsinks", st["h3"]))
        story.append(_table(
            ["Part", "Heatsink", "Joined to", _h("T sink", du.TEMP), _h("T air", du.TEMP),
             "Heat (W)", _h("θSA", du.TRES), "Model"],
            [[s["designator"], s["description"], s["attached"], _u(s["t_sink_c"], du.TEMP),
              _u(s["t_air_c"], du.TEMP), f"{s['heat_w']:.3g}",
              _u(s["theta_sa"], du.TRES, ".3g"), s["how"]] for s in r.heatsinks],
            widths=[14 * mm, 60 * mm, 16 * mm, 16 * mm, 16 * mm, 14 * mm, 16 * mm, None]))

    story.append(Paragraph("4 · Temperature maps", st["h2"]))
    for f in r.figures:
        img = Image(io.BytesIO(f.png))
        scale = min((page_w - 28 * mm) * 0.62 / img.imageWidth, 120 * mm / img.imageHeight)
        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale
        story.append(KeepTogether([img, Paragraph(esc(f.caption), st["muted"]),
                                   Spacer(1, 3 * mm)]))
    story.append(_table(["Layer", _h("T max", du.TEMP), _h("T mean", du.TEMP),
                         _h("Hotspot", du.LENGTH)],
                        [[la["name"], _u(la["t_max_c"], du.TEMP), _u(la["t_mean_c"], du.TEMP),
                          f"{_u(la['hotspot_xy_mm'][0], du.LENGTH)}, "
                          f"{_u(la['hotspot_xy_mm'][1], du.LENGTH)}"]
                         for la in r.layers]))

    story.append(Paragraph("5 · Where the heat goes", st["h2"]))
    story.append(_table(["Route", "Power (W)", "Share"],
                        [[k, f"{v:.3g}", f"{s:.1f} %"] for k, v, s in r.routes]))
    for c in r.convection:
        story.append(Paragraph("• " + esc(c), st["body"]))
    sv = r.solver
    story.append(Paragraph(
        f"Mesh {sv['nodes']} nodes × {sv['layers']} layers, {sv['triangles']} triangles, "
        f"{sv['barrels']} barrels; {sv['unknowns']} unknowns solved in {sv['seconds']:.1f} s "
        f"({sv['iterations']} iterations, "
        f"{'converged' if sv['converged'] else 'NOT converged'}); energy balance error "
        f"{sv['balance_error_w']:.2g} W.", st["muted"]))
    keys = ("case to air", "heatsink", "vias", "coin", "laminate", "board face to air",
            "sideways")
    route_rows = [[p["designator"], f"{p['power_w']:.3g}"]
                  + [f"{p['routes'].get(k, 0.0):.3g}" for k in keys]
                  + [f"{100 * p['routes'].get('vias', 0.0) / p['power_w']:.0f} %"]
                  for p in r.parts if p.get("routes") and p["power_w"]]
    if route_rows:
        story.append(Paragraph("Each part's heat routes (W)", st["h3"]))
        story.append(Paragraph(
            "Net flows out of each part's footprint on its mounting layer; a neighbour's heat "
            "passing through mixes in. Via share: the share of its power going down its vias.",
            st["muted"]))
        story.append(_table(["Part", "Power", "Case to air", "Heatsink", "Vias", "Coin",
                             "Laminate", "Board face", "Sideways", "Via share"], route_rows))

    n = 6
    if r.scenarios:
        story.append(Paragraph(f"{n} · Scenarios", st["h2"]))
        n += 1
        for sc in r.scenarios:
            story.append(Paragraph(esc(sc["scenario"]["name"]), st["h3"]))
            for c in sc["changes"] or ["no changes"]:
                story.append(Paragraph("• " + esc(c), st["body"]))
            story.append(Paragraph(esc(sc["summary"]), st["body"]))
            story.append(_table(["Part", _h("As designed", du.TEMP), _h("Scenario", du.TEMP),
                                 _h("Change", du.DTEMP), "Status"],
                                [[p["designator"], _u(p["base_t_c"], du.TEMP),
                                  _u(p["t_c"], du.TEMP), _u(p["delta_k"], du.DTEMP, "+.1f"),
                                  f"{p['base_status']} to {p['status']}"]
                                 for p in sc["parts"]]))

    story.append(Paragraph(f"{n} · Conditions and stackup", st["h2"]))
    story.append(_table(["Condition", "Value"], [list(c) for c in r.conditions],
                        widths=[45 * mm, 120 * mm]))
    story.append(Spacer(1, 3 * mm))
    story.append(_table(["Ply", "Kind", _h("t", du.THIN), "Material", "k in-plane",
                         "k through", "Source"],
                        [[p.name, p.kind, _u(p.thickness_mm, du.THIN, ".4f"),
                          p.material + (" (default)" if p.assumed else ""), f"{p.k_xy:g}",
                          f"{p.k_z:g}", p.source] for p in r.stackup],
                        widths=[30 * mm, 22 * mm, 16 * mm, 40 * mm, 18 * mm, 18 * mm, None]))
    if r.design_files:
        story.append(Paragraph("Design files", st["h3"]))
        story.append(Paragraph(
            "The files this report was made from. The design fingerprint is a SHA-256 over "
            "their names and contents, the setup fingerprint one over the conditions, part "
            "powers and models, stackup and materials in the project file: a report matches "
            "a design when both do.", st["muted"]))
        story.append(_table(["File", "Modified", "Size (bytes)", "SHA-256"],
                            [[f["name"], f["modified"], f"{f['size']:,}", f["sha256"]]
                             for f in r.design_files],
                            widths=[80 * mm, 30 * mm, 24 * mm, None]))
        story.append(Spacer(1, 2 * mm))
        story.append(Paragraph(f"Design fingerprint {esc(r.design_hash)}<br/>"
                               f"Setup fingerprint {esc(r.setup_hash)}", st["muted"]))

    story.append(Paragraph(f"{n + 1} · Checklist", st["h2"]))
    if r.gaps:
        story.append(_table(["Priority", "Item", "Detail"],
                            [[g["priority"], g["title"] + (" (dismissed)" if g["dismissed"]
                                                           else ""),
                              g["detail"] + " " + g["action"]] for g in r.gaps],
                            widths=[20 * mm, 60 * mm, None]))
    else:
        story.append(Paragraph("Nothing open.", st["muted"]))

    story.append(Paragraph(f"{n + 2} · Accuracy, assumptions and limits", st["h2"]))
    for a in r.accuracy:
        story.append(Paragraph("• " + esc(a), st["body"]))
    story.append(Paragraph("Assumptions", st["h3"]))
    for a in r.assumptions:
        story.append(Paragraph("• " + esc(a), st["body"]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("FYTA is a design-aid tool. Treat its results as guidance and "
                           "validate against measurement.", st["muted"]))
    # The sign-off lines, as the HTML report ends with.
    third = (page_w - 28 * mm) / 3
    sign = Table([["", "", ""], [Paragraph(t, st["muted"])
                                for t in ("Prepared", "Reviewed", "Approved")]],
                 colWidths=[third] * 3, rowHeights=[12 * mm, None])
    sign.setStyle(TableStyle([("LINEBELOW", (i, 0), (i, 0), 0.8, colors.black)
                              for i in range(3)]
                             + [("LEFTPADDING", (0, 0), (-1, -1), 0),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 12)]))
    story.append(KeepTogether([Spacer(1, 6 * mm), sign]))

    def footer(canvas, doc_) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#5f6670"))
        canvas.drawString(14 * mm, 8 * mm, f"{r.project_name} · FYTA · {r.generated}")
        canvas.drawRightString(page_w - 14 * mm, 8 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
