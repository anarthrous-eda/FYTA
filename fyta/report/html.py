# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/report/html.py at commit
# 4999f4b (the stylesheet and chip helpers); the sections are FYTA's.
# AGPL-3.0-or-later; see NOTICE.
"""HTML rendering of a :class:`~fyta.report.model.Report`.

The page styling (``_CSS``) is FYPA's report stylesheet
(fypa/report/html.py at commit a2c931c, AGPL-3.0-or-later), so the two
products' reports look alike.
"""
from __future__ import annotations

import base64
from html import escape as esc

from fyta import display_units as du
from fyta.report.model import FAIL, INFO, PASS, UNCHECKED, WARN, Report, severity_of

# FYPA's report stylesheet, unchanged.
_CSS = """
:root{--bg:#fff;--bg-alt:#f6f7f9;--fg:#1d1d1f;--muted:#5f6670;--border:#dde1e6;
--accent:#1a5fbf;--fail:#b3261e;--fail-bg:#fdecea;--warn:#8a5a00;--warn-bg:#fff4dc;
--warn-edge:#e0a400;--pass:#1e6b3a;--pass-bg:#e7f5ec;--na:#5f6670;--na-bg:#eef0f3}
*{box-sizing:border-box}
body{margin:0;background:#e9ecf0;color:var(--fg);
font:14px/1.45 "Segoe UI",system-ui,-apple-system,sans-serif}
.page{max-width:1000px;margin:24px auto;background:var(--bg);padding:40px 48px;
box-shadow:0 1px 4px rgba(0,0,0,.08)}
h1{font-size:26px;margin:0 0 4px}
h2{font-size:19px;margin:36px 0 12px;padding-bottom:6px;border-bottom:2px solid var(--fg)}
h3{font-size:15px;margin:22px 0 8px}
h3 .n{color:var(--muted);font-weight:500;margin-right:6px}
.muted{color:var(--muted)}
td.num,th.num,.num{font-variant-numeric:tabular-nums}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.hdr{display:flex;justify-content:space-between;gap:24px;flex-wrap:wrap;
border-bottom:1px solid var(--border);padding-bottom:16px}
.kicker{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.meta{display:grid;grid-template-columns:auto auto;gap:2px 14px;font-size:13px;margin:0}
.meta dt{color:var(--muted)}.meta dd{margin:0;overflow-wrap:anywhere}
.banner{display:flex;align-items:center;gap:18px;flex-wrap:wrap;margin:20px 0;
padding:14px 18px;border-radius:6px;border-left:6px solid}
.banner .big{font-size:20px;font-weight:700}
.banner.fail{border-color:var(--fail);background:var(--fail-bg)}.banner.fail .big{color:var(--fail)}
.banner.warn{border-color:var(--warn-edge);background:var(--warn-bg)}.banner.warn .big{color:var(--warn)}
.banner.pass{border-color:var(--pass);background:var(--pass-bg)}.banner.pass .big{color:var(--pass)}
.banner.na{border-color:var(--na);background:var(--na-bg)}.banner.na .big{color:var(--na)}
.counts{display:flex;gap:10px;margin-left:auto;flex-wrap:wrap}
.chip{display:inline-flex;align-items:center;gap:5px;padding:2px 9px;border-radius:999px;
font-size:12px;font-weight:600;white-space:nowrap}
.chip.fail{color:var(--fail);background:var(--fail-bg)}
.chip.warn{color:var(--warn);background:var(--warn-bg)}
.chip.pass{color:var(--pass);background:var(--pass-bg)}
.chip.na{color:var(--na);background:var(--na-bg)}
.chip.fail::before{content:"\\2716"}.chip.warn::before{content:"\\25B2"}
.chip.pass::before{content:"\\2714"}.chip.na::before{content:"\\-"}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:600;color:var(--muted);font-size:12px;
border-bottom:1px solid var(--fg);padding:6px 8px;vertical-align:bottom}
td{padding:6px 8px;border-bottom:1px solid var(--border);vertical-align:top}
td.num,th.num{text-align:right;white-space:nowrap}
td .chip+.chip{margin-top:3px}
td.bad{color:var(--fail);font-weight:600;background:var(--fail-bg)}
td.caution{color:var(--warn);font-weight:600;background:var(--warn-bg)}
td.nolimit{color:var(--na)}
tr.row-fail td:first-child{box-shadow:inset 4px 0 0 var(--fail)}
tr.row-warn td:first-child{box-shadow:inset 4px 0 0 var(--warn-edge)}
.scroll{overflow-x:auto}
.findings{list-style:none;margin:0;padding:0}
.findings li{display:grid;grid-template-columns:104px 1fr;gap:10px;padding:8px 0;
border-bottom:1px solid var(--border)}
.findings .what{font-weight:600}.findings .why{color:var(--muted);font-size:13px}
.rail{margin-top:40px;border-top:4px solid var(--fg);padding-top:4px}
.rail.fail{border-top-color:var(--fail)}.rail.warn{border-top-color:var(--warn-edge)}
.rail.pass{border-top-color:var(--pass)}
.rail-head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.rail-head h2{border:0;margin:10px 0 4px;padding:0;font-size:22px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0}
.kpi{background:var(--bg-alt);border-radius:6px;padding:10px 12px}
.kpi .l{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.kpi .v{font-size:19px;font-weight:600}.kpi .s{font-size:12px;color:var(--muted)}
.kpi.fail{background:var(--fail-bg)}.kpi.fail .v{color:var(--fail)}
.kpi.warn{background:var(--warn-bg)}.kpi.warn .v{color:var(--warn)}
.figs{display:grid;grid-template-columns:1fr 1fr;gap:14px}
figure{margin:0;border:1px solid var(--border);border-radius:6px;padding:8px;background:#fff}
figure img,figure svg{display:block;max-width:100%;height:auto;margin:0 auto}
figcaption{font-size:12px;color:var(--muted);margin-top:4px}
.na-line{padding:8px 12px;background:var(--na-bg);color:var(--na);border-radius:4px;font-size:13px}
.collapsed{padding:10px 14px;background:var(--bg-alt);border-radius:6px;font-size:13px}
.signoff{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:14px}
.signoff div{border-bottom:1px solid var(--fg);padding-top:28px;font-size:12px;color:var(--muted)}
.note{font-size:12px;color:var(--muted);margin-top:6px}
details>summary{cursor:pointer;color:var(--accent);font-size:13px;margin:8px 0}
.topo{overflow-x:auto;text-align:center}
@media (max-width:700px){.page{padding:20px 16px}.figs{grid-template-columns:1fr}
.signoff{grid-template-columns:1fr}.findings li{grid-template-columns:1fr}}
@media print{body{background:#fff}.page{box-shadow:none;margin:0;max-width:none;padding:0}
.rail{break-before:page}table,figure,.kpis{break-inside:avoid}thead{display:table-header-group}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

_CHIP = {FAIL: "fail", WARN: "warn", PASS: "pass", UNCHECKED: "na", INFO: "na"}
_GLYPH = {FAIL: "✖", WARN: "▲", PASS: "✔", UNCHECKED: "-", INFO: "-"}


def chip(sev: str, text: str) -> str:
    return f'<span class="chip {_CHIP.get(sev, "na")}">{esc(text)}</span>'


def _u(v, kind: str, spec: str = ".1f") -> str:
    """An SI number in the report's units, without the unit."""
    return du.number(v, kind, spec, none="-")


def _th(name: str, kind: str | None = None, num: bool = True) -> str:
    """A heading cell; with *kind* it names the report's unit."""
    text = du.label(name, kind) if kind is not None else name
    return f'<th class="num">{esc(text)}</th>' if num else f"<th>{esc(text)}</th>"


def _header(r: Report) -> str:
    # The same block, in the same order, in every report (and in the PDF):
    # what it is of, who made it and when, with what.
    rows = [("Design", r.design_file), ("Tool", r.tool), ("Variant", r.variant),
            ("Revision", r.settings.revision or "-"),
            ("Prepared by", r.settings.author or "-"), ("Generated", r.generated),
            ("FYTA", r.fyta_version), ("Units", du.describe())]
    if r.fingerprint():
        rows.append(("Fingerprint", r.fingerprint()))
    meta = "".join(f"<dt>{esc(k)}</dt><dd>{esc(str(v))}</dd>" for k, v in rows)
    rev = f"Rev {esc(r.settings.revision)} · " if r.settings.revision else ""
    return (f'<div class="hdr"><div><div class="kicker">FYTA · Thermal Assessment</div>'
            f'<h1>{esc(r.project_name)}</h1>'
            f'<div class="muted">{rev}Board temperatures and part margins, steady '
            f'state</div></div><dl class="meta">{meta}</dl></div>')


def _summary(r: Report) -> str:
    sev, head, why = r.verdict()
    c = r.counts
    counts = []
    if c.get("fail"):
        counts.append(chip(FAIL, f"{c['fail']} over limit"))
    if c.get("warn"):
        counts.append(chip(WARN, f"{c['warn']} over 85 %"))
    if c.get("unchecked"):
        counts.append(chip(UNCHECKED, f"{c['unchecked']} unchecked"))
    if c.get("pass"):
        counts.append(chip(PASS, f"{c['pass']} within"))
    out = ['<h2 id="summary">1 · Summary</h2>',
           f'<div class="banner {_CHIP.get(sev, "na")}"><div><div class="big">{_GLYPH[sev]} '
           f'{esc(head)}</div><div>{esc(why)}</div></div>'
           f'<div class="counts">{"".join(counts)}</div></div>']
    w, h = r.board_size_mm
    kpis = [("Hottest point", du.fmt(r.t_max_c, du.TEMP),
             f"ambient {du.fmt_g(r.ambient_c, du.TEMP)}"),
            ("Dissipated", f"{r.total_power_w:.3g} W", f"{r.hot_count} part(s)"),
            ("Board", du.fmt_dims((w, h), du.LENGTH_BIG, ".0f", " × "),
             f"{r.layer_count} layers, {du.fmt(r.board_thickness_mm, du.LENGTH, '.2f')}"),
            ("Parts", str(r.part_count), f"variant {r.variant}")]
    out.append('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="l">{esc(a)}</div><div class="v">{esc(b)}</div>'
        f'<div class="s">{esc(c_)}</div></div>' for a, b, c_ in kpis) + "</div>")
    if r.findings:
        out.append('<ul class="findings">' + "".join(
            f'<li><div>{chip(f.severity, f.severity.lower())}</div><div>'
            f'<div class="what">{esc(f.title)}</div><div class="why">{esc(f.detail)}</div>'
            f'</div></li>' for f in r.findings) + "</ul>")
    return "\n".join(out)


def _parts(r: Report, n: int) -> str:
    out = [f'<h2 id="parts">{n} · Part temperatures and margins</h2>',
           '<p class="muted">Budget used = (Tj - ambient) / (Tj max - ambient); over 100 % '
           "fails, 85 % and over warns. Model: FEM is the board model alone (the board under "
           "the part); FEM + 2R adds the part's two-resistor package model; FEM + pad tie is "
           "a part with no package model, its pads tied together by a default fallback "
           "1 K/W.</p>"]
    if not r.parts:
        out.append('<div class="na-line">No part has a power.</div>')
        return "\n".join(out)
    rows = []
    for p in r.parts:
        sev = severity_of(p["status"])
        cls = {FAIL: "row-fail", WARN: "row-warn"}.get(sev, "")
        bu = p["budget_used"]
        budget = "-" if bu is None else f"{100 * bu:.0f} %"
        rows.append(
            f'<tr class="{cls}"><td>{esc(p["designator"])}</td>'
            f'<td>{chip(sev, p["status"])}</td>'
            f'<td class="num">{budget}</td>'
            f'<td class="num">{_u(p["t_junction_c"], du.TEMP)}</td>'
            f'<td class="num">{_u(p["tj_max_c"], du.TEMP, ".0f")}</td>'
            f'<td class="num">{_u(p["t_case_c"], du.TEMP)}</td>'
            f'<td class="num">{_u(p["t_board_c"], du.TEMP)}</td>'
            f'<td class="num">{_u(p.get("psi_jt"), du.TRES, ".3g")}</td>'
            f'<td class="num">{_u(p.get("psi_jb"), du.TRES, ".3g")}</td>'
            f'<td class="num">{p["power_w"]:.3g}</td>'
            f'<td>{esc(p["level"])}</td><td>{esc(p["footprint"])}</td></tr>')
    out.append('<div class="scroll"><table><thead><tr><th>Part</th><th>Status</th>'
               '<th class="num">Budget used</th>' + _th("Tj", du.TEMP)
               + _th("Tj max", du.TEMP) + _th("T case", du.TEMP) + _th("T board", du.TEMP)
               + _th("ΨJT", du.TRES) + _th("ΨJB", du.TRES)
               + '<th class="num">Power (W)</th>'
               "<th>Model</th><th>Footprint</th></tr></thead><tbody>"
               + "".join(rows) + "</tbody></table></div>")
    if any(p.get("psi_jb") is not None or p.get("psi_jt") is not None for p in r.parts):
        out.append('<p class="muted">ΨJT and ΨJB are the JEDEC characterisation parameters '
                   "as mounted on this board: (Tj - T case) / power and (Tj - the board at "
                   "the package's edge) / power, the board read on the lead's pad at the "
                   "middle of the package's longest side. A measured case or board "
                   "temperature gives the junction as T + Ψ × power.</p>")
    return "\n".join(out)


def _inputs(r: Report, n: int) -> str:
    out = [f'<h2 id="inputs">{n} · Part inputs and their sources</h2>']
    if not r.inputs:
        out.append('<div class="na-line">No part has a power.</div>')
        return "\n".join(out)
    rows = "".join(
        f'<tr><td>{esc(i["designator"])}</td><td class="num">{i["power_w"]:.3g}</td>'
        f'<td>{esc(i["power_from"])}</td><td>{esc(i["package"] or "-")}</td>'
        f'<td>{esc(i["package_from"] or "-")}</td>'
        f'<td class="num">{_u(i["theta_jc"], du.TRES, ".3g")}</td>'
        f'<td class="num">{_u(i["theta_jb"], du.TRES, ".3g")}</td>'
        f'<td class="num">{_u(i["tj_max_c"], du.TEMP, ".0f")}</td>'
        f'<td class="muted">{esc(i["library_source"])}</td></tr>' for i in r.inputs)
    out.append('<div class="scroll"><table><thead><tr><th>Part</th>'
               '<th class="num">Power (W)</th><th>Power from</th><th>Package</th>'
               '<th>Package from</th>' + _th("θJC", du.TRES) + _th("θJB", du.TRES)
               + _th("Tj max", du.TEMP)
               + "<th>Library source</th></tr></thead><tbody>"
               + rows + "</tbody></table></div>")
    out.append(_heatsinks(r))
    return "\n".join(out)


def _heatsinks(r: Report) -> str:
    if not r.heatsinks:
        return ""
    rows = "".join(
        f'<tr><td>{esc(s["designator"])}</td><td>{esc(s["description"])}</td>'
        f'<td>{esc(s["attached"])}</td><td class="num">{_u(s["t_sink_c"], du.TEMP)}</td>'
        f'<td class="num">{_u(s["t_air_c"], du.TEMP)}</td>'
        f'<td class="num">{s["heat_w"]:.3g}</td>'
        f'<td class="num">{_u(s["theta_sa"], du.TRES, ".3g")}</td>'
        f'<td class="muted">{esc(s["how"])}</td></tr>' for s in r.heatsinks)
    return ("<h3>Heatsinks</h3><p class='muted'>θSA here is the sink's own: its rise over "
            "the air it sits in over the heat through it, radiation included.</p>"
            '<div class="scroll"><table><thead><tr><th>Part</th><th>Heatsink</th>'
            '<th>Joined to</th>' + _th("T sink", du.TEMP) + _th("T air", du.TEMP)
            + '<th class="num">Heat (W)</th>' + _th("θSA", du.TRES) + '<th>Model</th>'
            "</tr></thead><tbody>" + rows + "</tbody></table></div>")


def _maps(r: Report, n: int) -> str:
    out = [f'<h2 id="maps">{n} · Temperature maps</h2>']
    if r.figures:
        figs = []
        for f in r.figures:
            data = base64.b64encode(f.png).decode("ascii")
            figs.append(f'<figure><img alt="{esc(f.caption)}" src="data:image/png;base64,'
                        f'{data}"><figcaption>{esc(f.caption)}</figcaption></figure>')
        out.append('<div class="figs">' + "".join(figs) + "</div>")
    rows = "".join(
        f'<tr><td>{esc(la["name"])}</td><td class="num">{_u(la["t_max_c"], du.TEMP)}</td>'
        f'<td class="num">{_u(la["t_mean_c"], du.TEMP)}</td><td class="num">'
        f'{_u(la["hotspot_xy_mm"][0], du.LENGTH)}, {_u(la["hotspot_xy_mm"][1], du.LENGTH)}'
        '</td></tr>'
        for la in r.layers)
    out.append('<h3>Per layer</h3><table><thead><tr><th>Layer</th>'
               + _th("T max", du.TEMP) + _th("T mean", du.TEMP) + _th("Hotspot", du.LENGTH)
               + '</tr></thead><tbody>'
               + rows + "</tbody></table>")
    return "\n".join(out)


def _heat(r: Report, n: int) -> str:
    rows = "".join(f'<tr><td>{esc(k)}</td><td class="num">{v:.3g}</td>'
                   f'<td class="num">{s:.1f} %</td></tr>' for k, v, s in r.routes)
    sv = r.solver
    conv = "".join(f"<li>{esc(c)}</li>" for c in r.convection)
    state = "converged" if sv["converged"] else "NOT converged"
    return (f'<h2 id="heat">{n} · Where the heat goes</h2><table><thead><tr>'
            '<th>Route</th><th class="num">Power (W)</th><th class="num">Share</th>'
            "</tr></thead><tbody>" + rows + "</tbody></table><ul>" + conv + "</ul>"
            f'<p class="note">Mesh {sv["nodes"]} nodes × {sv["layers"]} layers, '
            f'{sv["triangles"]} triangles, {sv["barrels"]} barrels; {sv["unknowns"]} '
            f'unknowns solved in {sv["seconds"]:.1f} s ({sv["iterations"]} iterations, '
            f'{state}, {esc(str(sv["method"]))}); energy balance error '
            f'{sv["balance_error_w"]:.2g} W.</p>' + _part_routes(r))


def _part_routes(r: Report) -> str:
    rows = []
    for p in r.parts:
        rt = p.get("routes") or {}
        if not rt or not p["power_w"]:
            continue
        cells = "".join(f'<td class="num">{rt.get(k, 0.0):.3g}</td>' for k in _ROUTE_KEYS)
        vs = 100 * rt.get("vias", 0.0) / p["power_w"]
        rows.append(f'<tr><td>{esc(p["designator"])}</td>'
                    f'<td class="num">{p["power_w"]:.3g}</td>{cells}'
                    f'<td class="num">{vs:.0f} %</td></tr>')
    if not rows:
        return ""
    head = "".join(f'<th class="num">{esc(k)} (W)</th>' for k in _ROUTE_KEYS)
    return ("<h3>Each part's heat routes</h3><p class='muted'>Net heat flows out of each "
            "part's footprint on its mounting layer: off its case top, down the vias and "
            "copper coins and through the laminate under it, off the board's face there, and sideways in the "
            "copper (the rest). A neighbour's heat passing through mixes in. Via share: the "
            "share of its power going down its vias, a measure of how much they do.</p>"
            '<div class="scroll"><table><thead><tr><th>Part</th><th class="num">Power (W)'
            f'</th>{head}<th class="num">Via share</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


_ROUTE_KEYS = ("case to air", "heatsink", "vias", "coin", "laminate", "board face to air",
               "sideways")


def _scenarios(r: Report, n: int) -> str:
    out = [f'<h2 id="scenarios">{n} · Scenarios</h2>',
           '<p class="muted">Each scenario changes the setup as listed and is solved '
           "with the same model; temperatures are the junction (FEM + 2R) or the board under "
           "the part (FEM, FEM + pad tie), against the design as it is.</p>"]
    for sc in r.scenarios:
        changes = "".join(f"<li>{esc(c)}</li>" for c in sc["changes"]) or \
            "<li>no changes</li>"
        rows = "".join(
            f'<tr><td>{esc(p["designator"])}</td>'
            f'<td class="num">{_u(p["base_t_c"], du.TEMP)}</td>'
            f'<td class="num">{_u(p["t_c"], du.TEMP)}</td>'
            f'<td class="num">{_u(p["delta_k"], du.DTEMP, "+.1f")}</td>'
            f'<td>{esc(p["base_status"])} → {esc(p["status"])}</td></tr>'
            for p in sc["parts"])
        out.append(f'<h3>{esc(sc["scenario"]["name"])}</h3><ul>{changes}</ul>'
                   f'<p>{esc(sc["summary"])}</p><div class="scroll"><table><thead><tr>'
                   '<th>Part</th>' + _th("As designed", du.TEMP) + _th("Scenario", du.TEMP)
                   + _th("Change", du.DTEMP)
                   + "<th>Status</th></tr></thead><tbody>" + rows + "</tbody></table></div>")
    return "\n".join(out)


def _setup(r: Report, n: int) -> str:
    cond = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in r.conditions)
    rows = []
    for p in r.stackup:
        default = ' <span class="muted">(default)</span>' if p.assumed else ""
        rows.append(f'<tr><td>{esc(p.name)}</td><td>{esc(p.kind)}</td>'
                    f'<td class="num">{_u(p.thickness_mm, du.THIN, ".4f")}</td>'
                    f"<td>{esc(p.material)}{default}</td>"
                    f'<td class="num">{p.k_xy:g}</td><td class="num">{p.k_z:g}</td>'
                    f'<td class="muted">{esc(p.source)}</td></tr>')
    return (f'<h2 id="setup">{n} · Conditions and stackup</h2>'
            f'<dl class="meta">{cond}</dl><h3>Stackup</h3><div class="scroll"><table>'
            "<thead><tr><th>Ply</th><th>Kind</th>" + _th("t", du.THIN) +
            "<th>Material</th><th class=\"num\">k in-plane (W/m·K)</th>"
            "<th class=\"num\">k through (W/m·K)</th><th>Source</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>" + _design_files(r))


def _design_files(r: Report) -> str:
    """What the report is of: each design file with its SHA-256, and the
    two fingerprints the header shows the start of."""
    if not r.design_files:
        return ""
    rows = "".join(
        f'<tr><td>{esc(f["name"])}</td><td>{esc(f["modified"])}</td>'
        f'<td class="num">{f["size"]:,}</td>'
        f'<td class="muted" style="overflow-wrap:anywhere">{esc(f["sha256"])}</td></tr>'
        for f in r.design_files)
    return ("<h3>Design files</h3><p class='muted'>The files this report was made from. "
            "The design fingerprint is a SHA-256 over their names and contents, the setup "
            "fingerprint one over the conditions, part powers and models, stackup and "
            "materials in the project file: a report matches a design when both do.</p>"
            '<div class="scroll"><table><thead><tr><th>File</th><th>Modified</th>'
            '<th class="num">Size (bytes)</th><th>SHA-256</th></tr></thead><tbody>'
            + rows + "</tbody></table></div>"
            f'<dl class="meta" style="margin-top:8px"><dt>Design fingerprint</dt>'
            f'<dd>{esc(r.design_hash)}</dd><dt>Setup fingerprint</dt>'
            f'<dd>{esc(r.setup_hash)}</dd></dl>')


def _checklist(r: Report, n: int) -> str:
    out = [f'<h2 id="checklist">{n} · Checklist</h2>']
    if not r.gaps:
        out.append('<div class="na-line">Nothing open.</div>')
        return "\n".join(out)
    sev = {"high": FAIL, "medium": WARN, "low": INFO}
    items = []
    for g in r.gaps:
        extra = (" - " + esc(", ".join(g["items"]))) if g["items"] else ""
        dismissed = " (dismissed)" if g["dismissed"] else ""
        items.append(f'<li><div>{chip(sev.get(g["priority"], INFO), g["priority"])}</div>'
                     f'<div><div class="what">{esc(g["title"])}{dismissed}</div>'
                     f'<div class="why">{esc(g["detail"])} {esc(g["action"])}{extra}</div>'
                     "</div></li>")
    out.append('<ul class="findings">' + "".join(items) + "</ul>")
    return "\n".join(out)


def _assumptions(r: Report, n: int) -> str:
    acc = "".join(f"<li>{esc(a)}</li>" for a in r.accuracy)
    ass = "".join(f"<li>{esc(a)}</li>" for a in r.assumptions)
    return (f'<h2 id="assumptions">{n} · Accuracy, assumptions and limits</h2>'
            f"<ul>{acc}</ul><h3>Assumptions</h3><ul>{ass}</ul>"
            '<p class="note">FYTA is a design-aid tool. Treat its results as guidance and '
            "validate against measurement.</p>")


def _signoff() -> str:
    return ('<div class="signoff"><div>Prepared</div><div>Reviewed</div>'
            "<div>Approved</div></div>")


def render_html(r: Report) -> str:
    """The report as one HTML page, in the units it was built in."""
    with du.using(*r.units):
        return _render_html(r)


def _render_html(r: Report) -> str:
    sections = [_parts, _inputs, _maps, _heat]
    if r.scenarios:
        sections.append(_scenarios)
    sections += [_setup, _checklist, _assumptions]
    body = [_header(r), _summary(r)]
    for i, fn in enumerate(sections, start=2):
        body.append(fn(r, i))
    body.append(_signoff())
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{esc(r.project_name)} - FYTA thermal report</title>"
            f"<style>{_CSS}</style></head><body><div class='page'>"
            + "\n".join(body) + "</div></body></html>")
