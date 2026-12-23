"""Shared visual styling: the dark Plotly layout and the report HTML templates.

Keeping the layout and page shells here means every figure and both report
formats (interactive grid + email) stay visually consistent.
"""


# Plotly leaves l=80, r=80, t=100, b=80 around a figure when no margin is set.
# On the 600x400 PNGs the email embeds that is 27% of the width and 45% of the
# height spent on blank paper, which is what made the mailed charts look so
# airy next to their own data. These margins keep room for the axis titles and
# the title/legend band and give the rest back to the plot.
COMPACT_MARGIN = dict(l=52, r=16, t=52, b=36)

# A figure with a secondary y-axis needs its right-hand side back for that
# axis's ticks and title, which the 16px above would clip.
SECONDARY_Y_MARGIN = dict(l=52, r=54, t=52, b=36)

# Figures with a trace per terminal/vessel-class carry enough legend entries
# that the horizontal strip wraps onto a second row at email width, so they
# get a taller band to wrap into rather than being clipped at the paper edge.
WIDE_LEGEND_MARGIN = dict(l=52, r=54, t=74, b=36)

# One legend treatment for the whole report: a single horizontal strip in the
# top margin, right-aligned so it shares that band with the left-aligned title
# instead of standing in a column of its own down the right-hand side. The
# per-figure x/y placements this replaced ranged from x=0.0 to x=1.1, so some
# legends sat outside the paper and squeezed the plot area to make room.
COMPACT_LEGEND = dict(
    orientation="h",
    yanchor="bottom", y=1.0,
    xanchor="right", x=1.0,
    font=dict(size=10),
    bgcolor="rgba(13,17,23,0.55)",
    borderwidth=0,
    tracegroupgap=0,
)


def compact_title(text, **overrides):
    """A figure title sized and placed for the slim top margin above.

    Anchored to the top-left of the paper so it sits in the band that
    ``COMPACT_MARGIN`` reserves, leaving the right of that band for the legend.
    """
    title = dict(text=text, x=0.01, xanchor="left", y=0.985, yanchor="top",
                 font=dict(size=13))
    title.update(overrides)
    return title


def dark_layout(**overrides):
    """Return the common dark Plotly layout, optionally overridden per figure.

    Callers that need a different margin or legend pass it through here --
    ``dark_layout(legend=...)`` -- rather than as a second keyword to
    ``update_layout``, which would collide with the key set below.
    """
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="#0D1117",
        plot_bgcolor="#0D1117",
        font=dict(family="sans-serif", color="#C9D1D9", size=11),
        xaxis=dict(gridcolor="#30363D", linecolor="#30363D", title_standoff=4),
        yaxis=dict(gridcolor="#30363D", linecolor="#30363D", title_standoff=4),
        margin=dict(COMPACT_MARGIN),
        legend=dict(COMPACT_LEGEND),
        hoverlabel=dict(font_size=11),
    )
    layout.update(overrides)
    return layout


def build_grid_report_html(report_date, divs, full_width_divs=()):
    """Full interactive HTML page: a 2-column grid of Plotly <div>s.

    `divs` holds the rendered figure/HTML fragments in report order, laid out
    two per row. `full_width_divs` are appended below the grid, one per row —
    for charts too wide to read at half width.
    """
    grid_cells = "\n".join(f"        <div>{d}</div>" for d in divs)
    wide_cells = "\n".join(
        f'    <div class="full-width">{d}</div>' for d in full_width_divs
    )
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
    <style>
        body {{ background-color: #0D1117; color: #C9D1D9; font-family: sans-serif; margin: 4px; }}
        h1 {{ text-align: center; font-size: 17px; margin: 3px 0 5px; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3px; }}
        /* The Plotly div inside each cell carries its own fixed height, so the
           cell must not add padding on top of it -- that padding was most of
           the gutter between charts. */
        .grid > div {{ background: #0D1117; border: 1px solid #30363D; border-radius: 4px;
                       padding: 0; overflow: hidden; }}
        .grid > div > div {{ margin: 0 !important; }}
        /* A figure that sets an explicit layout width renders into a <div> of
           that many fixed pixels, overflows its half-width cell and loses its
           right-hand side to the overflow rule above. Nothing in the report
           should be wider than the cell it sits in. */
        .plotly-graph-div {{ width: 100% !important; max-width: 100% !important; }}
        .full-width {{ margin-top: 3px; border: 1px solid #30363D; border-radius: 4px;
                       padding: 0; overflow: hidden; }}
        img {{ display: block; margin: 0; }}
    </style>
</head>
<body>
    <h1>BGN LNG Desk: {report_date.strftime('%d-%b-%Y')} Daily Report</h1>
    <div class="grid">
{grid_cells}
    </div>
{wide_cells}
</body>
</html>"""


def build_email_html(report_date, img_tags, full_width_img_tags=()):
    """Simplified, table-based HTML for the Outlook email body.

    `img_tags` holds the embedded <img>/HTML fragments in report order, two per
    table row. `full_width_img_tags` are appended as single full-width rows.
    """
    # padding:5px per cell plus the table's own cellpadding="3" put ~16px of
    # dead space between two neighbouring charts in Outlook. 1px keeps the
    # borders from touching without opening a gutter.
    cell = ('style="width:50%; border:1px solid #30363D; padding:1px; '
            'vertical-align:top; font-size:0; line-height:0;"')
    rows = []
    for i in range(0, len(img_tags), 2):
        pair = img_tags[i:i + 2]
        cells = "\n".join(f"                <td {cell}>{t}</td>" for t in pair)
        rows.append(f"            <tr>\n{cells}\n            </tr>")
    for tag in full_width_img_tags:
        rows.append(
            '            <tr>\n'
            '                <td colspan="2" style="border:1px solid #30363D; '
            f'padding:1px; font-size:0; line-height:0;">{tag}</td>\n'
            '            </tr>'
        )
    table_rows = "\n".join(rows)
    return f"""<!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
    </head>
    <body style="background-color: #0D1117; color: #C9D1D9; font-family: Arial, sans-serif; margin: 4px;">
        <h1 style="text-align: center; font-size: 17px; margin: 3px 0 5px;">
            BGN LNG Desk: {report_date.strftime('%d-%b-%Y')} Daily Report
        </h1>
        <table cellpadding="0" cellspacing="0" border="0" style="width:100%; border-collapse: collapse;">
{table_rows}
        </table>
    </body>
    </html>"""
