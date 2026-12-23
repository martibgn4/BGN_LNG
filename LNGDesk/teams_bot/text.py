"""Turning Teams message HTML into a plain question, and the agent's Markdown into Teams HTML."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

import markdown as md

_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag == "img":
            self.parts.append("[image]")

    def handle_endtag(self, tag):
        if tag in _BLOCK_TAGS and tag != "br":
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def teams_html_to_text(content: str) -> str:
    """The text of a Teams message body. Plain text passes through unchanged."""
    if not content:
        return ""
    if "<" not in content:
        return html.unescape(content).strip()
    parser = _TextExtractor()
    parser.feed(content)
    parser.close()
    text = "".join(parser.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_reset(text: str, reset_words: list[str]) -> tuple[bool, str]:
    """(True, rest) when the message starts with a reset word, e.g. "new: value this cargo"."""
    match = re.match(r"\s*(\S+?)[\s:,.\-]*(?:\s|$)", text)
    if match and match.group(1).lower() in reset_words:
        return True, text[match.end():].strip()
    return False, text


def truncate_markdown(text: str, limit: int) -> tuple[str, bool]:
    """Cut at the last paragraph break before ``limit`` characters. Returns (text, was_cut)."""
    if len(text) <= limit:
        return text, False
    cut = text.rfind("\n\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = limit
    head = text[:cut].rstrip()
    if head.count("```") % 2:  # do not leave a code block open
        head += "\n```"
    return head, True


def markdown_to_teams_html(text: str) -> str:
    """Markdown (tables, code, lists) as the HTML subset Teams renders in a channel message."""
    body = md.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    # Teams draws tables without borders unless the cells carry them.
    body = body.replace("<table>", '<table style="border-collapse:collapse">')
    cell_style = "border:1px solid #999;padding:2px 6px"

    def style_cell(match: re.Match) -> str:
        tag, attrs = match.group(1), match.group(2) or ""
        existing = re.search(r'style="([^"]*)"', attrs)
        if existing:  # alignment from ":---:" in the Markdown table
            merged = f'style="{existing.group(1).rstrip(";")};{cell_style}"'
            return f"<{tag}{attrs.replace(existing.group(0), merged)}>"
        return f'<{tag}{attrs} style="{cell_style}">'

    return re.sub(r"<(td|th)(\s[^>]*)?>", style_cell, body)
