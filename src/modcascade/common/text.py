"""Text normalization shared by training and serving, so models see the same kind of input in both.

Comments on real sites are often markdown; the research datasets are plain text. Normalizing both to plain text avoids a
train/serve mismatch.
"""

from __future__ import annotations

import html
import re

_FENCE = re.compile(r"```[^\n]*\n?(.*?)```", re.S)
_IMAGE_OR_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_BARE_URL = re.compile(r"https?://\S+")
_LINE_MARKERS = re.compile(r"^[ \t]*(?:#{1,6}|>+|[-+*]|\d+\.)[ \t]+", re.M)
# Only markers that wrap text: a lone "*" is often censoring ("f***"), which a toxicity model needs to see
_WRAPPED = re.compile(r"(\*\*|__|~~|`)(\S(?:.*?\S)?)\1|(?<!\w)\*(\S(?:.*?\S)?)\*(?!\w)", re.S)
_SPACE = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """Markdown to plain text: code keeps its content, links and images keep their text, URLs become "[url]"."""
    if not text:
        return ""
    text = html.unescape(text)
    text = _FENCE.sub(r" \1 ", text)
    text = _IMAGE_OR_LINK.sub(r"\1", text)
    text = _BARE_URL.sub("[url]", text)
    text = _LINE_MARKERS.sub("", text)
    text = _WRAPPED.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(3), text)
    return _SPACE.sub(" ", text).strip()
