"""HTML utilities for visualizing datasets, preprocessing, or predictions"""
import base64
import io
import re
from typing import List, Dict, Any

import PIL.Image
import numpy as np

from fodi import tokenizer


def build_embedded_image(image_data):
    """Turns an image into a string that can be used as a src in html images"""
    if image_data.dtype == np.float32:
        image_data = (image_data*255).astype(np.uint8)
    with PIL.Image.fromarray(image_data) as img:
        image_data = io.BytesIO()
        img.save(image_data, format='JPEG')
        image_data = image_data.getvalue()
    encoded_image = base64.b64encode(image_data)
    return f'data:image/jpeg;base64,{encoded_image.decode()}'


def build_html_table(data: List[Dict[str, Any]], col_widths=None, fixed_width=False) -> str:
    columns = {}  # Collect any key that appears in the data, in order
    for row in data:
        for key in row:
            columns[key] = None
    html = [
"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta content="text/html;charset=utf-8" http-equiv="Content-Type">
  <meta content="utf-8" http-equiv="encoding">
</head>
""".strip()
    ]

    # Body
    html.append("<body>")
    if fixed_width:
        html.append("<table style=\"table-layout: fixed; width:100%\">")
    else:
        html.append("<table>")

    # Table Header
    html.append("<tr>")
    header = []
    for c in columns:
        if col_widths and c in col_widths:
            header.append(f"<th style=\"{col_widths[c]}\">{c}</th>")
        else:
            header.append(f"<th>{c}</th>")
    html.append(" ".join(header))
    html.append("</tr>")

    # Table Body
    for ex in data:
        cells = []
        for c in columns:
            val = ex.get(c)
            if val is None:
                cells.append("")
            elif isinstance(val, str):
                cells.append(val)
            elif isinstance(val, (float, int)):
                cells.append(val)
            elif len(val.shape) == 3 and val.shape[-1] == 3:
                # Assume an image
                data = build_embedded_image(val)
                cells.append(f'<img src={data}></img>')
            else:
                raise NotImplementedError(f"Data not understood for {val.shape}: {val}")
        html.append("<tr>")
        html.append("\n".join(f"<td>{x}</td>" for x in cells))
        html.append("</tr>")

    html.append("</table>")
    html.append("</body>")
    html.append("</html>")
    return "\n".join(html)


def postprocess_prompt(prompt_text, show_col_tokens=False):
    """Get a human-readable prompt by compressing the image tokens"""
    start = 0
    prompt_text = prompt_text.lstrip()  # some tokenizers add a leading space before special tokens
    post_processed_text = ""
    target_tokens = [tokenizer.IMAGE_LOW_RES_TOKEN, tokenizer.IMAGE_PATCH_TOKEN]
    if not show_col_tokens:
        target_tokens.append(tokenizer.IM_COL_TOKEN)
    target_re = "|".join(target_tokens) + r"\s?"
    for match in re.finditer(fr"({target_re})+", prompt_text):
        n_patches = sum(match.group(0).count(x) for x in target_tokens)
        if match.start() > start:
            post_processed_text += prompt_text[start:match.start()]
        prefix = next(re.finditer(target_re, match.group(0))).group(0)
        post_processed_text += f"{prefix}[{n_patches}]"
        start = match.end()

    post_processed_text += prompt_text[start:]
    return post_processed_text
