"""Demo: type a query, see the top-k images and why each one was returned.

Runs fully offline once features and the test/val images are on disk:
    python app/demo_app.py [--split test] [--port 7860] [--run countonly_factual_r3_seed0 | main_r3_seed0]
then open http://localhost:7860

The page only calls SearchService.search(); ranking modes added to the service (for example
CLIP + graph) appear in the "Chế độ xếp hạng" selector automatically.
"""
import argparse
import html
import random
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.explain.match_view import (  # noqa: E402
    FOCUS_JS,
    focus_css,
    has_boxes,
    image_frame,
    match_graph_svg,
    match_title,
    ordered_rows,
    overlay_svg,
    part_text,
)
from src.explain.scene_graph_view import CSS as SCENE_GRAPH_CSS  # noqa: E402
from src.explain.scene_graph_view import scene_graph_view
from src.explain.score_breakdown import split_final_score, split_raw_score  # noqa: E402
from src.service.graph_mode import DEFAULT_RUN, GraphRerankMode  # noqa: E402
from src.service.search_service import Hit, SearchService  # noqa: E402
from src.utils.config import load_config, resolve  # noqa: E402

LIGHT_THEME_JS = """() => {
    const url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
        url.searchParams.set("__theme", "light");
        window.location.replace(url.href);
    }
}"""

MODE_LABELS = {"clip": "CLIP thuần", "clip_graph": "CLIP + Đồ thị"}

CSS = """
.gradio-container { max-width: 100% !important; padding: 10px 16px !important; overflow: clip !important; }
footer { display: none !important; }
#title h1 { font-size: 1.25rem; margin: 0; }
#title p { margin: 0; }
#note p { margin: 0; }
#results { flex-wrap: nowrap !important; align-items: flex-start !important; }
#gallery { position: sticky !important; top: 8px; height: calc(100vh - 16px) !important; min-height: 420px; }
#gallery .gallery-container { height: 100% !important; display: flex; flex-direction: column; }
#gallery .grid-wrap { height: 100% !important; max-height: none !important; flex: 1 1 0; min-height: 0; overflow-y: auto !important; }
#gallery .thumbnail-item { background: var(--neutral-100, #f3f4f6); }
#detail { height: auto !important; padding-right: 6px; }
#detail h3 { margin: 0 0 6px; font-size: 1.1rem; }
#detail details.notes { margin: 6px 0 10px; font-size: 0.85rem; color: #4b5563; }
#detail details.notes summary { cursor: pointer; font-weight: 600; }
#detail details.notes ul { margin: 4px 0 0; }
#detail h4 { margin: 14px 0 6px; }
#detail ul { margin: 0 0 4px; padding-left: 20px; }
#detail code { font-size: 0.85em; padding: 1px 4px; border-radius: 4px; background: var(--neutral-100, #f3f4f6); }
/* explanation tables: text cells wrap only between words, numeric cells (w, a, sim, đóng góp) never wrap */
#detail table { display: table; width: 100%; table-layout: auto; border-collapse: collapse; margin: 4px 0;
                word-break: normal !important; }
#detail th, #detail td { word-break: normal !important; overflow-wrap: normal !important; hyphens: none;
                         padding: 4px 6px; border-bottom: 1px solid var(--neutral-200, #e5e7eb); text-align: left; }
#detail th { white-space: nowrap; font-weight: 600; }
#detail th.text { white-space: normal; }
#detail .num { white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; }
/* one table, one row group per channel; a light tint of the channel colour tells the groups apart */
#detail .ch-clip { --ch: #2563eb; --tint: rgba(37, 99, 235, 0.06); }
#detail .ch-obj { --ch: #ea580c; --tint: rgba(234, 88, 12, 0.06); }
#detail .ch-tri { --ch: #9333ea; --tint: rgba(147, 51, 234, 0.06); }
#detail tbody tr { background: var(--tint); }
#detail tbody tr.group-start > td { border-top: 2px solid var(--neutral-300, #d1d5db); }
#detail td.channel { border-left: 3px solid var(--ch); vertical-align: top; white-space: nowrap; }
#detail td.channel b { color: var(--ch); }
#detail tr.total > td { font-weight: 600; border-top: 2px solid var(--neutral-400, #9ca3af); background: none; }
#detail .muted { color: #4b5563; font-size: 0.85rem; margin: 2px 0; }
#detail .summary { margin: 0 0 6px; font-variant-numeric: tabular-nums; }
#detail .summary .clip { color: #2563eb; font-weight: 600; }
#detail .summary .graph { color: #374151; font-weight: 600; }
#detail .share { display: inline-flex; align-items: center; justify-content: flex-end; gap: 6px; }
#detail .sbar { display: inline-block; width: 40px; height: 6px; border-radius: 3px; overflow: hidden;
                background: var(--neutral-200, #e5e7eb); }
#detail .sbar > span { display: block; height: 100%; background: var(--ch); opacity: 0.75; }
#detail .sbar.neg > span { background: var(--neutral-400, #9ca3af); }
#detail .dbar { display: inline-block; width: 40px; height: 6px; border-radius: 3px; overflow: hidden;
                background: var(--neutral-200, #e5e7eb); }
#detail .dbar > span { display: block; height: 100%; background: #16a34a; }
#detail .dbar.neg > span { background: #dc2626; }
#detail .summary .up { color: #16a34a; font-weight: 600; }
#detail .summary .down { color: #dc2626; font-weight: 600; }
/* row numbers shared by the table, the boxes on the image and the match graph */
#detail .rn { display: inline-block; min-width: 18px; height: 18px; line-height: 18px; padding: 0 4px; margin-right: 5px;
              border-radius: 9px; background: var(--ch); color: #fff; font-size: 0.72rem; font-weight: 700;
              text-align: center; font-variant-numeric: tabular-nums; }
/* top matches of a row: the first in full, the 2nd and 3rd smaller */
#detail td.tmc { min-width: 150px; }
#detail .tm { line-height: 1.35; }
#detail .tm + .tm { margin-top: 2px; }
#detail .tm.alt { font-size: 0.82rem; opacity: 0.85; }
#detail .tm .v { font-size: 0.82rem; font-variant-numeric: tabular-nums;
                 color: var(--body-text-color-subdued, #6b7280); }
#detail .mx-fig { position: sticky; top: 0; z-index: 2; background: #fff; padding: 2px 0 6px; }
#detail .mx-image { display: block; width: 100%; max-height: 34vh; }
#detail .mx-graph { display: block; width: 100%; max-width: 660px; margin: 2px 0 4px; }
""" + SCENE_GRAPH_CSS + focus_css()

# Short reason shown in place of the matched image part; codes come from src.service.graph_mode.unmatched_parts.
UNMATCHED_REASONS = {
    "pronoun": {"objects": "đại từ, bị loại", "triples": "chứa đại từ, bị loại"},
    "empty_label": "nhãn rỗng, bị che",
    "dangling": "thiếu một đầu quan hệ",
    "image_empty": {"objects": "ảnh không có vật thể", "triples": "ảnh không có bộ ba"},
}
NO_QUERY_PARTS = {"objects": "câu không có vật thể", "triples": "câu không có quan hệ"}
FILLED = {"objects": "ảnh không có vật thể: lấy điểm kênh trung bình của các ảnh ứng viên",
          "triples": "ảnh không có bộ ba: lấy điểm kênh trung bình của các ảnh ứng viên"}
CHANNELS = (("objects", "Vật thể", "ch-obj"), ("triples", "Bộ ba", "ch-tri"))
WEIGHT_NAMES = {"clip": "α", "objects": "β", "triples": "γ"}
EMPTY = '<td class="num"></td>'
DASH = '<td class="num">—</td>'


def esc(value) -> str:
    return html.escape(str(value))


def signed(value: float, fmt: str) -> str:
    """Number with a typographic minus, so negative parts stand out."""
    return format(value, fmt).replace("-", "−")


def num(value: float | None, digits: int) -> str:
    return EMPTY if value is None else f'<td class="num">{signed(value, f".{digits}f")}</td>'


def share_cell(share: float | None, part: float | None, raw: float | None = None, hover: str | None = None) -> str:
    """% of the final score with a small bar; the absolute part when the final score is not positive."""
    if part is None:
        return DASH
    hover = hover or (f"đóng góp thô = {raw:.4f}" if raw is not None else None)
    title = f' title="{esc(hover)}"' if hover else ""
    if share is None:
        return f'<td class="num"{title}>{signed(part, ".3f")}</td>'
    bar = (f'<span class="sbar{" neg" if share < 0 else ""}">'
           f'<span style="width:{min(abs(share), 1) * 100:.1f}%"></span></span>')
    return f'<td class="num"{title}><span class="share">{bar}{signed(share, ".0%")}</span></td>'


def clean(value: float) -> float:
    """0 for float noise, so a filled channel (exactly 0 in theory) does not print as −0.0000."""
    return 0. if abs(value) < 1e-9 else value


def signed_change(value: float, digits: int = 4) -> str:
    return "≈0" if round(value, digits) == 0 else signed(value, f"+.{digits}f")


def delta_cell(delta: float | None, scale: float) -> str:
    """This row minus its mean over the 50 candidates, with a green (above) or red (below) bar scaled to the table."""
    if delta is None:
        return DASH
    delta = clean(delta)
    width = min(abs(delta) / scale, 1) * 100 if scale > 0 else 0
    bar = f'<span class="dbar{" neg" if delta < 0 else ""}"><span style="width:{width:.1f}%"></span></span>'
    return (f'<td class="num" title="giá trị dòng ở ảnh này − trung bình của dòng đó trên 50 ứng viên">'
            f'<span class="share">{bar}{signed(delta, "+.4f")}</span></td>')


def drop_cell(item: dict, hit: Hit) -> str:
    """Final score change and rank once the matched image part is removed and the image is scored again."""
    drop = item.get("drop")
    if drop is None:
        return DASH
    delta = clean(drop["score"] - hit.score)
    what = "node này cùng mọi cạnh chạm vào nó" if isinstance(item["image_part"], str) else "đúng bộ ba này"
    hover = (f"Chấm lại ảnh sau khi bỏ {what} khỏi đồ thị ảnh, 49 ảnh khác giữ nguyên: "
             f"điểm cuối {hit.score:.3f} → {drop['score']:.3f}, hạng {hit.rank} → {drop['rank']}")
    rank = f"<b>hạng {drop['rank']}</b>" if drop["rank"] != hit.rank else f"hạng {drop['rank']}"
    return f'<td class="num" title="{esc(hover)}">{signed_change(delta)}<br><span class="muted">{rank}</span></td>'


DROP_NOTES = ["Bỏ phần này: bỏ phần khớp nhất của dòng khỏi đồ thị ảnh rồi chấm lại bằng chính mô hình; hạng in đậm "
              "khi đổi. % lớn chưa chắc bỏ đi là tụt hạng, vì các phần cùng loại thay được cho nhau."]


def notes_block(notes: list[str]) -> str:
    items = "".join(f"<li>{note}</li>" for note in notes)
    return f'<details class="notes"><summary>Cách đọc bảng</summary><ul>{items}</ul></details>'



def count_notes(item: dict) -> tuple[str, str]:
    """Count class of the caption node and count bucket + g of the matched image node, for a stated count."""
    if item.get("query_count", "unknown") == "unknown":
        return "", ""
    return (f' <span class="muted">số lượng {esc(item["query_count"])}</span>',
            f' <span class="muted">số lượng {esc(item["image_count"])} · g = {signed(item["count_bias"], "+.3f")}</span>')


def matches_cell(item: dict, number: int) -> str:
    """The row's top image parts by a × sim, each with a, sim and its share of the row's Σ a × sim (Độ khớp).

    The first one carries the count note (its count bucket and g); the others show it on hover."""
    matches = item.get("top_matches") or [{"part": item["image_part"], "a_ij": item["a_ij"], "sim_ij": item["sim_ij"]}]
    lines = []
    for rank, match in enumerate(matches):
        share = "" if match.get("share") is None else f" ·&nbsp;{match['share']:.0%}"
        counts = {k: match[k] for k in ("image_count", "count_bias") if k in match}
        note = count_notes({**item, **counts})[1] if rank == 0 else ""
        # non-breaking spaces keep "a 0.62" together, so the values wrap only between the dots
        lines.append(f'<div class="tm{" alt" if rank else ""}" title="{esc(match_title(number, match))}">'
                     f'<code>{esc(part_text(match.get("part", "?")))}</code> <span class="v">a&nbsp;{match["a_ij"]:.2f} · '
                     f'sim&nbsp;{signed(match["sim_ij"], ".2f")}{share}</span>{note}</div>')
    return '<td class="tmc">' + "".join(lines) + "</td>"


def channel_rows(key: str, title: str, cls: str, weight: float, info: dict, split: dict, hit: Hit,
                 scale: float = 0., numbered: list | None = None) -> list[str]:
    """Row group of one channel: matched parts by contribution, then query parts without a match and why.

    z-score fusion: Độ khớp is a × sim of the best image part and the row part is the proportional share. Raw fusion:
    Độ khớp is sum_j a_j × sim_j over the image parts and the row part, channel weight × w × Độ khớp, is exact; a
    last column compares it with its mean over the 50 candidates. numbered: ordered_rows(info, raw), whose row
    numbers the boxes on the image and the match graph share (data-row). Every matched row also shows the rescore
    without its image part (drop_cell).
    """
    raw = info.get("fusion") == "raw"
    delta = (lambda value: delta_cell(value, scale)) if raw and "clip_delta" in info else (lambda value: "")  # noqa: E731
    active = info.get("channel_active", [True, True])[0 if key == "objects" else 1]
    cells = []
    for number, _, index, item in [row for row in (numbered or ordered_rows(info, raw)) if row[1] == key]:
        part, share = split["row_parts"][key][index], split["row_shares"][key][index]
        query_note = count_notes(item)[0]
        if raw:
            match = num(item["row_score"], 2)
            cell = share_cell(share, part, hover=f"phần có a lớn nhất: a = {item['a_ij']:.2f}, sim = {item['sim_ij']:.3f}")
        else:
            match, cell = num(item["a_ij"] * item["sim_ij"], 2), share_cell(share, part, item["contribution"])
        cells.append((number, f'<td><span class="rn">{number}</span><code>{esc(part_text(item["query_part"]))}</code>'
                              f'{query_note}</td>' + num(item["w_i"], 2) + matches_cell(item, number) + match + cell
                              + drop_cell(item, hit) + delta(item.get("delta"))))
    fill = split.get("fill_parts", {}).get(key)
    if fill is not None and any(item["reason"] == "image_empty" for item in info.get("unmatched", {}).get(key, [])):
        cells.append((None, "<td>cả kênh</td>" + DASH + f'<td>— <span class="muted">{FILLED[key]}</span></td>'
                      + num(fill / weight if weight else None, 2) + share_cell(split["fill_shares"][key], fill)
                      + DASH + delta(info.get("fill_deltas", {}).get(key))))
    for item in info.get("unmatched", {}).get(key, []):
        reason = UNMATCHED_REASONS.get(item["reason"], item["reason"])
        reason = reason[key] if isinstance(reason, dict) else reason
        cells.append((None, f'<td><code>{esc(part_text(item["query_part"]))}</code></td>' + DASH
                      + f'<td>— <span class="muted">{esc(reason)}</span></td>' + DASH + DASH + DASH + delta(None)))
    if not cells:
        cells.append((None, "<td>—</td>" + DASH + f'<td>— <span class="muted">{NO_QUERY_PARTS[key]}</span></td>'
                      + DASH + DASH + DASH + delta(None)))
    if raw:
        note = '<span class="muted">Σw = 1</span>' if info[key] else ""
    else:
        note = '<span class="muted">Σw = 1</span>' if active else '<span class="muted">(không dùng)</span>'
    head = f'<td class="channel" rowspan="{len(cells)}"><b>{title}</b><br>{weight_note(key, weight)}<br>{note}</td>'
    return [f'<tr class="{cls}{" group-start" if i == 0 else ""}"{row_attr(number)}>{head if i == 0 else ""}{row}</tr>'
            for i, (number, row) in enumerate(cells)]


def weight_note(key: str, weight: float) -> str:
    return f'<span class="muted" title="trọng số kênh trong công thức điểm cuối">{WEIGHT_NAMES[key]} = {weight:.2f}</span>'


def row_attr(number: int | None) -> str:
    return "" if number is None else f' data-row="{number}"'


def score_summary(fused: float, split: dict) -> str:
    def term(name, cls, part, share):
        return (f'<span class="{cls}">{name} {signed(part, ".3f")}</span>'
                + ("" if share is None else f" ({signed(share, '.0%')})"))
    return (f'<p class="summary">Điểm cuối <b>{signed(fused, ".3f")}</b> = '
            + term("CLIP", "clip", split["clip_part"], split["clip_share"]) + " + "
            + term("Đồ thị", "graph", split["graph_part"], split["graph_share"]) + "</p>")


def delta_summary(info: dict) -> str:
    """Hơn trung bình top-50: +X = CLIP + vật thể + bộ ba, each the sum of its rows' deltas."""
    parts = [("CLIP", info["clip_delta"])] + [
        (title, clean(sum(item["delta"] for item in info[key]) + (info["fill_deltas"].get(key) or 0.)))
        for key, title, _ in CHANNELS]
    total = info["delta_total"]
    word = "Hơn" if total >= 0 else "Kém"
    cls = lambda value: "up" if value >= 0 else "down"  # noqa: E731
    return (f'<p class="summary">{word} trung bình top-50: <span class="{cls(total)}">{signed(total, "+.4f")}</span> = '
            + " + ".join(f'{name} <span class="{cls(value)}">{signed(value, "+.4f")}</span>' for name, value in parts)
            + "</p>")


def match_notes(boxes: bool) -> list[str]:
    notes = ["Phần khớp trong ảnh: 3 phần có a × sim lớn nhất (a là attention, sim là độ giống), % là phần đó chia cho "
             "Σ a × sim của dòng."]
    if boxes:
        notes.append("Rê chuột lên một dòng, một hộp hoặc một node để làm nổi nó trên ảnh và đồ thị con; bấm để giữ.")
    return notes


def raw_explanation(info: dict, hit: Hit, numbered: list | None = None, boxes: bool = False) -> str:
    """Raw fusion: fused = α × cosine + β × S_obj + γ × S_tri, every row an exact part of the final score."""
    a, b, c = info["weights_abc"]
    split = split_raw_score(hit.score, a, hit.clip_score,
                            {key: [item["channel_term"] for item in info[key]] for key, _, _ in CHANNELS},
                            info.get("fills", {}))
    deltas = "clip_delta" in info
    values = [info["clip_delta"]] + [item["delta"] for key, _, _ in CHANNELS for item in info[key]] if deltas else []
    scale = max((abs(v) for v in values), default=0.)
    rows = ['<tr class="ch-clip group-start"><td class="channel"><b>CLIP</b><br>' f'{weight_note("clip", a)}</td>'
            "<td>cả câu</td>" + DASH + "<td>cả ảnh</td>"
            f'<td class="num">cosine {hit.clip_score:.4f}</td>'
            + share_cell(split["clip_share"], split["clip_part"]) + DASH
            + (delta_cell(info["clip_delta"], scale) if deltas else "") + "</tr>"]
    for (key, title, cls), weight in zip(CHANNELS, (b, c)):
        rows += channel_rows(key, title, cls, weight, info, split, hit, scale, numbered)
    total_share = "100%" if hit.score > 0 else signed(hit.score, ".3f")
    total_delta = f'<td class="num">{signed(info["delta_total"], "+.4f")}</td>' if deltas else ""
    rows.append(f'<tr class="total"><td>Tổng</td><td></td>{EMPTY}<td></td>{EMPTY}'
                f'<td class="num">{total_share}</td>{EMPTY}{total_delta}</tr>')
    notes = ["Điểm cuối = α × cosine CLIP + β × S(vật thể) + γ × S(bộ ba), nên các % cộng lại đúng 100%.",
             "Mỗi dòng = trọng số kênh × w × Σ a × sim trên mọi phần của ảnh."]
    if deltas:
        notes.append("So với TB top-50: dòng này ở ảnh này trừ trung bình của nó trên 50 ứng viên; dương là đẩy ảnh lên.")
    notes += match_notes(boxes)
    if any(item.get("query_count", "unknown") != "unknown" for item in info["objects"]):
        notes.append("Vật thể có nêu số lượng: sim đã cộng g, hệ số học được cho cặp số lượng câu và ảnh.")
    if any(part is not None for part in split["fill_parts"].values()):
        notes.append("Ảnh không có phần nào cho một kênh thì kênh đó lấy điểm trung bình của các ứng viên có "
                     "phần đó, nên không đẩy ảnh lên hay kéo xuống.")
    if hit.score <= 0:
        notes.append("Điểm cuối không dương nên cột % ghi giá trị tuyệt đối của từng phần.")
    notes += DROP_NOTES
    return (score_summary(hit.score, split) + (delta_summary(info) if deltas else "")
            + '<table><thead><tr><th>Kênh</th><th class="text">Phần của câu</th><th class="num">w</th>'
            '<th class="text">Phần khớp trong ảnh</th>'
            '<th class="text">Độ khớp (Σ a × sim)</th><th class="text">% điểm cuối</th><th class="text">Bỏ phần này</th>'
            + ('<th class="text">So với TB top-50</th>' if deltas else "") + "</tr>"
            "</thead><tbody>" + "".join(rows) + "</tbody></table>"
            + notes_block(notes))


def graph_explanation(info: dict, hit: Hit, numbered: list | None = None, boxes: bool = False) -> str:
    """Matched part pairs exactly as the reranker scored them, with each row's share of the final score."""
    if info.get("fusion") == "raw":
        return raw_explanation(info, hit, numbered, boxes)
    a, b, c = info["weights_abc"]
    active = dict(zip(("objects", "triples"), info.get("channel_active", [True, True])))
    split = split_final_score(hit.score, a, info["z_clip"], hit.graph_score,
                              {key: [item["contribution"] for item in info[key]] for key, _, _ in CHANNELS}, active)
    rows = ['<tr class="ch-clip group-start"><td class="channel"><b>CLIP</b><br>' f'{weight_note("clip", a)}</td>'
            "<td>cả câu</td>" + DASH + "<td>cả ảnh</td>"
            f'<td class="num">cosine {hit.clip_score:.4f}</td>'
            + share_cell(split["clip_share"], split["clip_part"]) + DASH + "</tr>"]
    for (key, title, cls), weight in zip(CHANNELS, (b, c)):
        rows += channel_rows(key, title, cls, weight, info, split, hit, numbered=numbered)
    unused = not all(active.values())
    total_share = "100%" if hit.score > 0 else signed(hit.score, ".3f")
    rows.append(f'<tr class="total"><td>Tổng</td><td></td>{EMPTY}<td></td>{EMPTY}'
                f'<td class="num">{total_share}</td>{EMPTY}</tr>')
    notes = ["Tầng CLIP / đồ thị là tách đúng theo công thức điểm cuối "
             "(điểm cuối = α × z(CLIP) + (1 − α) × điểm đồ thị).",
             "Chia phần đồ thị cho từng dòng là xấp xỉ theo tỉ lệ đóng góp thô (trọng số kênh × w × a × sim, "
             "xem khi rê chuột lên ô %), vì z-score trừ trung bình của 50 ứng viên.",
             *match_notes(boxes)]
    if unused:
        notes.append("(không dùng): kênh không có phần nào so khớp được hoặc điểm kênh như nhau trên cả top-50, "
                     "nên bị bỏ khỏi điểm đồ thị; điểm đồ thị chỉ lấy từ kênh còn lại.")
    if hit.score <= 0:
        notes.append("Điểm cuối không dương nên cột % điểm cuối ghi giá trị tuyệt đối của từng phần.")
    notes += DROP_NOTES
    return (score_summary(hit.score, split)
            + '<table><thead><tr><th>Kênh</th><th class="text">Phần của câu</th><th class="num">w</th>'
            '<th class="text">Phần khớp trong ảnh</th>'
            '<th class="text">Độ khớp (a × sim)</th><th class="text">% điểm cuối</th><th class="text">Bỏ phần này</th>'
            '</tr>'
            "</thead><tbody>" + "".join(rows) + "</tbody></table>"
            + notes_block(notes))


NO_BOXES = ("Đồ thị ảnh của mô hình này (cấp 1) không lưu hộp của node, nên không khoanh được vị trí trên ảnh. Bảng và "
            "đồ thị con bên dưới vẫn lấy từ chính lần xếp hạng.")


def explanation_view(info: dict, hit: Hit, image: dict | None) -> str:
    """The image with the boxes of every row, the table, then the caption ↔ image match graph.

    One container (.mx) holds all three, so hovering or clicking a row, a box or a graph node focuses the same row
    number everywhere (match_view.focus_css, FOCUS_JS)."""
    numbered = ordered_rows(info, info.get("fusion") == "raw")
    matched, boxes = any(row.get("top_matches") for _, _, _, row in numbered), has_boxes(numbered)
    frame = image if boxes else None
    uid = str(hit.image_id)
    if frame:
        figure = f'<div class="mx-fig">{overlay_svg(numbered, frame, uid)}</div>'
    else:
        figure = f'<p class="muted">{NO_BOXES}</p>' if matched and not boxes else ""
    graph = match_graph_svg(numbered, frame, uid)
    if graph:
        crops = " (ô vuông nhỏ là vùng ảnh của phần đó)" if frame else ""
        graph = ('<h4>Đồ thị con: câu ↔ ảnh</h4>' + graph
                 + f'<p class="muted">Trái: các phần của câu, số như trong bảng. Phải: các phần của ảnh nằm trong top-3 '
                   f'của từng dòng{crops}; một phần ảnh nằm trong top-3 của nhiều dòng là một node. Nét càng dày thì '
                   f'w × a × sim càng lớn, tức phần ảnh đó góp vào điểm kênh của dòng càng nhiều.</p>')
    return f'<div class="mx">{figure}{graph_explanation(info, hit, numbered, frame is not None)}{graph}</div>'


def describe(hit: Hit, mode: str) -> str:
    out = [f"<h3>Hạng {hit.rank} · ảnh <code>{hit.image_id}</code></h3><ul>",
           f"<li>Điểm cuối: <b>{hit.score:.4f}</b></li>",
           f"<li>Điểm CLIP (cosine): {hit.clip_score:.4f}</li>"]
    if hit.graph_score is not None:
        raw = hit.explanation and isinstance(hit.explanation[0], dict) and hit.explanation[0].get("fusion") == "raw"
        label = "b × S(vật thể) + c × S(bộ ba)" if raw else "z-score trong top-50"
        out.append(f"<li>Điểm đồ thị ({label}): {hit.graph_score:.4f}</li>")
    out.append("</ul>")
    info = hit.explanation[0] if hit.explanation and isinstance(hit.explanation[0], dict) else None
    image = image_frame(hit.image_path, info.get("image_size")) if info else None
    if info and info.get("scene_graph") and image:
        out.append("<h4>Đồ thị của ảnh</h4>" + scene_graph_view(info["scene_graph"], image, str(hit.image_id)))
    out.append("<h4>Giải thích</h4>")
    if info:
        out.append(explanation_view(info, hit, image))
    elif hit.explanation:
        out.append("<ul>" + "".join("<li>" + esc(" ; ".join(f"{h} –{r}→ {t}" for h, r, t in path)) + "</li>"
                                    for path in hit.explanation) + "</ul>")
    elif mode == "clip":
        out.append("<ul><li>Chế độ CLIP thuần chỉ so khớp vector, không dùng đồ thị nên không có đường đi giải thích."
                   "</li></ul>")
    else:
        out.append("<ul><li>Không có đường đi nào nối truy vấn với ảnh này; chỉ điểm CLIP đóng góp.</li></ul>")
    out.append("<h4>Caption gốc của ảnh (COCO)</h4><ul>" + "".join(f"<li>{esc(c)}</li>" for c in hit.captions) + "</ul>")
    return "".join(out)


START_TEXT = "<p>Nhập truy vấn để bắt đầu.</p>"


def normalize_caption(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(" .")


def caption_index(meta: dict) -> dict[str, list]:
    index: dict[str, list] = {}
    for image_id, item in meta.items():
        for caption in item["captions"]:
            ids = index.setdefault(normalize_caption(caption), [])
            if image_id not in ids:
                ids.append(image_id)
    return index


def gold_note(query: str, index: dict[str, list], ranked_ids: list, pool_k: int) -> str:
    golds = index.get(normalize_caption(query), [])
    if not golds:
        return ""
    ranks = [ranked_ids.index(g) + 1 for g in golds if g in ranked_ids]
    where = f"hạng **{min(ranks)}**" if ranks else f"ngoài top-{pool_k}"
    if len(golds) == 1:
        return f"\n\nCâu này là caption của ảnh `{golds[0]}`: {where}."
    return f"\n\nCâu này là caption của {len(golds)} ảnh; ảnh xếp cao nhất trong số đó: {where}."


def build(service: SearchService, split: str) -> gr.Blocks:
    captions = caption_index(service.meta)
    gold_pairs = [(c, i) for i, m in service.meta.items() for c in m["captions"]]

    def run(query: str, mode: str, k: int):
        ranked = service.search(query, mode=mode, k=max(int(k), service.pool_k))
        hits = ranked[:int(k)]
        gallery = [(str(h.image_path), f"#{h.rank} · {h.score:.3f}") for h in hits]
        note = f"{len(hits)} kết quả · pool {len(service.meta)} ảnh ({split}) · chế độ {MODE_LABELS.get(mode, mode)}"
        if hits:
            note += gold_note(query, captions, [h.image_id for h in ranked], service.pool_k)
        detail = describe(hits[0], mode) if hits else START_TEXT
        return gallery, note, detail, hits

    def pick(hits, mode, evt: gr.SelectData):
        return describe(hits[evt.index], mode)

    def random_caption():
        return random.choice(gold_pairs)[0]

    with gr.Blocks(title="Truy vấn ảnh có giải thích bằng đồ thị", fill_width=True) as demo:
        gr.Markdown("# Truy vấn văn bản → ảnh, có giải thích bằng đồ thị\n"
                    f"Nhóm 7 · ảnh chung của Visual Genome và COCO · pool: {len(service.meta)} ảnh của split `{split}`", elem_id="title")
        hits_state = gr.State([])
        with gr.Row():
            query = gr.Textbox(label="Truy vấn (tiếng Anh)", placeholder="a child playing football", scale=6)
            mode = gr.Radio([(MODE_LABELS.get(m, m), m) for m in service.modes], value="clip",
                            label="Chế độ xếp hạng", scale=3)
            k = gr.Slider(1, 50, value=12, step=1, label="Số kết quả (k)", scale=3)
            with gr.Column(scale=2, min_width=180):
                go = gr.Button("Tìm", variant="primary")
                lucky = gr.Button("Caption ngẫu nhiên của pool")
        note = gr.Markdown(elem_id="note")
        with gr.Row(elem_id="results"):
            # 7:13 split gives the detail panel enough width for the eight-column explanation table, with the top-3
            # image parts of every row, without a horizontal scroll on a 1200 px laptop; the detail component ignores
            # scale/min_width, so it sits in a Column that carries them
            gallery = gr.Gallery(label="Kết quả", columns=3, object_fit="contain", scale=7, elem_id="gallery")
            with gr.Column(scale=13, min_width=640, elem_id="detail-col"):
                detail = gr.HTML(START_TEXT, elem_id="detail", js_on_load=FOCUS_JS)

        outputs = [gallery, note, detail, hits_state]
        go.click(run, [query, mode, k], outputs)
        query.submit(run, [query, mode, k], outputs)
        mode.change(run, [query, mode, k], outputs)
        lucky.click(random_caption, None, query).then(run, [query, mode, k], outputs)
        gallery.select(pick, [hits_state, mode], detail)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--run", default=DEFAULT_RUN,
                    help="trained graph reranker run for the CLIP + Đồ thị mode (name or folder); default: the main "
                         "model countonly_factual_r3, seed 0 = best val R@1 of its 3 seeds; main_r3_seed0 = level 1")
    ap.add_argument("--no-graph", action="store_true", help="CLIP mode only (no model checkpoint needed)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--parser-device", default=None, help="device of the FACTUAL caption parser (default: --device)")
    args = ap.parse_args()

    cfg = load_config()
    service = SearchService.from_config(split=args.split, cfg=cfg)
    if not args.no_graph:
        service.add_mode("clip_graph", GraphRerankMode(cfg, args.split, service.encoder, args.run, args.device,
                                                       args.parser_device))
    missing = [m["path"].name for m in service.meta.values() if not m["path"].exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing; run: python scripts/download_images.py --splits {args.split}")
    build(service, args.split).launch(server_name=args.host, server_port=args.port,
                                      allowed_paths=[str(resolve(cfg, "raw") / "images")], css=CSS,
                                      js=LIGHT_THEME_JS)


if __name__ == "__main__":
    main()
