import html

from src.explain.match_view import shorten

LABELLED, KNN, BRIDGE, GLOBAL = "#0f766e", "#64748b", "#d97706", "#7c3aed"

CSS = """
#detail .sg { margin: 2px 0 8px; }
#detail .sg-image { display: block; width: 100%; max-height: 62vh; }
#detail .sg g.added { display: none; }
#detail .sg:has(.sg-toggle:checked) g.added { display: inline; }
#detail .sg span.added { opacity: 0.4; transition: opacity 0.12s; }
#detail .sg:has(.sg-toggle:checked) span.added { opacity: 1; }
#detail .sg g.global-edges { display: none; }
#detail .sg:has(.sg-global-toggle:checked) g.global-edges,
#detail .sg svg:has(.global-node:hover) g.global-edges { display: inline; }
#detail .sg .global-node { cursor: default; }
#detail .sg:has(.sg-toggle:checked) .before { display: none; }
#detail .sg:not(:has(.sg-toggle:checked)) .after { display: none; }
#detail .sg .node .box { display: none; }
#detail .sg .node:hover .box { display: inline; }
#detail .sg .node { cursor: default; }
#detail .sg-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; margin: 0 0 4px;
                  font-size: 0.85rem; }
#detail .sg-bar label { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; cursor: pointer; }
#detail .sg-key { display: inline-flex; align-items: center; gap: 5px; color: #4b5563; }
"""


def esc(value) -> str:
    return html.escape(str(value))


def structure_of(parts: dict, knn_edges: int) -> dict:
    objects = parts["raw"]["objects"]
    added = [(s, t) for s, t, _ in parts.get("added_edges", [])]
    bridges = parts.get("bridge_edges", 0)
    return {"nodes": [{"name": objects[i].get("name", ""), "box": objects[i].get("box"),
                       "merged": int(objects[i].get("boxes") or 1)} for i in parts["node_indices"]],
            "edges": [(s, t, p) for s, t, p in parts["edges"]],
            "knn": added[:len(added) - bridges], "bridges": added[len(added) - bridges:],
            "k": int(knn_edges), "global_node": bool(parts.get("global_node"))}


def components(n: int, pairs) -> int:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    return len({find(x) for x in range(n)})


def undirected(pairs) -> list[tuple[int, int]]:
    return list(dict.fromkeys(tuple(sorted(pair)) for pair in pairs))


def node_box(box):
    try:
        x, y, w, h = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    return x, y, max(w, 1.), max(h, 1.)


def new_pairs(pairs, joined) -> list[tuple[int, int]]:
    return [pair for pair in undirected(pairs) if pair not in joined]


def _centre(box, scale):
    x, y, w, h = box
    return (x + w / 2) * scale[0], (y + h / 2) * scale[1]


def _line(a, b, color, width, dash="", arrow=""):
    return (f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{color}" '
            f'stroke-width="{width}" vector-effect="non-scaling-stroke" stroke-linecap="round"{dash}{arrow}/>')


def _text(x, y, text, size, color, weight=400, anchor="middle"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.1f}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}" dominant-baseline="central" stroke="#fff" stroke-width="{size * 0.28:.1f}" '
            f'stroke-linejoin="round" paint-order="stroke">{esc(text)}</text>')


def _toward(a, b, gap):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    cut = min(gap, length / 3)
    return b[0] - dx / length * cut, b[1] - dy / length * cut


class LabelSpace:
    def __init__(self, width, height):
        self.width, self.height, self.taken = width, height, []

    def block(self, x, y, radius):
        self.taken.append((x - radius, y - radius, x + radius, y + radius))

    def _rect(self, x, y, text, size, anchor):
        w, h = 0.58 * size * len(text) + 0.4 * size, 1.2 * size
        left = {"middle": x - w / 2, "start": x, "end": x - w}[anchor]
        return left, y - h / 2, left + w, y + h / 2

    def _free(self, rect):
        inside = rect[0] >= 0 and rect[1] >= 0 and rect[2] <= self.width and rect[3] <= self.height
        return inside and all(rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3]
                              for r in self.taken)

    def place(self, text, size, spots, fallback=True):
        for x, y, anchor in spots:
            rect = self._rect(x, y, text, size, anchor)
            if self._free(rect):
                self.taken.append(rect)
                return x, y, anchor
        if not fallback:
            return None
        x, y, anchor = spots[0]
        self.taken.append(self._rect(x, y, text, size, anchor))
        return x, y, anchor


def scene_graph_svg(structure: dict, frame: dict, uid: str = "0") -> tuple[str, int]:
    width, height = frame["size"]
    scale, unit = frame["scale"], max(width, height) / 100
    nodes = structure["nodes"]
    boxes = [node_box(node["box"]) for node in nodes]
    joined = set(undirected((s, t) for s, t, _ in structure["edges"]))
    centres = [_centre(box, scale) if box else None for box in boxes]
    marker = (f'<marker id="sg-arrow-{uid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{1.8 * unit:.1f}" '
              f'markerHeight="{1.8 * unit:.1f}" markerUnits="userSpaceOnUse" orient="auto">'
              f'<path d="M0,0 L10,5 L0,10 z" fill="{LABELLED}"/></marker>')
    added = []
    for pairs, color in ((structure["knn"], KNN), (structure["bridges"], BRIDGE)):
        for s, t in new_pairs(pairs, joined):
            if centres[s] and centres[t]:
                added.append(_line(centres[s], centres[t], color, 1.6, ' stroke-dasharray="5 3"'))
    space = LabelSpace(width, height)
    for centre in centres:
        if centre:
            space.block(*centre, 1.1 * unit)
    node_size, predicate_size = 2.4 * unit, 2.0 * unit
    dots = []
    for node, box, centre in zip(nodes, boxes, centres):
        if not centre:
            continue
        x, y, w, h = box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1]
        label = shorten(node["name"], 16)
        gap = 1.6 * unit
        cx, cy = centre
        spots = [(cx, cy - gap - node_size / 2, "middle"), (cx, cy + gap + node_size / 2, "middle"),
                 (cx + gap, cy, "start"), (cx - gap, cy, "end")]
        lx, ly, anchor = space.place(label, node_size, spots)
        merged = f" (gộp {node['merged']} hộp)" if node["merged"] > 1 else ""
        dots.append(f'<g class="node"><title>{esc(node["name"])}{merged}</title>'
                    f'<rect class="box" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" '
                    f'stroke="#111827" stroke-width="2" vector-effect="non-scaling-stroke"/>'
                    f'<circle cx="{centre[0]:.1f}" cy="{centre[1]:.1f}" r="{0.9 * unit:.1f}" fill="#111827" '
                    f'stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke"/>'
                    + _text(lx, ly, label, node_size, "#111827", 600, anchor) + "</g>")
    labelled, predicates, hidden = [], [], 0
    for s, t, predicate in structure["edges"]:
        if not (centres[s] and centres[t]) or s == t:
            continue
        a, b = centres[s], centres[t]
        end = _toward(a, b, 1.4 * unit)
        title = f'<title>{esc(nodes[s]["name"])} –{esc(predicate)}→ {esc(nodes[t]["name"])}</title>'
        arrow = f' marker-end="url(#sg-arrow-{uid})"'
        labelled.append(f"<g>{title}" + _line(a, end, LABELLED, 2.2, arrow=arrow) + "</g>")
        text = shorten(predicate, 18)
        spots = [(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, "middle") for f in (0.5, 0.38, 0.62, 0.28, 0.72)]
        spot = space.place(text, predicate_size, spots, fallback=False)
        if spot is None:
            hidden += 1
        else:
            predicates.append(f"<g>{title}" + _text(spot[0], spot[1], text, predicate_size, LABELLED, 600) + "</g>")
    band, backdrop, global_edges, global_node = (_global_band(structure, centres, width, unit)
                                                  if structure["global_node"] else (0, "", "", ""))
    view_box = f"0 {-band:.1f} {width} {height + band:.1f}" if band else f"0 0 {width} {height}"
    svg = (f'<svg class="sg-image" viewBox="{view_box}" '
           f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Đồ thị của ảnh vẽ trên ảnh"><defs>{marker}</defs>{backdrop}'
           f'<image href="{frame["href"]}" x="0" y="0" width="{width}" height="{height}"/>'
           f'<rect width="{width}" height="{height}" fill="#fff" opacity="0.4"/>'
           f'<g class="added">{"".join(added)}</g>{global_edges}{"".join(labelled)}{"".join(dots)}'
           f'{"".join(predicates)}{global_node}</svg>')
    return svg, hidden


def _global_band(structure, centres, width, unit):
    band = 7 * unit
    hub = (width / 2, -band / 2)
    size = 1.5 * unit
    lines = "".join(_line(hub, _toward(hub, centre, 1.2 * unit), GLOBAL, 1.4) for centre in centres if centre)
    edges = f'<g class="global-edges" opacity="0.75">{lines}</g>'
    count = len(structure["nodes"])
    diamond = (f'<path d="M{hub[0]:.1f},{hub[1] - size:.1f} L{hub[0] + size:.1f},{hub[1]:.1f} '
               f'L{hub[0]:.1f},{hub[1] + size:.1f} L{hub[0] - size:.1f},{hub[1]:.1f} z" fill="{GLOBAL}" '
               f'stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke"/>')
    title = (f"Node toàn cục: không phải vật thể trong ảnh; nối hai chiều với cả {count} node "
             f"bằng vector \"[global]\" học được")
    backdrop = f'<rect x="0" y="{-band:.1f}" width="{width}" height="{band:.1f}" fill="#f5f3ff"/>'
    node = (f'<g class="global-node"><title>{esc(title)}</title>'
            f'<rect x="{hub[0] - 3 * size:.1f}" y="{hub[1] - 2 * size:.1f}" width="{6 * size:.1f}" '
            f'height="{4 * size:.1f}" fill="transparent"/>{diamond}'
            + _text(hub[0] + 2 * size, hub[1], "node toàn cục [global]", 2.4 * unit, GLOBAL, 600, "start")
            + "</g>")
    return band, backdrop, edges, node


def _key(color, dashed=False):
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    return (f'<svg width="22" height="8" aria-hidden="true"><line x1="1" y1="4" x2="21" y2="4" stroke="{color}" '
            f'stroke-width="2"{dash}/></svg>')


def scene_graph_view(structure: dict, frame: dict, uid: str = "0") -> str:
    n, labelled = len(structure["nodes"]), [(s, t, p) for s, t, p in structure["edges"] if s != t]
    pairs = [(s, t) for s, t, _ in labelled]
    joined = set(undirected(pairs))
    knn, bridges = new_pairs(structure["knn"], joined), new_pairs(structure["bridges"], joined)
    before = components(n, pairs) if n else 0
    after = components(n, pairs + structure["knn"] + structure["bridges"]) if n else 0
    merged = sum(1 for node in structure["nodes"] if node["merged"] > 1)
    merged_note = f", trong đó {merged} node gộp từ nhiều hộp trùng" if merged else ""
    has_completion = bool(knn or bridges)
    toggle = (f'<label><input type="checkbox" class="sg-toggle"> Hiện cạnh bổ sung</label>'
              f'<span class="sg-key added">{_key(KNN, True)}{structure["k"]} láng giềng gần nhất</span>'
              f'<span class="sg-key added">{_key(BRIDGE, True)}nối thành phần rời</span>'
              if has_completion else "")
    global_toggle = (f'<label><input type="checkbox" class="sg-global-toggle"> Hiện cạnh của node toàn cục</label>'
                     f'<span class="sg-key">{_key(GLOBAL)}node toàn cục ↔ mọi node</span>'
                     if structure["global_node"] else "")
    bar = (f'<div class="sg-bar"><span class="sg-key">{_key(LABELLED)}quan hệ có nhãn (Visual Genome)'
           f'</span>{toggle}{global_toggle}</div>')
    base = (f"{n} node{merged_note}; {len(labelled)} cạnh có nhãn; {before} thành phần liên thông "
            f"(node lẻ cũng tính một thành phần).")
    global_note = (f"; thêm 1 node toàn cục (ô tím phía trên ảnh) nối hai chiều với cả {n} node ({2 * n} cạnh) "
                   f"bằng vector \"[global]\" học được" if structure["global_node"] else "")
    added_line = (f"Thêm {len(knn)} cặp node nối theo {structure['k']} láng giềng gần nhất (khoảng cách tâm hộp) và "
                  f"{len(bridges)} cặp nối các thành phần rời{global_note}. Sau khi thêm: {after} thành phần liên "
                  f"thông. Cạnh thêm không có nhãn và không thành bộ ba để chấm điểm: chúng chỉ truyền tin trong GAT, "
                  f"mang một vector \"[none]\" học được thay cho vector quan hệ, cộng 6 số hình học của hai hộp "
                  f"như mọi cạnh có hộp.")
    svg, hidden = scene_graph_svg(structure, frame, uid)
    hint = "Rê chuột lên một node để thấy hộp của nó" + (
        f", lên một cạnh để đọc quan hệ ({hidden} nhãn quan hệ không đủ chỗ nên không in)." if hidden else ".")
    if structure["global_node"]:
        hint += " Rê chuột lên node toàn cục để thấy cạnh của nó."
    counts = (f'<p class="muted before">{base} {hint}</p>'
              + (f'<p class="muted after">{base} {added_line} {hint}</p>' if has_completion else ""))
    return f'<div class="sg">{bar}{svg}{counts}</div>'
