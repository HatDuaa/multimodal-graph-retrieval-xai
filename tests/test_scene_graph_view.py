import re

from PIL import Image

from src.data.graph_store import GraphStore
from src.explain.match_view import image_frame
from src.explain.scene_graph_view import components, new_pairs, scene_graph_view, structure_of, undirected

GRAPH = {"width": 200, "height": 100,
         "objects": [{"id": 0, "name": "dog", "box": [10, 10, 30, 30], "boxes": 2},
                     {"id": 1, "name": "blanket", "box": [50, 10, 30, 30]},
                     {"id": 2, "name": "window", "box": [150, 60, 30, 30]},
                     {"id": 3, "name": "lamp", "box": [160, 10, 20, 20]}],
         "relations": [{"subject": 0, "predicate": "on", "object": 1}]}


def frame(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (200, 100)).save(path)
    return image_frame(path, [200, 100])


def test_structure_keeps_labelled_edges_and_splits_added_ones_into_knn_and_bridges():
    parts = GraphStore._graph_parts(GRAPH, knn_edges=1, global_node=True)
    structure = structure_of(parts, 1)
    assert [n["name"] for n in structure["nodes"]] == ["dog", "blanket", "window", "lamp"]
    assert structure["edges"] == [(0, 1, "on")]
    assert len(structure["knn"]) + len(structure["bridges"]) == len(parts["added_edges"])
    assert len(structure["bridges"]) == parts["bridge_edges"]
    pairs = [(0, 1)] + structure["knn"] + structure["bridges"]
    assert components(4, [(0, 1)]) == 3 and components(4, pairs) == 1
    assert structure["global_node"] and structure["k"] == 1


def test_without_completion_edges_nothing_is_added():
    structure = structure_of(GraphStore._graph_parts(GRAPH), 0)
    assert structure["knn"] == [] and structure["bridges"] == [] and not structure["global_node"]


def test_view_draws_every_node_and_labelled_edge_and_hides_added_edges_behind_the_toggle(tmp_path):
    parts = GraphStore._graph_parts(GRAPH, knn_edges=1, global_node=True)
    structure = structure_of(parts, 1)
    view = scene_graph_view(structure, frame(tmp_path), "7")
    assert view.count('<g class="node">') == 4
    assert view.count('marker-end="url(#sg-arrow-7)"') == 1
    assert 'class="sg-toggle"' in view
    added = re.search(r'<g class="added">(.*?)</g>', view).group(1)
    joined = {(0, 1)}
    assert added.count("<line") == len([p for p in undirected(structure["knn"] + structure["bridges"]) if p not in joined])
    assert "gộp 2 hộp" in view
    assert "3 thành phần liên thông" in view and "Sau khi thêm: 1 thành phần liên thông" in view


def test_view_without_added_edges_has_no_toggle(tmp_path):
    view = scene_graph_view(structure_of(GraphStore._graph_parts(GRAPH), 0), frame(tmp_path))
    assert "sg-toggle" not in view and 'class="muted after"' not in view


def test_view_draws_the_global_node_above_the_image_with_an_edge_to_every_node(tmp_path):
    structure = structure_of(GraphStore._graph_parts(GRAPH, knn_edges=1, global_node=True), 1)
    view = scene_graph_view(structure, frame(tmp_path))
    assert 'class="sg-global-toggle"' in view and view.count('<g class="global-node">') == 1
    edges = re.search(r'<g class="global-edges"[^>]*>(.*?)</g>', view).group(1)
    assert edges.count("<line") == 4
    assert re.search(r'viewBox="0 -[\d.]+ 200 [\d.]+"', view)
    assert "nối hai chiều với cả 4 node (8 cạnh)" in view


def test_view_without_global_node_keeps_the_image_frame(tmp_path):
    view = scene_graph_view(structure_of(GraphStore._graph_parts(GRAPH, knn_edges=1), 1), frame(tmp_path))
    assert "global-node" not in view and "sg-global-toggle" not in view
    assert 'viewBox="0 0 200 100"' in view


def test_a_knn_edge_reversing_a_labelled_edge_is_not_counted_or_drawn_as_a_new_pair(tmp_path):
    structure = structure_of(GraphStore._graph_parts(GRAPH, knn_edges=1), 1)
    assert (1, 0) in structure["knn"]
    assert (0, 1) not in new_pairs(structure["knn"], {(0, 1)})
    view = scene_graph_view(structure, frame(tmp_path))
    added = re.search(r'<g class="added">(.*?)</g>', view).group(1)
    assert 'x1="25.0" y1="25.0" x2="65.0" y2="25.0"' not in added and 'x1="65.0" y1="25.0" x2="25.0"' not in added
    assert f"Thêm {len(new_pairs(structure['knn'], {(0, 1)}))} cặp node" in view


def test_a_node_with_a_zero_size_box_is_still_drawn_with_its_edges(tmp_path):
    graph = {**GRAPH, "objects": [*GRAPH["objects"][:3], {"id": 3, "name": "lamp", "box": [160, 10, 20, 0]}]}
    structure = structure_of(GraphStore._graph_parts(graph, knn_edges=1, global_node=True), 1)
    view = scene_graph_view(structure, frame(tmp_path))
    assert view.count('<g class="node">') == 4
    assert re.search(r'<g class="global-edges"[^>]*>(.*?)</g>', view).group(1).count("<line") == 4


def test_self_loops_are_not_counted_and_the_hint_stays_when_added_edges_are_shown(tmp_path):
    graph = {**GRAPH, "relations": [*GRAPH["relations"], {"subject": 2, "predicate": "has", "object": 2}]}
    view = scene_graph_view(structure_of(GraphStore._graph_parts(graph, knn_edges=1), 1), frame(tmp_path))
    assert "1 cạnh có nhãn" in view
    after = re.search(r'<p class="muted after">(.*?)</p>', view).group(1)
    assert "Rê chuột lên một node" in after
