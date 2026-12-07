import pytest

pytest.importorskip("gradio")

from app.demo_app import caption_index, gold_note  # noqa: E402

META = {10: {"captions": ["A cute brown dog laying on a blanket."]},
        20: {"captions": ["A man riding a horse.", "Two people on horses"]},
        30: {"captions": ["a man riding  a horse"]}}


def test_typed_caption_finds_its_image_without_case_spacing_or_final_period():
    index = caption_index(META)
    assert gold_note("a cute brown DOG laying on a blanket", index, [7, 10], 50) == \
        "\n\nCâu này là caption của ảnh `10`: hạng **2**."


def test_free_text_query_has_no_gold_note():
    assert gold_note("a dog in the snow", caption_index(META), [10], 50) == ""


def test_gold_outside_the_pool_and_captions_shared_by_several_images():
    index = caption_index(META)
    assert gold_note("A cute brown dog laying on a blanket", index, [20], 50).endswith("ngoài top-50.")
    assert gold_note("A man riding a horse", index, [30, 20], 50) == \
        "\n\nCâu này là caption của 2 ảnh; ảnh xếp cao nhất trong số đó: hạng **1**."
