"""Unit tests for automatic educational diagram retrieval."""

from app.images import select_image


def test_select_image_returns_none_on_refusal():
    img = select_image("How is sound produced?", "I couldn't find that in this chapter.", "sound", refused=True, use_fake=True)
    assert img is None


def test_select_image_returns_none_for_unrelated_topic():
    img = select_image("How do plants make food?", "Photosynthesis uses sunlight.", "biology_ch1", refused=False, use_fake=True)
    assert img is None


def test_select_image_matches_sound_diagram():
    img = select_image(
        "How do vocal cords in the larynx produce human speech?",
        "The human voice box has stretched vocal cords that vibrate.",
        "sound",
        refused=False,
        min_sim=0.05,
        use_fake=True,
    )
    assert img is not None
    assert img["filename"] == "VocalCordsDiagram.png"
