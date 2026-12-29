from pathlib import Path

import pytest

from tikka_vision.config import Config

EXAMPLE = Path(__file__).resolve().parent.parent / "config.example.toml"


def test_the_example_config_loads_and_means_what_it_says():
    c = Config.load(EXAMPLE)
    assert c.ring_spacing == 120.0 and c.port == 3181
    assert [x.device for x in c.cameras] == ["usb:1-1", "usb:3-1", "usb:3-2"]
    assert c.detection.diff_threshold == 28


def test_unknown_detection_settings_are_refused(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[detection]\nnot_a_setting = 1\n")
    with pytest.raises(ValueError):
        Config.load(p)
