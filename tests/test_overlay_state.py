"""OverlayViewModel headless unit tests."""
from __future__ import annotations

from app.overlay_ui import OverlayViewModel


def test_overlay_vm_state_and_controls() -> None:
    vm = OverlayViewModel()
    assert vm.set_opacity(1.5) == 1.0
    assert vm.set_opacity(0.05) == 0.25
    assert vm.set_font_size(100) == 42
    assert vm.set_font_size(4) == 12
    assert vm.toggle_click_through() is True
    assert vm.toggle_click_through() is False

    vm.apply_state(
        {
            "ready": {"asr_online": "ready", "mt": "loading"},
            "partials": {"peer": {"text": "Hello", "draft_tgt": "你好"}},
            "last": {"channel": "me", "src": "早上好", "tgt": "Good morning"},
        }
    )
    assert vm.status_line == "1/2 模块就绪"
    assert vm.peer_text == "Hello"
    assert vm.peer_sub == "你好"
    assert vm.me_text == "早上好"
    assert vm.me_sub == "Good morning"
    assert vm.live_channel == "peer"

    payload = OverlayViewModel.build_device_payload(
        [{"name": "Speakers"}], ["Loopback A"]
    )
    assert payload == {"outputs": ["Speakers"], "loopbacks": ["Loopback A"]}
