import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shelfsentinel.llm.provider_manager import ProviderManager
from shelfsentinel.llm.provider_status import ProviderStatus


class RecordingProvider:
    def __init__(self):
        self.calls = []

    def ask_with_images(self, prompt, frames):
        self.calls.append((prompt, frames))
        return {"clear_view": True, "claims": []}


def test_ask_with_images_sends_all_frames_in_one_provider_request():
    client = RecordingProvider()
    manager = ProviderManager([ProviderStatus("gemini", client)], log=lambda _: None)
    frames = [object() for _ in range(10)]

    result = manager.ask_with_images("prompt", frames)

    assert result == {"clear_view": True, "claims": []}
    assert client.calls == [("prompt", frames)]


def test_ask_with_images_rejects_empty_frame_list():
    manager = ProviderManager([], log=lambda _: None)

    try:
        manager.ask_with_images("prompt", [])
    except ValueError as exc:
        assert str(exc) == "frames must not be empty"
    else:
        raise AssertionError("expected an empty frame list to be rejected")
