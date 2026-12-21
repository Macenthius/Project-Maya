"""
test_recording.py — Opt-in input recording (src/recording.py + main.py wiring).
"""

import wave

import numpy as np

from src.recording import SessionRecorder
from tests.conftest import pcm_bytes


def _read_wav(path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return rate, data


class TestSessionRecorder:
    def test_writes_valid_int16_wav(self, tmp_path):
        path = tmp_path / "rec" / "s1.wav"
        rec = SessionRecorder(path, 16_000)
        rec.write(np.full(512, 0.5, dtype=np.float32))
        rec.write(np.full(512, -2.0, dtype=np.float32))  # clipped to -1.0
        rec.close()
        rate, data = _read_wav(path)
        assert rate == 16_000
        assert data.size == 1024 and rec.frames == 1024
        assert data[0] == int(0.5 * 32767) and data[-1] == -32767

    def test_header_valid_before_close(self, tmp_path):
        # The server may be killed mid-session: the file must still be readable.
        path = tmp_path / "s2.wav"
        rec = SessionRecorder(path, 16_000)
        rec.write(np.zeros(512, dtype=np.float32))
        _, data = _read_wav(path)
        assert data.size == 512
        rec.close()

    def test_unwritable_path_does_not_raise(self, tmp_path):
        rec = SessionRecorder(tmp_path, 16_000)  # a directory, not a file
        assert rec.active is False
        rec.write(np.zeros(512, dtype=np.float32))  # no-op, no exception
        rec.close()
        rec.close()  # idempotent


class TestRecordingWiring:
    def _run_session(self, test_app, monkeypatch, tmp_path, enabled: bool) -> list:
        import src.main as main_module  # noqa: PLC0415

        client, mock_vad = test_app
        mock_vad.process_chunk.return_value = None  # no speech events needed
        monkeypatch.setattr(main_module.settings.audio, "record_input", enabled)
        monkeypatch.setattr(main_module.settings.audio, "record_dir", str(tmp_path))
        chunk = pcm_bytes(np.full(512, 0.1, dtype=np.float32))
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            for _ in range(3):
                ws.send_bytes(chunk)
                ws.receive_json()  # viz frame: chunk processed
        return list(tmp_path.glob("*.wav"))

    def test_enabled_records_every_chunk(self, test_app, monkeypatch, tmp_path):
        (path,) = self._run_session(test_app, monkeypatch, tmp_path, enabled=True)
        _, data = _read_wav(path)
        assert data.size == 3 * 512

    def test_disabled_writes_nothing(self, test_app, monkeypatch, tmp_path):
        assert self._run_session(test_app, monkeypatch, tmp_path, enabled=False) == []
