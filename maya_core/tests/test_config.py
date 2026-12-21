"""
test_config.py — Model path resolution and missing-file reporting.

No model files are needed: tmp_path stands in for the models folder.
"""

import os
from pathlib import Path

import pytest

from src import config
from src.config import AppConfig, missing_model_files


class TestModelPaths:
    def test_default_models_dir_is_repo_relative(self):
        # Must match the folder scripts/download_model.py saves to.
        assert config.REPO_ROOT == Path(config.__file__).resolve().parents[2]
        assert (config.REPO_ROOT / "maya_core" / "src" / "config.py").is_file()

    def test_model_path_uses_models_dir_without_override(self, monkeypatch, tmp_path):
        monkeypatch.delenv("MAYA_LLM_MODEL_PATH", raising=False)
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
        result = config._model_path("MAYA_LLM_MODEL_PATH", "x.gguf")
        assert Path(result) == tmp_path / "x.gguf"

    def test_model_path_env_override_wins(self, monkeypatch, tmp_path):
        custom = tmp_path / "elsewhere" / "model.gguf"
        monkeypatch.setenv("MAYA_LLM_MODEL_PATH", str(custom))
        assert Path(config._model_path("MAYA_LLM_MODEL_PATH", "x.gguf")) == custom

    def test_defaults_resolve_inside_models_dir(self):
        # Defaults are computed at import time, so a developer's own env
        # overrides would legitimately change them — skip in that case.
        overrides = ("MAYA_LLM_MODEL_PATH", "MAYA_TTS_MODEL_PATH", "MAYA_TTS_VOICES_PATH")
        if any(os.environ.get(v) for v in overrides):
            pytest.skip("model path override set in environment")
        cfg = AppConfig()
        for path in (cfg.llm.model_path, cfg.tts.model_path, cfg.tts.voices_path):
            assert Path(path).parent == config.MODELS_DIR


class TestMissingModelFiles:
    def _cfg(self, tmp_path: Path) -> AppConfig:
        cfg = AppConfig()
        cfg.llm.model_path = str(tmp_path / "llm.gguf")
        cfg.tts.model_path = str(tmp_path / "tts.onnx")
        cfg.tts.voices_path = str(tmp_path / "voices.bin")
        return cfg

    def test_reports_every_missing_file_with_its_path(self, tmp_path):
        missing = missing_model_files(self._cfg(tmp_path))
        assert missing == {
            "llm": str(tmp_path / "llm.gguf"),
            "tts_model": str(tmp_path / "tts.onnx"),
            "tts_voices": str(tmp_path / "voices.bin"),
        }

    def test_empty_when_all_present(self, tmp_path):
        for name in ("llm.gguf", "tts.onnx", "voices.bin"):
            (tmp_path / name).write_bytes(b"x")
        assert missing_model_files(self._cfg(tmp_path)) == {}


class TestSttUnloadEachTurn:
    """MAYA_STT_UNLOAD_EACH_TURN decision (audit F5)."""

    @pytest.mark.parametrize(
        ("mode", "device", "expected"),
        [
            ("auto", "cpu", False),   # CPU STT holds no VRAM: keep it loaded
            ("auto", "cuda", True),   # GPU STT must make room for the LLM
            ("auto", "auto", True),   # faster-whisper "auto" may pick the GPU
            ("AUTO", " CPU ", False),
            ("always", "cpu", True),  # forces the old behaviour for A/B tests
            ("1", "cpu", True),
            ("never", "cuda", False),
            ("false", "cuda", False),
            ("bogus", "cpu", False),  # unknown value -> auto
            ("bogus", "cuda", True),
        ],
    )
    def test_mode_and_device(self, mode: str, device: str, expected: bool) -> None:
        assert config.stt_unload_each_turn(mode, device) is expected


class TestEnvFile:
    """.env loading: env var → .env → defaults (config.load_env_file)."""

    def test_loads_values_and_skips_comments(self, tmp_path, monkeypatch):
        env = tmp_path / ".env"
        env.write_text(
            "# tuned by scripts/vad_harness.py\n\nMAYA_T_A=0.55\nMAYA_T_B = '700'\nnot a line\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("MAYA_T_A", raising=False)
        monkeypatch.delenv("MAYA_T_B", raising=False)
        found = config.load_env_file(env)
        assert found == {"MAYA_T_A": "0.55", "MAYA_T_B": "700"}
        assert os.environ["MAYA_T_A"] == "0.55"
        assert os.environ["MAYA_T_B"] == "700"
        monkeypatch.delenv("MAYA_T_A")
        monkeypatch.delenv("MAYA_T_B")

    def test_real_environment_wins(self, tmp_path, monkeypatch):
        env = tmp_path / ".env"
        env.write_text("MAYA_T_C=from_file\n", encoding="utf-8")
        monkeypatch.setenv("MAYA_T_C", "from_env")
        config.load_env_file(env)
        assert os.environ["MAYA_T_C"] == "from_env"

    def test_missing_file_is_fine(self, tmp_path):
        assert config.load_env_file(tmp_path / "nope.env") == {}
