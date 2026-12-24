#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cohere Transcribe 2 后端回归测试（不依赖真实 torch / 4 GB 权重）。

背景
----
Transcribe 2 是 Apache 2.0 开放权重模型，由 transformers>=5.27.0 原生支持，
但**没有原生流式能力**，只能接管「句末精修 + 离线整段转写」。流式草稿层
仍是 sherpa-onnx Paraformer。所以本测试聚焦三件事：

1. 参数映射 / 短片段语种策略 / 16k mono 归一化（纯函数，无依赖）；
2. 用假 torch+transformers 栈验证后端确实按 HF 模型卡的 API 调用；
3. 缺可选依赖时的醒目回退、以及 CLI / GUI / 下载脚本的选项一致性。

Run:  python tests/test_transcribe2.py
"""
from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from speakercaption import asr, cli, live_asr, live_core, live_ui, model_paths  # noqa: E402
from speakercaption import transcribe2 as t2  # noqa: E402
from speakercaption.live_gui import (  # noqa: E402
    ADVANCED_FIELDS, FINAL, T2, T2_MODE, T2_SHORT_LANG, T2_TIERS)
from speakercaption.settings import UI_KEYS  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 纯函数
# ---------------------------------------------------------------------------
class PureFunctionTests(unittest.TestCase):
    def test_version_check_accepts_5_27_and_rejects_older(self):
        self.assertEqual(t2._version_tuple("5.27.0"), (5, 27, 0))
        self.assertGreaterEqual(t2._version_tuple("5.27.0"), t2.MIN_TRANSFORMERS)
        self.assertLess(t2._version_tuple("4.46.3"), t2.MIN_TRANSFORMERS)

    def test_auto_language_maps_to_none(self):
        for v in ("", "auto", "AUTO", "none", "null", None):
            self.assertIsNone(t2._normalize_language(v, None, 10.0))

    def test_explicit_language_is_passed_through(self):
        self.assertEqual(t2._normalize_language("zh", None, 10.0), "zh")
        self.assertEqual(t2._normalize_language("EN", None, 10.0), "en")

    def test_short_clip_uses_hint_but_long_clip_stays_auto(self):
        """模型卡：短于 4s 自动语种检测变差，建议显式给语言但不该污染长段。"""
        self.assertEqual(t2._normalize_language("auto", "zh", 1.5), "zh")
        self.assertIsNone(t2._normalize_language("auto", "zh", 6.0))
        self.assertEqual(t2._normalize_language("en", "zh", 1.5), "en")
        self.assertIsNone(t2._normalize_language("auto", "auto", 1.0))

    def test_short_threshold_is_4_seconds(self):
        self.assertEqual(t2.AUTO_LANG_MIN_SEC, 4.0)
        self.assertEqual(t2._normalize_language("auto", "zh", 3.99), "zh")
        self.assertIsNone(t2._normalize_language("auto", "zh", 4.01))

    def test_to_mono_16k_downmixes_and_resamples(self):
        a = (np.ones((44100, 2), dtype=np.float32) * 0.25)
        b = t2._to_mono_16k(a, 44100)
        self.assertEqual(b.shape, (16000,))
        self.assertEqual(b.dtype, np.float32)
        self.assertAlmostEqual(float(b.mean()), 0.25, places=3)
        self.assertTrue(b.flags.c_contiguous)

    def test_to_mono_16k_is_noop_at_16k(self):
        a = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        b = t2._to_mono_16k(a, 16000)
        np.testing.assert_allclose(b, a)

    def test_tiers_and_sizes(self):
        self.assertEqual(set(t2.TIERS), {"cohere-transcribe-2.0",
                                          "cohere-transcribe-2.0-nano"})
        self.assertIn("GB", t2.tier_size("cohere-transcribe-2.0"))
        self.assertIn("MB", t2.tier_size("cohere-transcribe-2.0-nano"))
        self.assertEqual(t2.tier_size("bogus"), "?")

    def test_supports_14_languages_and_two_modes(self):
        self.assertEqual(len(t2.LANGUAGES), 14)
        for c in ("zh", "en", "ja", "ko", "ar", "vi"):
            self.assertIn(c, t2.LANGUAGES)
        self.assertEqual(tuple(t2.TRANSCRIPT_MODES), ("verbatim", "clean"))


# ---------------------------------------------------------------------------
# 2. 模型来源解析
# ---------------------------------------------------------------------------
class ResolveTests(unittest.TestCase):
    def test_tier_names_resolve_to_hf_repo_ids(self):
        # 隔离工程内已下载的权重目录与 HF 缓存，无论本机是否下过权重都稳定
        with tempfile.TemporaryDirectory() as tmp:
            empty_home = Path(tmp) / "no-weights"
            with mock.patch.object(model_paths, "TRANSCRIBE2_HOME", empty_home), \
                 mock.patch.object(model_paths, "find_transcribe2_in_hf_cache",
                                   return_value=None):
                self.assertEqual(model_paths.resolve_transcribe2("cohere-transcribe-2.0"),
                                  ("CohereLabs/cohere-transcribe-2.0", "hub"))
                self.assertEqual(model_paths.resolve_transcribe2("cohere-transcribe-2.0-nano"),
                                  ("CohereLabs/cohere-transcribe-2.0-nano", "hub"))

    def test_repo_id_form_is_not_mistaken_for_a_local_path(self):
        """org/name 含 '/'，_looks_like_path 会误判成路径（历史坑）。"""
        self.assertEqual(model_paths.resolve_transcribe2("CohereLabs/cohere-transcribe-2.0"),
                         ("CohereLabs/cohere-transcribe-2.0", "hub"))

    def test_missing_explicit_path_never_silently_downgrades(self):
        src, origin = model_paths.resolve_transcribe2(str(ROOT / "no-such-model-dir"))
        self.assertIsNone(src)
        self.assertEqual(origin, "missing")

    def test_project_local_dir_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model.safetensors").write_bytes(b"x")
            (d / "config.json").write_text("{}")
            (d / "tokenizer.json").write_text("{}")
            # 显式路径
            self.assertEqual(model_paths.resolve_transcribe2(str(d))[1], "local")
            # download_root 指向目录本身
            self.assertEqual(model_paths.resolve_transcribe2(
                "cohere-transcribe-2.0", str(d))[1], "local")
            # 工程内 models/transcribe2/<tier>
            with mock.patch.object(model_paths, "TRANSCRIBE2_HOME", d.parent):
                (d.parent / "cohere-transcribe-2.0").mkdir(exist_ok=True)
                for f in ("model.safetensors", "config.json", "tokenizer.json"):
                    (d.parent / "cohere-transcribe-2.0" / f).write_text("{}")
                # 用临时目录名当 tier，避免和真实工程目录耦合
                with mock.patch.dict(model_paths.TRANSCRIBE2_REPOS, {d.name: "fake/repo"}):
                    src, origin = model_paths.resolve_transcribe2(d.name)
                    self.assertEqual(origin, "local")
                    self.assertEqual(Path(src).resolve(), d.resolve())

    def test_is_transcribe2_dir_needs_all_three_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertFalse(model_paths.is_transcribe2_dir(d))
            (d / "model.safetensors").write_text("x")
            (d / "config.json").write_text("{}")
            self.assertFalse(model_paths.is_transcribe2_dir(d))
            (d / "tokenizer.json").write_text("{}")
            self.assertTrue(model_paths.is_transcribe2_dir(d))


# ---------------------------------------------------------------------------
# 3. 假 torch + transformers 栈：验证真的按 HF 模型卡 API 调用
# ---------------------------------------------------------------------------
class FakeBatchFeature(dict):
    def to(self, *args, **kwargs):
        self["_to"] = (args, kwargs)
        return self


class FakeProcessor:
    last = None

    @classmethod
    def from_pretrained(cls, source):
        p = cls()
        p.source = source
        p.calls = []
        FakeProcessor.last = p
        return p

    def apply_transcription_request(self, audio, language=None, transcript_mode=None):
        self.calls.append(dict(n=len(audio), language=language,
                               transcript_mode=transcript_mode,
                               dtype=str(audio.dtype)))
        f = FakeBatchFeature()
        f["audio_chunk_index"] = [0]
        f["attention_mask"] = None
        return f

    def decode(self, seqs, skip_special_tokens=True, audio_chunk_index=None):
        self.calls.append(dict(decode=True, chunk_index=audio_chunk_index))
        return ["你好，世界。"]

    def align_word_timestamps(self, *a, **kw):
        return [{"chunks": [{"text": "你好", "timestamp": (0.1, 0.5)}]}]


class FakeModel:
    last = None

    def __init__(self):
        self.device = "cpu"
        self.dtype = "bfloat16"
        self.generate_kw = None
        FakeModel.last = self

    @classmethod
    def from_pretrained(cls, source):
        m = cls()
        m.source = source
        return m

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, **kw):
        self.generate_kw = kw
        return types.SimpleNamespace(sequences=[1, 2, 3], alignment_logits="logits")

    def get_alignment_logits(self, *a, **kw):
        return "logits"


def fake_torch():
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    t.inference_mode = contextlib.nullcontext
    return t


def fake_transformers(version="5.27.0"):
    m = types.ModuleType("transformers")
    m.__version__ = version
    m.AutoProcessor = FakeProcessor
    m.AutoModelForSpeechSeq2Seq = FakeModel
    return m


class BackendTests(unittest.TestCase):
    def setUp(self):
        stack = {"torch": fake_torch(), "transformers": fake_transformers()}
        self._p = mock.patch.dict(sys.modules, stack)
        self._p.start()
        self._src = mock.patch.object(t2, "resolve_transcribe2",
                                      return_value=("/fake/model", "local"))
        self._src.start()

    def tearDown(self):
        self._src.stop()
        self._p.stop()

    def test_init_uses_native_hf_classes_without_device_map(self):
        b = t2.Transcribe2ASR(device="cpu", language="zh",
                              transcript_mode="clean")
        self.assertEqual(b.name, "transcribe2")
        self.assertEqual(b.device, "cpu")
        self.assertEqual(b.language, "zh")
        self.assertEqual(b.transcript_mode, "clean")
        self.assertEqual(FakeProcessor.last.source, "/fake/model")
        self.assertEqual(FakeModel.last.source, "/fake/model")
        # 不用 device_map="auto"（那会拖进 accelerate 并拆分 4GB 模型）
        self.assertEqual(FakeModel.last.device, "cpu")

    def test_transcribe_maps_language_mode_and_16k(self):
        b = t2.Transcribe2ASR(device="cpu", language="zh",
                              transcript_mode="clean")
        a = (np.ones(16000 * 6, dtype=np.float32) * 0.1)
        self.assertEqual(b.transcribe(a, 16000), "你好，世界。")
        call = [c for c in FakeProcessor.last.calls if "language" in c][0]
        self.assertEqual(call["language"], "zh")
        self.assertEqual(call["transcript_mode"], "clean")
        self.assertEqual(call["n"], 16000 * 6)
        self.assertEqual(call["dtype"], "float32")
        self.assertIn("audio_chunk_index", FakeModel.last.generate_kw)

    def test_short_clip_gets_language_hint(self):
        b = t2.Transcribe2ASR(device="cpu", language="auto",
                              short_language="zh")
        b.transcribe(np.ones(16000, dtype=np.float32), 16000)
        call = [c for c in FakeProcessor.last.calls if "language" in c][0]
        self.assertEqual(call["language"], "zh")

    def test_long_clip_stays_auto(self):
        b = t2.Transcribe2ASR(device="cpu", language="auto",
                              short_language="zh")
        b.transcribe(np.ones(16000 * 9, dtype=np.float32), 16000)
        call = [c for c in FakeProcessor.last.calls if "language" in c][0]
        self.assertIsNone(call["language"])

    def test_empty_audio_returns_empty_without_calling_model(self):
        b = t2.Transcribe2ASR(device="cpu")
        FakeModel.last.generate_kw = None
        self.assertEqual(b.transcribe(np.zeros(0, dtype=np.float32)), "")
        self.assertIsNone(FakeModel.last.generate_kw)

    def test_transcribe_with_words_returns_chunks(self):
        b = t2.Transcribe2ASR(device="cpu", language="zh")
        text, chunks = b.transcribe_with_words(
            np.ones(16000 * 2, dtype=np.float32), 16000)
        self.assertEqual(text, "你好，世界。")
        self.assertEqual(chunks[0]["text"], "你好")
        self.assertTrue(FakeModel.last.generate_kw.get("return_alignment_logits"))

    def test_close_releases_model(self):
        b = t2.Transcribe2ASR(device="cpu")
        b.close()
        self.assertIsNone(b.model)

    def test_missing_optional_torch_raises_actionable_error(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(asr.ASRError) as cm:
                t2._require_stack()
        self.assertIn("PyTorch", str(cm.exception))

    def test_old_transformers_rejected(self):
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers("4.46.3")}):
            with self.assertRaises(asr.ASRError) as cm:
                t2._require_stack()
        self.assertIn("5.27.0", str(cm.exception))


class BuildAsrTests(unittest.TestCase):
    def test_unknown_backend_still_rejected(self):
        with self.assertRaises(asr.ASRError):
            asr.build_asr("not-a-backend")

    def test_no_fallback_raises_when_stack_missing(self):
        # 显式模拟可选栈缺失，避免依赖「本机恰好没装 torch/transformers」
        with mock.patch.object(t2, "_require_stack",
                               side_effect=asr.ASRError("模拟缺依赖")):
            with self.assertRaises(asr.ASRError):
                asr.build_asr("transcribe2")

    def test_explicit_fallback_returns_whisper_and_warns(self):
        sentinel = types.SimpleNamespace(name="whisper")
        with mock.patch.object(t2, "_require_stack",
                               side_effect=asr.ASRError("模拟缺依赖")):
            with mock.patch.object(asr, "WhisperASR", return_value=sentinel) as ctor:
                with contextlib.redirect_stderr(__import__("io").StringIO()) as err:
                    got = asr.build_asr("transcribe2", allow_fallback=True)
        self.assertIs(got, sentinel)
        self.assertTrue(ctor.called)
        self.assertIn("回退 Whisper", err.getvalue())

    def test_t2_alias_names_work(self):
        with mock.patch.object(t2, "_require_stack",
                               side_effect=asr.ASRError("模拟缺依赖")):
            for alias in ("transcribe2", "cohere-transcribe-2", "t2"):
                with self.assertRaises(asr.ASRError):
                    asr.build_asr(alias)


# ---------------------------------------------------------------------------
# 4. 入口 / GUI / 下载脚本一致性
# ---------------------------------------------------------------------------
class IntegrationTests(unittest.TestCase):
    def test_cli_default_backend_and_new_flags(self):
        a = cli.parse_args(["x.wav"])
        self.assertEqual(a.asr, "transcribe2")
        self.assertEqual(a.t2_model, "cohere-transcribe-2.0")
        b = cli.parse_args(["x.wav", "--asr", "transcribe2", "--t2-model",
                           "cohere-transcribe-2.0-nano", "--t2-transcript-mode", "clean"])
        self.assertEqual(b.t2_model, "cohere-transcribe-2.0-nano")
        self.assertEqual(b.t2_transcript_mode, "clean")

    def test_live_default_final_is_transcribe2(self):
        a = live_core.parse_args([])
        self.assertEqual(a.final, "transcribe2")
        self.assertEqual(a.t2_model, "cohere-transcribe-2.0")

    def test_build_finalizer_forwards_t2_options(self):
        a = live_core.parse_args(["--t2-model", "cohere-transcribe-2.0-nano",
                                  "--t2-transcript-mode", "clean"])
        with mock.patch.object(live_asr.offline_asr, "build_asr",
                               return_value=types.SimpleNamespace(
                                   transcribe=lambda *x: "", last_language=None)) as b:
            live_asr.build_finalizer("transcribe2", a)
        kw = b.call_args.kwargs
        self.assertEqual(kw["t2_model"], "cohere-transcribe-2.0-nano")
        self.assertEqual(kw["t2_transcript_mode"], "clean")
        self.assertTrue(kw["allow_fallback"])

    def test_gui_final_choices_and_t2_tiers(self):
        self.assertEqual(FINAL.value("Transcribe 2（推荐，需 PyTorch）"), "transcribe2")
        for tier, size, _ in T2_TIERS:
            self.assertIn(tier, T2.v2l)
            self.assertIn(size, T2.label(tier))
        self.assertEqual(T2_MODE.value("干净稿 clean（去语气词/重复）"), "clean")
        self.assertEqual(T2_SHORT_LANG.value("中文"), "zh")

    def test_advanced_fields_cover_all_t2_keys(self):
        keys = {k for k, *_ in ADVANCED_FIELDS}
        for k in ("t2_model", "t2_device", "t2_transcript_mode", "t2_short_language"):
            self.assertIn(k, keys)
            self.assertIn(k, UI_KEYS)

    def test_settings_sanitize_keeps_t2_values(self):
        defaults = {k: v for k, v in vars(live_core.parse_args([])).items()
                    if k in UI_KEYS}
        out = live_ui._sanitize({"final": "transcribe2",
                                 "t2_model": "cohere-transcribe-2.0-nano",
                                 "t2_transcript_mode": "clean"}, defaults)
        self.assertEqual(out["final"], "transcribe2")
        self.assertEqual(out["t2_model"], "cohere-transcribe-2.0-nano")
        self.assertEqual(out["t2_transcript_mode"], "clean")
        bad = live_ui._sanitize({"t2_model": "bogus",
                                "t2_transcript_mode": "bogus"}, defaults)
        self.assertEqual(bad["t2_model"], "cohere-transcribe-2.0")
        self.assertEqual(bad["t2_transcript_mode"], "verbatim")

    def test_file_transcriber_keeps_t2_options(self):
        from speakercaption.file_mode import FileTranscriber
        t = FileTranscriber("nope.wav", "out", asr="transcribe2",
                           t2_model="cohere-transcribe-2.0-nano",
                           t2_transcript_mode="clean")
        self.assertEqual(t.t2_model, "cohere-transcribe-2.0-nano")
        self.assertEqual(t.t2_transcript_mode, "clean")

    def test_download_script_has_t2_support(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dl_models", ROOT / "scripts" / "download_models.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self.assertIn("cohere-transcribe-2.0", m.TRANSCRIBE2_TIERS)
        self.assertIn("cohere-transcribe-2.0-nano", m.TRANSCRIBE2_TIERS)
        self.assertIn("model.safetensors", m.TRANSCRIBE2_ALLOW)
        self.assertIn("chat_template.jinja", m.TRANSCRIBE2_ALLOW)
        self.assertIn("alignment_tokenizer/*", m.TRANSCRIBE2_ALLOW)
        self.assertEqual(m.TRANSCRIBE2_HOME.name, "transcribe2")

    def test_optional_requirements_file_exists(self):
        p = ROOT / "requirements-transcribe2.txt"
        self.assertTrue(p.is_file())
        self.assertIn("transformers", p.read_text(encoding="utf-8"))

    def test_version_bumped(self):
        import speakercaption
        self.assertEqual(speakercaption.__version__, "2.0.0")


if __name__ == "__main__":
    unittest.main()
