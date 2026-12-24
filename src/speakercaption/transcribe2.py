# -*- coding: utf-8 -*-
"""Cohere Transcribe 2 backend (offline / sentence-final ASR).

Why this is a *separate* backend rather than a replacement for the whole
pipeline
--------------------------------------------------------------------------
Cohere Transcribe 2 (``cohere-transcribe-2.0``, 2B) and Transcribe 2 Nano
(450M) are open-weight ASR models under Apache 2.0, natively supported by
Hugging Face Transformers >= 5.27.0 (Python 3.11+). They support 14
languages, automatic language detection, verbatim/clean transcript modes,
and word-level timestamps from the same encoder pass.

The model card is explicit about two limits that shape this integration:

* **No native streaming** -- it transcribes offline audio, not token by token.
  SpeakerCaption's "边听边出字" layer therefore keeps using the streaming
  sherpa-onnx Paraformer; Transcribe 2 takes over the *sentence finalizer*
  and the offline CLI, which are both offline segment transcription anyway.
* **No speaker diarization / no custom vocabulary** -- diarization stays in
  ``diarize.py`` (pyannote segmentation + CAM++), and the Confucius hot-word
  backend stays available as its own ``--asr`` choice.

Short clips (< 4 s) degrade automatic language detection. The model card
recommends explicitly passing ``language`` for those, or merging VAD segments
shorter than 4 s. ``--language zh``/``en`` does the former; this module also
exposes ``short_language`` so a UI can supply a hint without forcing the
language on long, possibly code-switched speech.

Weights are never bundled. Resolution order is the same idea as Whisper's:
explicit local path > ``models/transcribe2/<tier>/`` inside the project >
Hugging Face Hub (cached or downloaded on first use).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .asr import ASRError
from .audio import _resample
from .model_paths import resolve_transcribe2, TRANSCRIBE2_HOME

# Minimum Transformers release with native CohereTranscribe support.
MIN_TRANSFORMERS = (5, 27, 0)

DEFAULT_TIER = "cohere-transcribe-2.0"

# tier -> (HF repo id, approx model.safetensors size in bytes)
TIERS = {
    "cohere-transcribe-2.0": ("CohereLabs/cohere-transcribe-2.0", 4_294_823_566),
    "cohere-transcribe-2.0-nano": ("CohereLabs/cohere-transcribe-2.0-nano", 912_147_414),
}

# 14 languages trained on. Anything outside this set is passed through as-is
# and will be rejected by the processor -- better than silently ignoring it.
LANGUAGES = frozenset({
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl",
    "pl", "pt", "vi", "zh",
})

TRANSCRIPT_MODES = ("verbatim", "clean")

# Below this duration, auto language detection is measurably worse (+0.90 pp
# WER for the 2B model on Common Voice clips under 3 s, per the model card).
AUTO_LANG_MIN_SEC = 4.0


def tier_size(name: str) -> str:
    """Human-readable weight size for a tier, used by GUI / download hints."""
    from .model_paths import human
    tier = TIERS.get(name)
    return human(tier[1]) if tier else "?"


def _version_tuple(text: str):
    out = []
    for part in str(text).split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    while len(out) < 3:
        out.append(0)
    return tuple(out)


def _require_stack():
    """Import the optional stack lazily, with an actionable error message."""
    try:
        import torch
    except ImportError as e:
        raise ASRError(
            "Transcribe 2 需要 PyTorch。安装：pip install -r requirements-transcribe2.txt\n"
            "（Windows GPU 用户注意：pip 默认装 CPU 版 torch，需从 PyTorch CUDA 索引安装）"
        ) from e
    try:
        import transformers
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as e:
        raise ASRError(
            "Transcribe 2 需要 transformers>=5.27.0（原生支持，无需 trust_remote_code）。\n"
            "安装：pip install -r requirements-transcribe2.txt"
        ) from e
    if _version_tuple(transformers.__version__) < MIN_TRANSFORMERS:
        raise ASRError(
            "transformers %s 太旧：Cohere Transcribe 2 从 5.27.0 起原生支持。\n"
            "升级：pip install -U \"transformers[torch,audio]>=5.27.0\""
            % transformers.__version__)
    return torch, AutoProcessor, AutoModelForSpeechSeq2Seq


def _normalize_language(language, short_language=None, seconds=0.0):
    """Map SpeakerCaption's --language to the processor's language argument.

    ``auto``/empty -> ``None`` (model detects the language but does not return
    a label). Short clips can use an explicit hint without forcing every
    longer, possibly code-switched segment into that language.
    """
    lang = str(language or "").strip().lower()
    if lang in ("", "auto", "none", "null"):
        lang = None
    if lang is None and seconds < AUTO_LANG_MIN_SEC:
        hint = str(short_language or "").strip().lower()
        if hint in ("", "auto", "none", "null"):
            hint = None
        return hint
    return lang


def _to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=-1)
    if sample_rate != 16000:
        a = _resample(a, int(sample_rate), 16000)
    return np.ascontiguousarray(a, dtype=np.float32)


class Transcribe2ASR:
    """Offline segment ASR backed by Cohere Transcribe 2 (or Nano).

    Implements the same ``transcribe(audio, sample_rate) -> str`` contract as
    ``WhisperASR`` / ``ConfuciusASR``, so ``build_asr()`` and the offline /
    finalizer pipelines need no special casing.
    """

    name = "transcribe2"

    def __init__(self, model=DEFAULT_TIER, device="auto", language=None,
                 transcript_mode="verbatim", download_root=None,
                 short_language=None, endpoint=None):
        torch, AutoProcessor, AutoModelForSpeechSeq2Seq = _require_stack()

        source, origin = resolve_transcribe2(model, download_root)
        if source is None:
            raise ASRError(
                "找不到 Transcribe 2 模型：%s\n"
                "  · 若填的是路径，请确认目录里有 model.safetensors / config.json / "
                "processor_config.json / chat_template.jinja\n"
                "  · 或运行：python scripts/download_models.py --with-transcribe2" % model)
        repo = TIERS.get(str(model).strip(), (source, 0))[0]
        if origin == "local":
            print("[asr] transcribe2 模型（本地目录）: %s" % source)
        else:
            print("[asr] transcribe2 模型: %s（约 %s，首次使用由 HF Hub 缓存/下载）"
                  % (source, tier_size(str(model).strip())))
            print("[asr] 国内网络可设 HF_ENDPOINT=https://hf-mirror.com；"
                  "或先运行 python scripts/download_models.py --with-transcribe2 %s"
                  % str(model).strip())
        if endpoint:
            os.environ.setdefault("HF_ENDPOINT", endpoint)

        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device in ("auto", "", None) else str(device)
        try:
            self.processor = AutoProcessor.from_pretrained(source)
            # No device_map="auto": that needs accelerate and splits a 4 GB
            # model across devices. A plain .to() is enough on a 24 GB card.
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(source)
            self.model = self.model.to(self.device).eval()
        except Exception as e:
            msg = str(e)
            if "LocalEntryNotFoundError" in msg or "not found in the local cache" in msg \
                    or "offline" in msg.lower() or "Connection" in msg:
                raise ASRError(
                    "Transcribe 2 权重 %s 拿不到：%s\n"
                    "  解决办法：\n"
                    "   1) python scripts/download_models.py --with-transcribe2 %s\n"
                    "   2) 国内网络设 HF_ENDPOINT=https://hf-mirror.com\n"
                    "   3) 显存不够改用 Nano：--t2-model cohere-transcribe-2.0-nano"
                    % (source, type(e).__name__, str(model).strip())) from e
            raise ASRError("Transcribe 2 加载失败 (%s): %s" % (type(e).__name__, e)) from e

        self.language = _normalize_language(language, short_language, 999.0)
        self.short_language = short_language
        self.transcript_mode = transcript_mode if transcript_mode in TRANSCRIPT_MODES else "verbatim"
        self.model_name = source
        self.repo_id = repo
        self.torch = torch
        # The model does not return a language label in auto mode; keep the
        # explicit one so Finalizer.detected_language stays meaningful.
        self.last_language = self.language
        print("[asr] transcribe2 model=%s device=%s language=%s mode=%s"
              % (source, self.device, self.language or "auto", self.transcript_mode))

    def _inputs(self, audio: np.ndarray, sample_rate: int):
        a = _to_mono_16k(audio, sample_rate)
        seconds = len(a) / 16000.0
        lang = _normalize_language(self.language, self.short_language, seconds)
        return self.processor.apply_transcription_request(
            a, language=lang, transcript_mode=self.transcript_mode)

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio is None or np.size(audio) == 0:
            return ""
        inputs = self._inputs(audio, sample_rate)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs)
        seqs = getattr(outputs, "sequences", outputs)
        texts = self.processor.decode(
            seqs, skip_special_tokens=True,
            audio_chunk_index=inputs.get("audio_chunk_index"))
        if isinstance(texts, (list, tuple)):
            return str(texts[0] if texts else "").strip()
        return str(texts).strip()

    def transcribe_with_words(self, audio: np.ndarray, sample_rate: int = 16000):
        """Optional word-level timestamps (10 ms resolution, greedy only).

        Not used by the current caption pipeline (which uses segment-level
        timestamps), but kept here so SRT/VTT work can adopt it without
        another backend rewrite.
        """
        if audio is None or np.size(audio) == 0:
            return "", []
        inputs = self._inputs(audio, sample_rate)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, return_alignment_logits=True)
        seqs = getattr(outputs, "sequences", outputs)
        texts = self.processor.decode(seqs, skip_special_tokens=True)
        text = str(texts[0] if isinstance(texts, (list, tuple)) else texts).strip()
        lang = _normalize_language(self.language, self.short_language,
                                   len(audio) / float(sample_rate))
        try:
            stamps = self.processor.align_word_timestamps(
                texts, outputs.alignment_logits, inputs["attention_mask"],
                language=lang, audio_chunk_index=inputs.get("audio_chunk_index"))
            chunks = (stamps[0].get("chunks", []) if isinstance(stamps, (list, tuple))
                      else stamps.get("chunks", []))
        except Exception:                                   # noqa: BLE001
            chunks = []
        return text, chunks

    def close(self):
        try:
            del self.model
        except AttributeError:
            pass
        self.model = None
        try:
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
        except Exception:                                   # noqa: BLE001
            pass
