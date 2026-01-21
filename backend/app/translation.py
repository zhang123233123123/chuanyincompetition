import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from . import config
from .language import detect_language


_NLLB_LANG_MAP: Dict[str, str] = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "pt": "por_Latn",
    "ar": "arb_Arab",
    "zh": "zho_Hans",
    "sw": "swh_Latn",
    "ha": "hau_Latn",
    "yo": "yor_Latn",
    "ig": "ibo_Latn",
    "am": "amh_Ethi",
    "so": "som_Latn",
    "om": "orm_Latn",
    "rw": "kin_Latn",
    "sn": "sna_Latn",
    "zu": "zul_Latn",
    "xh": "xho_Latn",
    "st": "sot_Latn",
    "tn": "tsn_Latn",
    "ts": "tso_Latn",
    "lg": "lug_Latn",
    "ak": "aka_Latn",
    "ff": "ful_Latn",
    "mg": "mlg_Latn",
    "ti": "tir_Ethi",
    "af": "afr_Latn",
}

_PROTECTED_PATTERNS = [
    re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE),
    re.compile(r"https?://\S+", re.IGNORECASE),
    re.compile(r"\b\+?[0-9][0-9\-()\s]{6,}[0-9]\b"),
    re.compile(r"\b\d{4}\b"),
]


@dataclass
class ProtectedText:
    text: str
    replacements: List[str]


class TranslationService:
    def __init__(self) -> None:
        self._translator = None
        self._spm = None

    def _load_models(self) -> None:
        if self._translator is not None and self._spm is not None:
            return
        try:
            import ctranslate2
            import sentencepiece as spm
        except Exception as exc:
            raise RuntimeError("ctranslate2 and sentencepiece are required") from exc

        if not config.NLLB_MODEL_DIR:
            raise RuntimeError("NLLB_MODEL_DIR is not set")
        if not config.NLLB_SPM_MODEL_PATH:
            raise RuntimeError("NLLB_SPM_MODEL_PATH is not set")

        self._translator = ctranslate2.Translator(config.NLLB_MODEL_DIR, device="cpu")
        self._spm = spm.SentencePieceProcessor(model_file=config.NLLB_SPM_MODEL_PATH)

    def _to_nllb_code(self, lang: str) -> str:
        if not lang:
            return "eng_Latn"
        lang = lang.strip()
        if "_" in lang and len(lang.split("_")) == 2:
            return lang
        if lang in _NLLB_LANG_MAP:
            return _NLLB_LANG_MAP[lang]
        raise RuntimeError(f"Unsupported language code: {lang}")

    def _protect(self, text: str) -> ProtectedText:
        replacements: List[str] = []

        def _replace(match: re.Match) -> str:
            replacements.append(match.group(0))
            return f"__PROTECTED_{len(replacements) - 1}__"

        protected = text
        for pattern in _PROTECTED_PATTERNS:
            protected = pattern.sub(_replace, protected)

        return ProtectedText(text=protected, replacements=replacements)

    def _restore(self, text: str, replacements: List[str]) -> str:
        restored = text
        for idx, original in enumerate(replacements):
            restored = restored.replace(f"__PROTECTED_{idx}__", original)
        return restored

    def translate(self, text: str, source_lang: str | None, target_lang: str) -> Tuple[str, str]:
        if not text.strip():
            return text, source_lang or "en"

        detected_lang = source_lang
        if not detected_lang or detected_lang == "auto":
            detected_lang, _ = detect_language(text)

        src_code = self._to_nllb_code(detected_lang)
        tgt_code = self._to_nllb_code(target_lang)

        if src_code == tgt_code:
            return text, detected_lang

        self._load_models()
        protected = self._protect(text)
        tokens = [src_code] + self._spm.encode(protected.text, out_type=str)

        results = self._translator.translate_batch(
            [tokens],
            target_prefix=[[tgt_code]],
        )

        output_tokens = results[0].hypotheses[0]
        if output_tokens and output_tokens[0] == tgt_code:
            output_tokens = output_tokens[1:]

        translated = self._spm.decode(output_tokens)
        translated = self._restore(translated, protected.replacements)
        return translated, detected_lang
