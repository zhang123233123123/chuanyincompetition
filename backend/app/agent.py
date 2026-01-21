import uuid
from typing import List, Tuple

from pydantic import ValidationError

from .language import detect_language
from .llama_client import LlamaClientError, parse_resume_deepseek, parse_resume_with_fallback
from .schemas import ResumeData
from .translation import TranslationService


class ResumeAgentError(RuntimeError):
    pass


def _ensure_ids(data: ResumeData) -> None:
    for item in data.experience:
        if not item.id:
            item.id = str(uuid.uuid4())
    for item in data.education:
        if not item.id:
            item.id = str(uuid.uuid4())


def _safe_translate(text: str, target_lang: str, translator: TranslationService) -> str:
    if not text or not text.strip():
        return text
    translated, _ = translator.translate(text, "en", target_lang)
    return translated


def _translate_resume_fields(data: ResumeData, target_lang: str, translator: TranslationService) -> None:
    data.profile.summary = _safe_translate(data.profile.summary, target_lang, translator)
    data.profile.location = _safe_translate(data.profile.location, target_lang, translator)

    for exp in data.experience:
        exp.role = _safe_translate(exp.role, target_lang, translator)
        exp.description = _safe_translate(exp.description, target_lang, translator)
        exp.location = _safe_translate(exp.location or "", target_lang, translator) or None
        exp.highlights = [_safe_translate(h, target_lang, translator) for h in exp.highlights]

    for edu in data.education:
        edu.degree = _safe_translate(edu.degree, target_lang, translator)


class ResumeAgent:
    def __init__(self) -> None:
        self._translator = TranslationService()

    def translate(self, text: str, source_lang: str | None, target_lang: str) -> Tuple[str, str]:
        try:
            return self._translator.translate(text, source_lang, target_lang)
        except RuntimeError as exc:
            raise ResumeAgentError(str(exc)) from exc

    def parse(self, text: str, source_lang: str | None, target_lang: str | None) -> Tuple[ResumeData, str, str, List[str]]:
        warnings: List[str] = []
        if not text.strip():
            raise ResumeAgentError("text is required")

        detected_lang = source_lang
        if not detected_lang or detected_lang == "auto":
            detected_lang, score = detect_language(text)
            if score < 0.5:
                warnings.append("low_confidence_language_detection")

        final_target = target_lang or detected_lang or "en"

        english_text = text
        if detected_lang != "en":
            try:
                english_text, _ = self._translator.translate(text, detected_lang, "en")
            except RuntimeError as exc:
                raise ResumeAgentError(str(exc)) from exc

        try:
            raw_data = parse_resume_with_fallback(english_text)
        except LlamaClientError as exc:
            raise ResumeAgentError(str(exc)) from exc

        try:
            data = ResumeData.model_validate(raw_data)
        except ValidationError:
            try:
                raw_data = parse_resume_deepseek(english_text)
                data = ResumeData.model_validate(raw_data)
            except LlamaClientError as exc:
                raise ResumeAgentError(str(exc)) from exc
            except ValidationError as exc:
                raise ResumeAgentError("Invalid JSON schema from parser") from exc

        _ensure_ids(data)

        if final_target != "en":
            _translate_resume_fields(data, final_target, self._translator)

        data.language = final_target

        return data, detected_lang or "en", final_target, warnings
