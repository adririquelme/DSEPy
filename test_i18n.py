import ast
import json
import string
from pathlib import Path

import pytest

from gui_translations import _TranslationMixin
from i18n import I18nManager, READY_LANGUAGES

ROOT = Path(__file__).resolve().parent
PROJECTIONS = {
    "projection.equal_angle": "Equal-angle",
    "projection.equal_area": "Equal-area",
    "projection.equal_proportion": "Equal-proportion",
}


def _messages(code):
    path = ROOT / "locales" / (code + ".json")
    return json.loads(path.read_text(encoding="utf-8"))["messages"]


def _fields(text):
    return {name for _, name, _, _ in string.Formatter().parse(text)
            if name is not None}


def _keys_used_in_code():
    """Literal keys passed to tr(), tx(), _tr() and add_tooltip()."""
    keys = set()
    for path in ROOT.glob("*.py"):
        if path.name.startswith("test_"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            position = {"tr": 0, "tx": 0, "_tr": 0, "add_tooltip": 1}.get(name)
            if position is None or len(node.args) <= position:
                continue
            argument = node.args[position]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                keys.add(argument.value)
    return keys


class App(_TranslationMixin):
    def __init__(self, language):
        self.i18n = I18nManager(str(ROOT))
        self.i18n.set_language(language)


@pytest.mark.parametrize("code", ("en", "es"))
def test_every_key_used_in_code_exists(code):
    assert sorted(_keys_used_in_code() - set(_messages(code))) == []


@pytest.mark.parametrize(
    "code", sorted(path.stem for path in (ROOT / "locales").glob("*.json")))
def test_placeholders_match_english(code):
    english, messages = _messages("en"), _messages(code)
    wrong = [key for key in english
             if key in messages and _fields(messages[key]) != _fields(english[key])]
    assert wrong == []


def test_option_is_recognised_after_changing_language():
    codes = sorted(I18nManager(str(ROOT)).catalogs)
    for old in codes:
        labels = _messages(old)
        for new in ("en", "es", "de"):
            app = App(new)
            for key, internal in PROJECTIONS.items():
                if key in labels:
                    assert app._canonical_choice(
                        labels[key], PROJECTIONS, "Equal-angle") == internal


def test_unknown_option_uses_the_default():
    assert App("es")._canonical_choice("?", PROJECTIONS, "Equal-angle") == "Equal-angle"


@pytest.mark.parametrize("language", ("en", "es", "de", "fr"))
def test_cancellation_is_recognised_in_any_language(language):
    app = App(language)
    assert app._is_cancel_message(app.tr("cancel.user"))
    assert not app._is_cancel_message(app.tr("error.ds_field_missing"))
    assert not app._is_cancel_message(None)


def test_only_finished_languages_are_offered():
    i18n = I18nManager(str(ROOT))
    assert [code for code, _ in i18n.language_names()] == sorted(READY_LANGUAGES)
    assert i18n.set_language("nl") == "en"


@pytest.mark.parametrize("code", READY_LANGUAGES)
def test_offered_languages_have_every_key(code):
    assert sorted(set(_messages("en")) - set(_messages(code))) == []
