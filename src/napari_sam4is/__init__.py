import importlib as _importlib
import os as _os

# --- CJK font patch ---
# vispy draws text with OpenSans, which has no CJK glyphs, so Japanese class
# names on the Shapes layer come out broken. We register the bundled
# NotoSansJP font with vispy and use it for U+3000 and above. Recent napari
# (seen in 0.10) draws text through Qt instead, where this has no effect, but
# napari 0.7, the newest release for Python 3.10, still needs it.
_FONTS_DIR = _os.path.join(_os.path.dirname(__file__), "fonts")
_NOTO_FACE = "NotoSansJP"  # vispy looks for "NotoSansJP-Regular.ttf"


def _patch_vispy_cjk_font():
    """Make vispy draw CJK characters with the bundled NotoSansJP."""
    try:
        from vispy.util.fonts import register_vispy_font

        register_vispy_font(_FONTS_DIR, _NOTO_FACE, False, False)

        text_module = _importlib.import_module("vispy.visuals.text.text")
        load_glyph = text_module._load_glyph

        def _cjk_load_glyph(f, char, glyphs_dict):
            if ord(char) >= 0x3000:
                f = dict(f, face=_NOTO_FACE, bold=False, italic=False)
            load_glyph(f, char, glyphs_dict)

        text_module._load_glyph = _cjk_load_glyph
    except (ImportError, AttributeError, TypeError) as e:
        import warnings

        warnings.warn(
            f"napari-SAM4IS: CJK font patch failed ({e}). "
            "Japanese class names may not display correctly on layers.",
            stacklevel=2,
        )


_patch_vispy_cjk_font()

__all__ = ("SAMWidget",)


def __getattr__(name):
    if name == "SAMWidget":
        from ._widget import SAMWidget

        globals()["SAMWidget"] = SAMWidget
        return SAMWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
