"""Bilingual Localization System for Causal Graph RAG.

Parses standard .NET XML RESX (.resx) resource files to provide structured,
key-based localization with automatic fallback (Russian <-> English default).
Supports variable interpolation, dictionary bundle exports for client-side JavaScript,
and plug-and-play integration with FastAPI and Context Traces.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET


class LocalizationManager:
    """Manages multi-lingual string resources loaded from .resx XML files."""

    def __init__(self, resource_dir: Optional[Path | str] = None, default_lang: str = "en") -> None:
        if resource_dir is None:
            # Default to <project_root>/localization
            self.resource_dir = Path(__file__).resolve().parent.parent / "localization"
        else:
            self.resource_dir = Path(resource_dir)

        self.default_lang = default_lang.lower().split("-")[0]
        self._resources: Dict[str, Dict[str, str]] = {}
        self.reload()

    def reload(self) -> None:
        """Scan resource_dir and parse all available .resx files."""
        self._resources.clear()

        if not self.resource_dir.is_dir():
            return

        for filepath in self.resource_dir.glob("*.resx"):
            lang = self._extract_lang_from_filename(filepath.name)
            strings = self._parse_resx_file(filepath)
            if lang not in self._resources:
                self._resources[lang] = {}
            self._resources[lang].update(strings)

    def _extract_lang_from_filename(self, filename: str) -> str:
        """Infer language tag from resx file name (e.g. AppResources.resx -> 'en', AppResources.ru.resx -> 'ru')."""
        stem = Path(filename).stem  # e.g., "AppResources" or "AppResources.ru"
        parts = stem.split(".")
        if len(parts) > 1:
            return parts[-1].lower()
        return self.default_lang

    def _parse_resx_file(self, filepath: Path) -> Dict[str, str]:
        """Extract name-value string pairs from standard RESX XML structure."""
        entries: Dict[str, str] = {}
        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
            for data_elem in root.findall("data"):
                name = data_elem.get("name")
                if not name:
                    continue
                value_elem = data_elem.find("value")
                if value_elem is not None and value_elem.text is not None:
                    entries[name] = value_elem.text
                else:
                    entries[name] = ""
        except Exception as e:
            # Gracefully handle file read errors
            print(f"[LocalizationManager] Warning: Failed to parse {filepath}: {e}")
        return entries

    def normalize_lang(self, lang: Optional[str]) -> str:
        """Normalize language tag (e.g. 'ru-RU' -> 'ru', 'EN' -> 'en')."""
        if not lang:
            return self.default_lang
        code = lang.strip().lower().replace("_", "-").split("-")[0]
        return code if code in self._resources else self.default_lang

    def t(self, key: str, lang: Optional[str] = None, default: Optional[str] = None, **kwargs: Any) -> str:
        """Translate a key with fallback and optional kwargs interpolation.

        Parameters
        ----------
        key : str
            Resource key (e.g., 'APP_TITLE', 'BADGE_GOLDEN').
        lang : str, optional
            Target language code ('en' or 'ru'). Defaults to self.default_lang ('en').
        default : str, optional
            Fallback string if key is not found in either target or default language.
        **kwargs : Any
            Named parameters to interpolate into formatting placeholders (e.g., {count}).
        """
        target_lang = self.normalize_lang(lang)

        # 1. Try target language
        val = self._resources.get(target_lang, {}).get(key)

        # 2. Fall back to default language ('en')
        if val is None and target_lang != self.default_lang:
            val = self._resources.get(self.default_lang, {}).get(key)

        # 3. Fall back to supplied default or key name
        if val is None:
            val = default if default is not None else key

        # 4. Interpolate kwargs if provided
        if kwargs:
            try:
                val = val.format(**kwargs)
            except Exception:
                # If format fails (e.g. KaTeX / math curly braces), return raw string
                pass

        return val

    def get_bundle(self, lang: Optional[str] = None) -> Dict[str, str]:
        """Return the complete merged dictionary of keys for the requested language.

        Keys missing in target language are seamlessly populated from default language.
        """
        target_lang = self.normalize_lang(lang)
        bundle = dict(self._resources.get(self.default_lang, {}))
        if target_lang != self.default_lang:
            bundle.update(self._resources.get(target_lang, {}))
        return bundle

    def available_languages(self) -> List[str]:
        """List all loaded language codes."""
        return sorted(list(self._resources.keys()))

    def has_key(self, key: str, lang: Optional[str] = None) -> bool:
        """Check if a key exists in target or default language."""
        target_lang = self.normalize_lang(lang)
        if key in self._resources.get(target_lang, {}):
            return True
        return key in self._resources.get(self.default_lang, {})


# Global singleton instance for easy import across modules
i18n = LocalizationManager()


def t(key: str, lang: Optional[str] = None, default: Optional[str] = None, **kwargs: Any) -> str:
    """Convenience functional wrapper for i18n.t."""
    return i18n.t(key, lang=lang, default=default, **kwargs)


def get_bundle(lang: Optional[str] = None) -> Dict[str, str]:
    """Convenience functional wrapper for i18n.get_bundle."""
    return i18n.get_bundle(lang=lang)
