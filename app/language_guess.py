"""Cheap DE/EN/JA guess from script and a few function words.

This is not a language-identification model. Short, mixed, or unusual text can be wrong.
"""
import re

HIRAGANA = re.compile(r'[\u3040-\u309f]')
KATAKANA = re.compile(r'[\u30a0-\u30ff]')
CJK = re.compile(r'[\u4e00-\u9fff]')
UMLAUT = re.compile(r'[äöüÄÖÜß]')
WORD = re.compile(r"[A-Za-zÄÖÜäöüß']+")

GERMAN = {
    'der', 'die', 'das', 'und', 'nicht', 'ein', 'eine', 'einer', 'einem', 'einen',
    'ist', 'im', 'den', 'von', 'mit', 'auf', 'für', 'sich', 'dem', 'des', 'als',
    'auch', 'nach', 'wird', 'sind', 'oder', 'bei', 'aus', 'zum', 'zur',
}
ENGLISH = {
    'the', 'and', 'of', 'to', 'in', 'a', 'for', 'on', 'with', 'that', 'is', 'was',
    'are', 'from', 'as', 'by', 'at', 'an', 'be', 'this', 'it', 'or', 'its', 'has',
    'have', 'will', 'been', 'but', 'not',
}


def guess_language(text):
    if not text or not text.strip():
        return {'code': 'und', 'method': 'script-and-function-words'}
    if HIRAGANA.search(text) or KATAKANA.search(text):
        return {'code': 'ja', 'method': 'script-and-function-words'}
    cjk = len(CJK.findall(text))
    letters = len(re.findall(r'[A-Za-zÄÖÜäöüß]', text))
    if cjk >= 8 and cjk > letters:
        return {'code': 'ja', 'method': 'script-and-function-words'}
    words = WORD.findall(text.lower())
    if len(words) < 3 and cjk < 4:
        return {'code': 'und', 'method': 'script-and-function-words'}
    german = sum(word in GERMAN for word in words)
    english = sum(word in ENGLISH for word in words)
    if UMLAUT.search(text) and german >= english:
        return {'code': 'de', 'method': 'script-and-function-words'}
    if german > english and german >= 1:
        return {'code': 'de', 'method': 'script-and-function-words'}
    if english > german and english >= 1:
        return {'code': 'en', 'method': 'script-and-function-words'}
    if UMLAUT.search(text):
        return {'code': 'de', 'method': 'script-and-function-words'}
    if words:
        return {'code': 'en', 'method': 'script-and-function-words'}
    return {'code': 'und', 'method': 'script-and-function-words'}
