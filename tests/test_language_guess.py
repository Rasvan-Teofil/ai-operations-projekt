import pytest

from app.language_guess import guess_language
from app.prototype_sentiment import probabilities_from_similarity


def test_script_and_function_words_cover_the_three_project_languages():
    assert guess_language('Das Unternehmen meldet einen Gewinneinbruch und kündigt Entlassungen an.')['code'] == 'de'
    assert guess_language('The company will publish its annual report on Tuesday.')['code'] == 'en'
    assert guess_language('強い地震で多数の住宅が倒壊し、住民が負傷した。')['code'] == 'ja'
    assert guess_language('OK')['code'] == 'und'
    assert guess_language('   ')['code'] == 'und'
    assert guess_language('Die Lage bleibt für die Beschäftigten unklar.')['code'] == 'de'


def test_guess_does_not_claim_to_be_a_language_model():
    assert guess_language('The report is due.')['method'] == 'script-and-function-words'


def test_prototype_scores_are_a_distribution_and_follow_the_closest_class():
    scores = probabilities_from_similarity([0.1, 0.2, 0.6])
    assert sum(scores) == pytest.approx(1)
    assert all(0 <= value <= 1 for value in scores)
    assert scores.index(max(scores)) == 2
