from scripts.benchmark_ocr import text_metrics


def test_text_metrics_exact_match_ignores_case_and_whitespace():
    result = text_metrics("FINAL SCORE\nEarl 2 - 1 Rival", "final score  Earl 2 - 1 Rival")
    assert result["cer"] == 0.0
    assert result["wer"] == 0.0
    assert result["exact_match"] == 1


def test_text_metrics_detects_character_and_word_errors():
    result = text_metrics("Earl 2 - 1 Rival", "Earl 2 - 0 Rival")
    assert result["cer"] > 0
    assert result["wer"] > 0
    assert result["exact_match"] == 0
