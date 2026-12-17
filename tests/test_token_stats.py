from text_processing import token_kind, token_stats


def test_empty_placeholders_do_not_inflate_token_totals():
    assert token_kind("") == "symbol"
    assert token_stats(["", "42", "हिंदी", "!"]) == {
        "word": 1, "number": 1, "symbol": 1,
    }
