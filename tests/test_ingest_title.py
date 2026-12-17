from ingest import title_of


def test_empty_question_prefix_has_a_useful_display_title():
    assert title_of("Q: \nA: Content") == "Untitled FAQ"
    assert title_of("q: Support hours\nA: Weekdays") == "Support hours"
