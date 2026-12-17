import config
from ingest import parse_chunks, read_data_file, title_of


def test_saved_faq_utf8_bom_is_not_part_of_first_question(tmp_path, monkeypatch):
    source = tmp_path / "faq.txt"
    source.write_text("Q: First question\nA: First answer", encoding="utf-8-sig")
    monkeypatch.setattr(config, "DATA_FILE", source)
    assert title_of(parse_chunks(read_data_file())[0]) == "First question"
