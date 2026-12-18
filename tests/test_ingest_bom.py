import config
from ingest import parse_chunks, read_data_file, title_of


def test_saved_faq_utf8_bom_is_not_part_of_first_question(tmp_path, monkeypatch):
    source = tmp_path / "faq.txt"
    source.write_text("Q: First question\nA: First answer", encoding="utf-8-sig")
    monkeypatch.setattr(config, "DATA_FILE", source)
    assert title_of(parse_chunks(read_data_file())[0]) == "First question"


def test_saved_corpus_byte_limit_includes_bom(tmp_path, monkeypatch):
    import codecs

    import pytest

    from ingest import MAX_FILE_BYTES

    source = tmp_path / "faq.txt"
    monkeypatch.setattr(config, "DATA_FILE", source)
    payload = b"x" * (MAX_FILE_BYTES - len(codecs.BOM_UTF8))
    source.write_bytes(codecs.BOM_UTF8 + payload)
    assert len(read_data_file()) == len(payload)
    source.write_bytes(codecs.BOM_UTF8 + payload + b"x")
    with pytest.raises(ValueError, match="File is larger"):
        read_data_file()
