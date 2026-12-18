from unittest.mock import patch

import pytest

import config
from ingest import save_data_file


def test_failed_faq_replace_preserves_old_content_and_cleans_tempfile(tmp_path):
    corpus = tmp_path / "faq.txt"
    corpus.write_text("old FAQ", encoding="utf-8")
    neighbor = corpus.with_suffix(".tmp")
    neighbor.write_text("unrelated file", encoding="utf-8")

    with patch.object(config, "DATA_FILE", corpus):
        with patch("ingest.os.replace", side_effect=OSError("replacement unavailable")):
            with pytest.raises(OSError, match="replacement unavailable"):
                save_data_file("new FAQ")
        assert corpus.read_text(encoding="utf-8") == "old FAQ"
        assert neighbor.read_text(encoding="utf-8") == "unrelated file"
        assert set(tmp_path.iterdir()) == {corpus, neighbor}

        save_data_file("नई जानकारी")
        assert corpus.read_text(encoding="utf-8") == "नई जानकारी"
        assert set(tmp_path.iterdir()) == {corpus, neighbor}
