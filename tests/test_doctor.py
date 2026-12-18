from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import config
from doctor import check_files


class DoctorCorpusTest(TestCase):
    def test_checks_custom_corpus_not_bundled_example(self):
        with TemporaryDirectory() as directory:
            corpus = Path(directory) / "company-notes.txt"
            corpus.write_text("Setup\nFollow the installation guide.\n", encoding="utf-8")
            with patch.object(config, "DATA_FILE", corpus):
                self.assertTrue(all(check_files()))
                corpus.unlink()
                self.assertFalse(all(check_files()))

    def test_environment_defaults_do_not_require_dotenv_file(self):
        exists = Path.exists

        def exists_without_dotenv(path):
            return False if path.name == ".env" else exists(path)

        with patch.object(Path, "exists", exists_without_dotenv):
            self.assertTrue(all(check_files()))

    def test_corpus_validation_matches_ingest_for_bom_and_unusable_text(self):
        from ingest import MAX_FILE_BYTES

        with TemporaryDirectory() as directory:
            corpus = Path(directory) / "faq.txt"
            with patch.object(config, "DATA_FILE", corpus):
                for text, usable in (("Q: A real question", True), ("🧪", False), ("", False)):
                    with self.subTest(text=text):
                        corpus.write_text(text, encoding="utf-8-sig")
                        self.assertEqual(all(check_files()), usable)
                corpus.write_bytes(b"X" * (MAX_FILE_BYTES + 1))
                self.assertFalse(all(check_files()))
