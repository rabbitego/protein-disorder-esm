import tempfile
import unittest
from pathlib import Path

from src.data.loaders import load_protein_data


class TestDataPipeline(unittest.TestCase):
    def test_load_protein_data_reads_fasta_and_sidecar_labels(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fasta_path = root / "demo_protein.fasta"
            label_path = root / "demo_protein.labels"

            fasta_path.write_text(
                ">demo_protein\nMKTSDQER\n",
                encoding="utf-8",
            )
            label_path.write_text("1 0 1 1 0 1 1 0\n", encoding="utf-8")

            sequences, labels = load_protein_data(root)

            self.assertEqual(len(sequences), 1)
            self.assertEqual(sequences[0], "MKTSDQER")
            self.assertEqual(labels[0], [1, 0, 1, 1, 0, 1, 1, 0])

    def test_load_protein_data_reads_csv_records(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "proteins.csv"
            csv_path.write_text(
                "sequence,label\nMKTSDQER,1 0 1 1 0 1 1 0\n",
                encoding="utf-8",
            )

            sequences, labels = load_protein_data(root)

            self.assertEqual(len(sequences), 1)
            self.assertEqual(sequences[0], "MKTSDQER")
            self.assertEqual(labels[0], [1, 0, 1, 1, 0, 1, 1, 0])

    def test_load_protein_data_reads_id_sequence_label_csv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "proteins.csv"
            csv_path.write_text(
                "id,sequence,label\nP0001,MKTSDQER,1 0 1 1 0 1 1 0\n",
                encoding="utf-8",
            )

            sequences, labels = load_protein_data(root)

            self.assertEqual(len(sequences), 1)
            self.assertEqual(sequences[0], "MKTSDQER")
            self.assertEqual(labels[0], [1, 0, 1, 1, 0, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
