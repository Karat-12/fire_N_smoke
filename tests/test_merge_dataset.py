import logging
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import merge_dataset  # noqa: E402


class MergeDatasetTests(unittest.TestCase):
    def test_copy_split_copies_label_without_matching_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_split_dir = root / "source" / "train"
            (source_split_dir / "images").mkdir(parents=True, exist_ok=True)
            (source_split_dir / "labels").mkdir(parents=True, exist_ok=True)
            label_path = source_split_dir / "labels" / "ghost.txt"
            label_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            merged_root = root / "merged"
            copied_images, copied_labels, renamed_files, negative_samples, issues = merge_dataset.copy_split(
                source_split_dir=source_split_dir,
                split_name="train",
                merged_root=merged_root,
                dataset_name="demo",
                class_mapping={0: 0, 1: 1},
                logger=logging.getLogger("test"),
            )

            self.assertEqual(copied_images, 0)
            self.assertEqual(copied_labels, 1)
            self.assertEqual(renamed_files, 0)
            self.assertEqual(negative_samples, 0)
            self.assertFalse(issues)
            self.assertTrue((merged_root / "train" / "labels" / "ghost.txt").exists())


if __name__ == "__main__":
    unittest.main()
