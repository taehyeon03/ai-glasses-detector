import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.evaluation.compare_video_models import verify_resume


class ResumeTests(unittest.TestCase):
    def test_changed_threshold_is_rejected_before_source_is_checked(self):
        with tempfile.TemporaryDirectory() as path:
            before=dict(git_commit='old',threshold=.5)
            with self.assertRaises(ValueError):
                verify_resume(Path(path),before,dict(git_commit='new',threshold=.4))

    def test_changed_inference_code_is_not_treated_as_the_same_experiment(self):
        with tempfile.TemporaryDirectory() as path:
            before=dict(git_commit='old',threshold=.5)
            with patch('subprocess.check_output',return_value=b'changed source'):
                with self.assertRaises(ValueError):
                    verify_resume(Path(path),before,dict(git_commit='new',threshold=.5))


if __name__=='__main__':unittest.main()
