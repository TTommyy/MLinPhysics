"""Keep every test, including UI subprocesses, away from the real home folder."""

import os
import tempfile

os.environ["MLINPHYSICS_HOME"] = tempfile.mkdtemp(prefix="mlinphysics-test-")
