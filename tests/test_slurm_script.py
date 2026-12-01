import os
import shlex
import tempfile
import unittest
from pathlib import Path

from src.scheduler.backends.slurm import SlurmBackend


class SbatchScriptTests(unittest.TestCase):
    def script(self, workdir_override=None, **kwargs) -> str:
        tmp = Path(workdir_override) if workdir_override else Path(tempfile.mkdtemp())
        tmp.mkdir(parents=True, exist_ok=True)
        run_dir = (tmp / "jobs").resolve()
        run_dir.mkdir(exist_ok=True)
        backend = SlurmBackend(workdir=tmp, sif="/images/ecr.sif", **kwargs)
        backend._sh = lambda *a, **k: type(
            "R", (), {"returncode": 0, "stdout": "1", "stderr": ""}
        )()
        backend._submit(run_dir, tmp / "spec.yaml", 0)
        self.run_dir = run_dir
        return (run_dir / "seed0.sbatch").read_text(encoding="utf-8")

    def test_baked_image_needs_no_checkout(self):
        script = self.script()
        self.assertNotIn("--bind", script)
        self.assertNotIn("PYTHONPATH", script)
        self.assertIn(f"--pwd {shlex.quote(str(self.run_dir))}", script)

    def test_checkout_is_honoured_when_given(self):
        checkout = Path(tempfile.mkdtemp()) / "SeedGuard"
        script = self.script(
            project_dir=checkout,
            binds=[f"{checkout}:{checkout}"],
            env={"PYTHONPATH": str(checkout)},
        )
        self.assertIn(f"--bind {shlex.quote(f'{checkout}:{checkout}')}", script)
        self.assertIn(f"export PYTHONPATH={shlex.quote(str(checkout))}", script)
        self.assertIn(f"--pwd {shlex.quote(str(checkout))}", script)

    def test_relative_workdir_becomes_absolute(self):
        here = Path.cwd()
        sandbox = Path(tempfile.mkdtemp())
        os.chdir(sandbox)
        try:
            script = self.script(workdir_override="rel-workdir")
        finally:
            os.chdir(here)
        self.assertIn(str((sandbox / "rel-workdir").resolve()), script)
        self.assertNotIn(" rel-workdir", script)
