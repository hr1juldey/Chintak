import subprocess
import pytest
from src.arena import checkout, run, apply_diff, cleanup


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(r), "config", "user.name", "t"], check=True)
    (r / "f.txt").write_text("v1\n")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "commit", "-q", "-m", "v1"], check=True)
    (r / "f.txt").write_text("v2\n")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "commit", "-q", "-m", "v2"], check=True)
    sha1 = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD~1"],
                          capture_output=True, text=True, check=True).stdout.strip()
    return r, sha1


def test_checkout_pins_sha(repo, tmp_path):
    r, sha1 = repo
    wd = tmp_path / "work" / "wt"
    checkout(r, sha1, wd)
    assert (wd / "f.txt").read_text() == "v1\n"
    cleanup(r, wd)


def test_run_exit_and_containment(repo, tmp_path):
    r, sha1 = repo
    wd = tmp_path / "work" / "wt2"
    checkout(r, sha1, wd)
    res = run(["python", "-V"], cwd=wd, timeout=30)
    assert res["exit"] == 0
    with pytest.raises(subprocess.TimeoutExpired):
        run(["sleep", "30"], cwd=wd, timeout=1)
    cleanup(r, wd)


def test_apply_diff(repo, tmp_path):
    r, sha1 = repo
    wd = tmp_path / "work" / "wt3"
    checkout(r, sha1, wd)
    diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-v1\n+patched\n"
    res = apply_diff(wd, diff)
    assert res["exit"] == 0, res["err"]
    assert (wd / "f.txt").read_text() == "patched\n"
    cleanup(r, wd)


def test_snapshot_has_no_history_and_blocks_git():
    """RL sandbox invariant: git archive snapshot, no .git, ceiling blocks
    discovery (gold patch unminable), git apply still works."""
    import json, subprocess, os, shutil
    from pathlib import Path
    from src import arena
    from src.episodes import load_episodes
    repo = Path('data/repos/click')
    eps = [e for e in load_episodes(Path('data/episodes/click.jsonl'))
           if e.pr_number == 1623]
    if not eps:                        # data may be absent on a fresh clone
        return
    wd = Path('runs/overnight/work/test_snapshot_unit').resolve()
    shutil.rmtree(wd, ignore_errors=True)
    arena.checkout_snapshot(repo, eps[0].sha_base, wd)
    try:
        assert not (wd / '.git').exists()
        assert (wd / 'src' / 'click').exists()
        env = {**os.environ, **arena.sandbox_env(wd)}
        log = subprocess.run(['git', 'log', '-1'], cwd=wd, env=env,
                             capture_output=True, text=True)
        assert log.returncode != 0, 'history is minable from the sandbox'
        r = subprocess.run(['git', 'apply', '-'], input=eps[0].gold_diff,
                           cwd=wd, env=env, capture_output=True, text=True)
        assert r.returncode == 0, 'gold diff must still apply'
    finally:
        shutil.rmtree(wd, ignore_errors=True)
