"""Test di tools/merge_collections.py su una mini raccolta finta."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from merge_collections import main, station_of  # noqa: E402

from secondlook.eval.datasets import read_manifest  # noqa: E402
from secondlook.keystroke.features import PHRASE, load_keystroke_set  # noqa: E402


def _rep(subject, session, n, day):
    """Una ripetizione valida: ogni tasto premuto per 80 ms, uno ogni 150 ms (+ n per renderle diverse)."""
    events = []
    for i, k in enumerate(list(PHRASE) + ["Enter"]):
        events += [{"type": "down", "key": k, "code": f"c{i}", "t": 150.0 * i},
                   {"type": "up", "key": k, "code": f"c{i}", "t": 150.0 * i + 80 + n}]
    return json.dumps({"subject_id": subject, "session": session, "repetition": n, "phrase": PHRASE,
                       "valid": True, "recorded_at": f"2026-12-{day}T10:00:00+01:00",
                       "events": events}).encode()


def _files(subject, days=(20, 21), label=None):
    out = {}
    for session, day in zip((1, 2), days):
        for n in range(1, 6):
            out[f"{subject}/{session}/face_{n:02d}.jpg"] = f"foto {subject} {session} {n}".encode()
        for n in range(1, 11):
            out[f"{subject}/{session}/key_{n:02d}.json"] = _rep(label or subject, session, n, day)
    return out


def _setup(root, local, zipped):
    for name, content in local.items():
        p = root / "data" / "own" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    (root / "data" / "raccolta").mkdir(parents=True)
    with zipfile.ZipFile(root / "data" / "raccolta" / "pc_b.zip", "w") as z:
        for name, content in zipped.items():
            z.writestr("own - Copia/" + name, content)
        z.writestr("own - Copia/note.txt", "da ignorare")


def test_station_of():
    assert [station_of(s) for s in ("s01", "s10", "s11", "s24")] == ["pc_leo", "pc_leo", "pc_b", "pc_c"]
    with pytest.raises(ValueError):
        station_of("s45")


def test_merge_writes_files_and_manifest(tmp_path, capsys):
    _setup(tmp_path, _files("s01"), _files("s11", days=(20, 20)))
    assert main([], root=tmp_path) == 0
    rows = read_manifest(tmp_path / "data" / "own_all" / "manifest.csv")
    assert len(rows) == 2 * 2 * 15
    assert {r["subject_id"]: r["station"] for r in rows} == {"s01": "pc_leo", "s11": "pc_b"}
    assert all((tmp_path / r["path"]).is_file() for r in rows)
    ks, skipped = load_keystroke_set(rows, root=tmp_path)     # il manifest si legge davvero
    assert ks.X.shape == (40, 91) and not skipped
    assert "s11: le due sessioni sono dello stesso giorno" in capsys.readouterr().out


def test_second_run_needs_rifai(tmp_path):
    _setup(tmp_path, _files("s01"), _files("s11"))
    assert main([], root=tmp_path) == 0
    assert main([], root=tmp_path) == 1
    assert main(["--rifai"], root=tmp_path) == 0


def test_same_subject_twice_writes_nothing(tmp_path):
    _setup(tmp_path, _files("s01"), _files("s01", days=(22, 23)))
    assert main([], root=tmp_path) == 1
    assert not (tmp_path / "data" / "own_all").exists()


def test_wrong_label_is_an_error(tmp_path):
    _setup(tmp_path, _files("s01"), _files("s11", label="s12"))
    assert main([], root=tmp_path) == 1
