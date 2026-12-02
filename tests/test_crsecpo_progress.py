from threading import Event

from secpo.crsecpo import progress


def test_silent_phase_reports_last_event_and_leaves_stdout_parseable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CRSECPO_PROGRESS", "1")
    monkeypatch.setenv("WORK", str(tmp_path))
    monkeypatch.setattr(progress, "_HEARTBEAT_SECONDS", 0.02)
    heartbeat = Event()
    emit = progress._emit

    def observe(label, message, **kwargs):
        emit(label, message, **kwargs)
        if "still waiting" in message:
            heartbeat.set()

    monkeypatch.setattr(progress, "_emit", observe)
    with progress.watch("grading"):
        progress.report(tmp_path / "judge_requests.jsonl", "received 2/8 replies")
        assert heartbeat.wait(2)
    output = capsys.readouterr()
    assert output.out == ""
    assert "grading still waiting" in output.err and "received 2/8 replies" in output.err
    assert "judge_requests.jsonl" in output.err and str(tmp_path) not in output.err
    assert (tmp_path / "progress.log").read_text() == output.err


def test_storage_heartbeat_preserves_tree_being_verified(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WORK", str(tmp_path))
    monkeypatch.setenv("CRSECPO_PROGRESS", "1")
    monkeypatch.setattr(progress, "_HEARTBEAT_SECONDS", 0.01)
    first = Event()
    emit = progress._emit

    def observe(label, message, **kwargs):
        emit(label, message, **kwargs)
        first.set()

    monkeypatch.setattr(progress, "_emit", observe)
    with progress.watch("verify mirror", persist=False):
        assert first.wait(2)
    assert "verify mirror still waiting" in capsys.readouterr().err
    assert not (tmp_path / "progress.log").exists()
