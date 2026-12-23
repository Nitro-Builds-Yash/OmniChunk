"""Job persistence, retry and concurrency."""

from __future__ import annotations

from pathlib import Path

from cleave import config
from cleave.web import jobs as jobs_mod


def test_job_state_survives_a_restart(tmp_data_dir):
    job = jobs_mod.Job(id="abc123", filename="a.md", filenames=["a.md"], status="running")
    jobs_mod.JOBS[job.id] = job
    jobs_mod.save(job)

    jobs_mod.JOBS.clear()  # the process "restarts"
    jobs_mod.rehydrate_jobs()

    back = jobs_mod.JOBS["abc123"]
    assert back.status == "error"
    assert back.message == "interrupted"
    assert "retry" in (back.error or "")


def test_retry_reruns_a_failed_job_from_stored_inputs(client, tmp_data_dir, monkeypatch):
    job = jobs_mod.Job(id="deadbeef00", filename="a.md", filenames=["a.md"], status="error")
    (job.dir / "input").mkdir(parents=True)
    (job.dir / "input" / "a.md").write_text("# Title\n\nbody")
    jobs_mod.JOBS[job.id] = job

    ran: list[tuple[str, list[Path]]] = []
    monkeypatch.setattr("cleave.pipeline.run_job", lambda jid, paths: ran.append((jid, paths)))
    r = client.post(f"/api/jobs/{job.id}/retry")
    assert r.status_code == 200
    assert ran
    assert ran[0][0] == job.id
    assert [p.name for p in ran[0][1]] == ["a.md"]


def test_retry_refuses_a_job_that_did_not_fail(client, tmp_data_dir):
    job = jobs_mod.Job(id="donejob000", filename="a.md", status="done")
    jobs_mod.JOBS[job.id] = job
    assert client.post(f"/api/jobs/{job.id}/retry").status_code == 409


def test_submit_respects_the_concurrency_limit(tmp_data_dir, monkeypatch):
    import threading
    import time

    monkeypatch.setenv("CLEAVE_MAX_CONCURRENT_JOBS", "1")
    config.reload()
    running, peak, lock = 0, 0, threading.Lock()

    def fake_run(_jid, _paths):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with lock:
            running -= 1

    threads = []
    for i in range(3):
        job = jobs_mod.Job(id=f"j{i}", filename="x")
        jobs_mod.JOBS[job.id] = job
        t = threading.Thread(target=jobs_mod.submit, args=(job, fake_run, []))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    assert peak == 1
