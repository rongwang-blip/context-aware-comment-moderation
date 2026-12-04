"""The doctor's checks and report, without depending on what this machine has installed."""

from modcascade import doctor
from modcascade.doctor import Check, report


def test_report_exits_nonzero_only_on_failures(capsys):
    assert report([Check("A", "ok", "fine"), Check("B", "warn", "meh", "do x")]) == 0
    out = capsys.readouterr().out
    assert "→ do x" in out and "Ready" in out
    assert report([Check("A", "fail", "broken", "fix it")]) == 1
    assert "1 problem(s) to fix" in capsys.readouterr().out


def test_missing_packages_fail_with_the_install_command(monkeypatch):
    monkeypatch.setattr(doctor, "_version", lambda package: None if package == "fastapi" else "1.0")
    checks = {c.name: c for c in doctor.check_packages()}
    service = checks["Packages: service (serve)"]
    assert service.status == "fail" and "fastapi" in service.detail and "uv sync" in service.fix
    assert checks["Packages: fast tier (ml)"].status == "ok"


def test_python_and_port_checks_run():
    assert doctor.check_python().status == "ok"
    assert doctor.check_port(0).status == "ok"  # port 0: any free port
