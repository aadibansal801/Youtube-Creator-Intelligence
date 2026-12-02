import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from yci.build import activate
from yci.forecast import public_metrics
from yci.io import digest, fingerprint, read_json, write_json
from yci.release import ROOT, ReleaseValidationError, get_current, validate


@pytest.fixture(scope="module")
def real_release():
    current = ROOT / "artifacts/current.json"
    if not current.exists():
        pytest.skip("Run the pinned build to exercise release integration")
    return get_current(current.parent)


def portable(tmp_path, release):
    top = tmp_path / "portable"
    top.mkdir()
    for name in ("app.py", "fetch_data.py", "requirements.txt"):
        shutil.copyfile(ROOT / name, top / name)
    shutil.copytree(ROOT / "yci", top / "yci", ignore=shutil.ignore_patterns("__pycache__"))
    identity = release.manifest["release_id"]
    path = top / "artifacts/releases" / identity
    shutil.copytree(ROOT / "artifacts/releases" / identity, path)
    write_json(top / "artifacts/current.json", {"release_id": identity})
    assert not (top / "data").exists() and not (top / ".scratch").exists()
    return top, path


def fixture_release(path, *, mutate=None):
    manifest = read_json(path / "manifest.json")
    fixture = path.parent / "fixture"
    shutil.copytree(path, fixture)
    manifest["build_revision"] = "a"*40
    if mutate:
        mutate(fixture, manifest)
    semantic = {k: v for k, v in manifest.items() if k not in ("release_id", "built_at")}
    identity = fingerprint(semantic)
    write_json(fixture / "manifest.json", {**manifest, "release_id": identity})
    fixture.rename(path.parent / identity)
    return identity


def test_export_metrics_and_complete_history(real_release):
    release = real_release
    assert public_metrics(release.replays) == release.evidence["forecast"]["evaluation"]
    assert release.evidence["audit"]["eligible_videos"] == 8802
    assert len(release.replays) == 1033
    assert release.evidence["forecast"]["evaluation"]["B2"]["ap"] == pytest.approx(.591, abs=.005)
    assert any(row["count"] is None and row["reason"] == "incomplete_week" for row in release.weeks)
    assert any((row["momentum"] or 0) < 0 for row in release.weeks)
    rows = [r for r in release.weeks if r["week_start"] == "2018-06-04" and r["reason"] == "eligible"]
    assert [(r["count"], r["contributors"]) for r in rows] == [(23, 20)]


def test_empty_radar_renders():
    app = AppTest.from_string("from app import radar_page; radar_page({}, {})", default_timeout=25).run()
    assert not app.exception
    assert "no display weeks" in app.info[0].value


def test_app_from_portable_release_and_filters(tmp_path, real_release):
    top, path = portable(tmp_path, real_release)
    app = AppTest.from_file(str(top / "app.py"), default_timeout=25).run()
    assert not app.exception and not app.error
    assert path.name in app.caption[1].value
    assert app.selectbox[0].value == "2018-06-04"
    assert len(app.get("plotly_chart")) == 2
    app.selectbox[0].set_value("2018-04-09").run()
    assert any("Coverage is incomplete" in label.value for label in app.info)
    app.session_state["surface"] = "Persistence Replay"
    app.run()
    assert not app.exception
    assert len(app.metric) == 2
    app.selectbox[0].set_value("Gaming").run()
    assert any("Limited category validation" in item.value for item in app.warning)
    app.selectbox[0].set_value("Documentary").run()
    assert any("no historical evaluation cases" in item.value for item in app.info)
    app.session_state["surface"] = "Methods"
    app.run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 3
    app.selectbox[0].set_value("Entertainment").run()
    assert len(app.get("plotly_chart")) == 4


def test_video_scenario_scores_inputs_from_portable_release(tmp_path, real_release):
    top, _ = portable(tmp_path, real_release)
    app = AppTest.from_file(str(top / "app.py"), default_timeout=25).run()
    app.session_state["surface"] = "Try a video"
    app.run()
    assert not app.metric
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].label == "Historical model estimate"
    initial = app.metric[0].value
    assert len(app.get("plotly_chart")) == 1
    app.number_input(key="scenario-views").set_value(10_000)
    app.button[0].click().run()
    assert app.metric[0].value != initial
    app.selectbox[0].set_value("Gaming")
    app.button[0].click().run()
    assert app.metric and any("too few examples" in item.value for item in app.warning)


def test_cold_failure_pinning_and_rollback(tmp_path, real_release):
    top, path = portable(tmp_path, real_release)
    output = top / "artifacts"
    second = fixture_release(path)
    validate(output / "releases" / second, expected_id=second)
    app = AppTest.from_file(str(top / "app.py"), default_timeout=25).run()
    assert path.name in app.caption[1].value
    activate(output, second)
    assert get_current(output).manifest["release_id"] == second
    app.run()
    assert path.name in app.caption[1].value
    activate(output, path.name)
    assert get_current(output).manifest["release_id"] == path.name
    restored = tmp_path / "restored"
    shutil.copytree(top, restored)
    restarted = AppTest.from_file(str(restored / "app.py"), default_timeout=25).run()
    assert not restarted.exception and path.name in restarted.caption[1].value

    mixed = output / "releases" / second / "topic_week.csv"
    mixed.write_bytes(mixed.read_bytes() + b"\n")
    with pytest.raises(ReleaseValidationError, match="checksum"):
        activate(output, second)
    assert get_current(output).manifest["release_id"] == path.name
    write_json(output / "current.json", {"release_id": second})
    other = tmp_path / "cold"
    shutil.copytree(top, other)
    cold = AppTest.from_file(str(other / "app.py"), default_timeout=25).run()
    assert not cold.exception
    assert "Release unavailable" in cold.error[0].value
    app.run()
    assert path.name in app.caption[1].value


def test_rehashed_schema_violation_is_rejected(tmp_path, real_release):
    top, path = portable(tmp_path, real_release)
    def mutate(folder, manifest):
        file = folder / "replays.csv"
        rows = file.read_text(encoding="utf-8").splitlines()
        rows[2] = rows[1]
        file.write_bytes(("\n".join(rows)+"\n").encode("utf-8"))
        manifest["artifacts"][file.name].update(hash=digest(file), size=file.stat().st_size)
    duplicate = fixture_release(path, mutate=mutate)
    with pytest.raises(ReleaseValidationError, match="Duplicate"):
        activate(top / "artifacts", duplicate)
    assert get_current(top / "artifacts").manifest["release_id"] == path.name
