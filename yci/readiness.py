"""Check release validation and first-page rendering with Streamlit's test runtime."""
from streamlit.testing.v1 import AppTest

from .release import ROOT, get_current


def main():
    release = get_current(ROOT / "artifacts")
    identity = release.manifest["release_id"]
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    if app.exception or app.error or not any(identity in item.value for item in app.caption):
        raise SystemExit("Release readiness failed")
    print(f"readiness=true release_id={identity}")


if __name__ == "__main__":
    main()
