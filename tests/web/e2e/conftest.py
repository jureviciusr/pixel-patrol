"""Browser test fixtures: a live server (fake runner, temp outputs) + a page with map tiles blocked.

Run:  pytest -m e2e                 (headless Chromium)
      pytest -m e2e --headed --slowmo 300   (watch it)
"""

from __future__ import annotations

import socket
import threading
import time

import pytest

pytest.importorskip("playwright")
uvicorn = pytest.importorskip("uvicorn")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def live_server(tmp_path_factory):
    import os

    from pixel_patrol.config import Settings
    from pixel_patrol.web.app import create_app

    os.environ["PIXEL_PATROL_FAKE_DELAY"] = "0.1"
    s = Settings()
    s.output_dir = tmp_path_factory.mktemp("outputs")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(s, runner="fake"), host="127.0.0.1", port=port,
                                           log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)


@pytest.fixture(scope="session")
def base_url(live_server):  # used by pytest-playwright's page.goto("/")
    return live_server


@pytest.fixture
def app(page, base_url):
    """The UI, loaded and initialised, with external tile requests blocked (offline, deterministic)."""
    page.route("**/*", lambda route: route.abort() if not route.request.url.startswith(base_url)
               else route.continue_())
    page.add_init_script("localStorage.clear()")
    page.goto("/")
    page.wait_for_selector("body[data-ready='true']")
    return page
