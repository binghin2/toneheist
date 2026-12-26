import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from toneheist.app import Studio, make_handler


@pytest.fixture
def call(tmp_path):
    studio = Studio(tmp_path, "cpu")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(studio))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, data=None, headers={"X-ToneHeist": "1"}):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data, headers)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    call.studio = studio
    yield call
    server.shutdown()


def test_page_and_state(call):
    assert b"ToneHeist" in call("/")[1]
    assert json.loads(call("/api/state")[1])["song"] is None
    assert call("/audio/A/reference")[0] == 404 and call("/preset/A.zip")[0] == 404


def test_live_engine_is_served(call):
    assert call("/engine/nam-engine.wasm")[1][:4] == b"\0asm"
    assert call("/engine/index.js")[0] == 200 and call("/engine/../app.py")[0] == 404
    assert call("/preset/A/amp.nam")[0] == 404


def test_other_sites_are_refused(call):
    assert call("/api/cancel", b"{}", {})[0] == 403  # no custom header
    assert call("/api/state", headers={"Host": "evil.example"})[0] == 403  # DNS rebinding


def test_upload_stays_in_its_folder(call, tmp_path):
    status, body = call("/api/upload?name=..%2F..%2Fevil.wav", b"abc")
    assert status == 200
    assert (tmp_path / "uploads" / "evil.wav").read_bytes() == b"abc"
    assert json.loads(body)["path"] == str(tmp_path / "uploads" / "evil.wav")


def test_bad_requests_and_job_errors(call):
    assert call("/api/analyze", b'{"source": ""}')[0] == 400
    assert call("/api/analyze", b'{"source": "x", "start": 9, "end": 3}')[0] == 400
    assert call("/api/match", b'{"tone": "A", "di": "x"}')[0] == 400
    assert call("/api/analyze", b'{"source": "missing.wav"}')[0] == 200
    for _ in range(200):
        if call.studio.job is None:
            break
        threading.Event().wait(0.05)
    assert "No such file" in call.studio.error
