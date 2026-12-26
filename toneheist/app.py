"""The ToneHeist app: a small local web server and one page (app.html)."""
import argparse
import io
import json
import re
import shutil
import threading
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

COMMUNITY = "https://codeload.github.com/pelennor2170/NAM_models/zip/944ca6718581c60cc5365586d2f378d740e181f3"
MAX_UPLOAD = 1 << 30


class Cancelled(Exception):
    pass


class Studio:
    """The state behind the page. One song and one job at a time."""

    def __init__(self, home, device=None):
        self.home, self.device = home, device
        self.captures, self.irs = home / "captures", home / "irs"
        for d in (self.captures, self.irs, home / "uploads"):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.model = None
        self.job = None  # {"kind", "tone", "stage", "done"} while something runs
        self.error = None
        self.song = None

    # --- jobs ---

    def start(self, kind, work, tone=None):
        with self.lock:
            if self.job:
                raise ValueError("Something is already running.")
            self.job = {"kind": kind, "tone": tone, "stage": "start", "done": 0}
            self.error = None
            self.cancel.clear()
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            work()
        except Cancelled:
            pass
        except (Exception, SystemExit) as e:  # SystemExit carries messages meant for the user
            self.error = str(e) or type(e).__name__
            if not isinstance(e, SystemExit):
                import traceback
                traceback.print_exc()
        finally:
            self.job = None

    def report(self, stage, done):
        if self.cancel.is_set():
            raise Cancelled
        self.job = {**self.job, "stage": stage, "done": round(done, 3)}

    def get_model(self):
        if self.model is None:
            from .afx_rep import AFxRep
            self.model = AFxRep.pretrained(self.get_device())
        return self.model

    def get_device(self):
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def analyze(self, source, start, end, isolate, threshold):
        from .audio import SR
        from .pipeline import analyze

        self.song = None
        folder, guitar, tones = analyze(source, self.home / "songs", self.get_model, self.get_device(),
                                        self.report, start, end, isolate, threshold)
        self.song = {"folder": folder, "guitar": guitar, "tones": tones, "presets": {}, "dis": {}, "start": start,
                     "name": Path(source).name if "://" not in source else source,
                     "seconds": len(guitar) / SR, "peaks": peaks(guitar)}

    def match(self, tone, di):
        from .pipeline import load_di, load_irs, match, reference

        song = self.song
        self.report("rank", 0)
        song["presets"].pop(tone, None)
        captures = sorted(self.captures.rglob("*.nam"))
        if not captures:
            raise SystemExit("There are no amp captures yet. Add some first.")
        folder, preset = match(song["folder"], tone, reference(song["guitar"], song["tones"][tone]),
                               load_di(di), captures, load_irs(self.irs), self.get_model(),
                               self.get_device(), self.report)
        song["presets"][tone] = {**preset, "folder": str(folder)}
        song["dis"][tone] = Path(di)

    def download_captures(self):
        buffer = io.BytesIO()
        with urllib.request.urlopen(COMMUNITY, timeout=30) as r:
            while chunk := r.read(1 << 20):
                buffer.write(chunk)
                self.report("captures", min(buffer.tell() / 45e6, 0.99))  # size is not announced
        target = self.captures / "community"
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(buffer) as z:
            for name in z.namelist():
                if name.endswith((".nam", "COPYING")):
                    (target / Path(name).name).write_bytes(z.read(name))

    # --- what the page sees ---

    def state(self):
        song = self.song
        return {
            "job": self.job, "error": self.error, "device": self.device, "home": str(self.home),
            "captures": sum(1 for _ in self.captures.rglob("*.nam")),
            "irs": sum(1 for _ in self.irs.rglob("*.wav")),
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "song": song and {k: song[k] for k in
                              ("name", "seconds", "start", "peaks", "tones", "presets")},
        }

    def audio(self, tone, which):
        if not self.song or tone not in self.song["tones"]:
            return None
        folder = self.song["folder"]
        if which == "reference":
            return folder / f"tone_{tone}.wav"
        if which == "di":
            return self.song["dis"].get(tone)
        return folder / "presets" / tone / "preview.wav" if tone in self.song["presets"] else None

    def bundle(self, tone):
        """The preset as a zip, without reference.wav: that is someone else's recording."""
        if not self.song or tone not in self.song["presets"]:
            return None
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted((self.song["folder"] / "presets" / tone).iterdir()):
                if f.name != "reference.wav":
                    z.write(f, f"toneheist-{tone}/{f.name}")
        return buffer.getvalue()


def peaks(x, bins=900):
    import numpy as np

    edges = np.linspace(0, len(x), bins + 1).astype(int)
    p = np.array([np.abs(x[a:max(b, a + 1)]).max() for a, b in zip(edges[:-1], edges[1:])])
    return [round(float(v), 3) for v in p / max(p.max(), 1e-8)]


def make_handler(studio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, kind="application/json", status=200, **headers):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in headers.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(body)

        def trusted(self):
            """Only this page may talk to us, not other sites open in the same browser."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            ok = host in ("127.0.0.1", "localhost")
            if self.command == "POST":  # a custom header cannot be sent cross-site without CORS
                ok = ok and self.headers.get("X-ToneHeist") == "1"
            if not ok:
                self.close_connection = True
                self.reply({"error": "Forbidden"}, status=403)
            return ok

        def do_GET(self):
            if not self.trusted():
                return
            path = urlparse(self.path).path
            if path == "/":
                return self.reply(Path(__file__).with_name("app.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self.reply(studio.state())
            if m := re.fullmatch(r"/audio/([A-Z])/(reference|preview|di)", path):
                file = studio.audio(*m.groups())
                if file and file.is_file():
                    return self.reply(file.read_bytes(), "audio/wav")
            if m := re.fullmatch(r"/engine/(index\.js|nam-worklet\.js|nam-engine\.wasm)", path):
                kind = "application/wasm" if m[1].endswith("wasm") else "text/javascript"
                return self.reply((Path(__file__).parent / "engine" / m[1]).read_bytes(), kind)
            if m := re.fullmatch(r"/preset/([A-Z])/(amp\.nam|cab_eq\.wav|delay_reverb\.wav)", path):
                if studio.song and m[1] in studio.song["presets"]:
                    file = studio.song["folder"] / "presets" / m[1] / m[2]
                    return self.reply(file.read_bytes(), "application/octet-stream")
            if m := re.fullmatch(r"/preset/([A-Z])\.zip", path):
                if data := studio.bundle(m[1]):
                    return self.reply(data, "application/zip",
                                      Content_Disposition=f'attachment; filename="toneheist-{m[1]}.zip"')
            self.reply({"error": "Not found"}, status=404)

        def do_POST(self):
            if not self.trusted():
                return
            url = urlparse(self.path)
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if url.path == "/api/upload":
                    return self.reply({"path": self.upload(parse_qs(url.query)["name"][0], size)})
                if size > 1 << 16:
                    raise ValueError("Request too large.")
                body = json.loads(self.rfile.read(size) or b"{}")
                self.act(url.path, body)
                self.reply({"ok": True})
            except (ValueError, KeyError, TypeError) as e:
                self.close_connection = True
                self.reply({"error": str(e) or "Bad request"}, status=400)

        def upload(self, name, size):
            if not 0 < size <= MAX_UPLOAD:
                raise ValueError("The file is empty or larger than 1 GB.")
            name = re.sub(r"[^\w.\- ]", "_", Path(name.replace("\\", "/")).name).lstrip(".") or "audio"
            target = studio.home / "uploads" / name
            with target.open("wb") as f:
                while size and (chunk := self.rfile.read(min(size, 1 << 20))):
                    f.write(chunk)
                    size -= len(chunk)
            if size:
                target.unlink()
                raise ValueError("The upload was interrupted.")
            return str(target)

        def act(self, path, body):
            if path == "/api/analyze":
                source = str(body["source"]).strip()
                if not source:
                    raise ValueError("Paste a link or choose a file.")
                start = float(body.get("start") or 0)
                end = float(body["end"]) if body.get("end") else None
                if start < 0 or (end is not None and end <= start):
                    raise ValueError("The end must come after the start.")
                args = source, start, end, bool(body.get("isolate", True)), float(body.get("threshold", 0.2))
                studio.start("analyze", lambda: studio.analyze(*args))
            elif path == "/api/match":
                tone, di = str(body["tone"]), str(body["di"])
                if not studio.song or tone not in studio.song["tones"]:
                    raise ValueError("No such tone.")
                studio.start("match", lambda: studio.match(tone, di), tone)
            elif path == "/api/captures":
                studio.start("captures", studio.download_captures)
            elif path == "/api/cancel":
                studio.cancel.set()
            elif path == "/api/dismiss":
                studio.error = None
            else:
                raise ValueError("Unknown action.")

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="toneheist-app", description="Open ToneHeist in your browser.")
    ap.add_argument("--home", type=Path, default=Path.home() / "ToneHeist",
                    help="folder for captures, cabinet IRs and results (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", help="torch device (default: cuda if available, else cpu)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    studio = Studio(args.home.expanduser().resolve(), args.device)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(studio))
    except OSError as e:
        raise SystemExit(f"Cannot use port {args.port} ({e.strerror}). Try --port {args.port + 1}")
    threading.Thread(target=studio.get_device, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"ToneHeist is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
