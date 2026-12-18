#!/usr/bin/env python
"""Turn a TikTok / YouTube video into things Claude can read: a timed
transcript, still frames, contact sheets and the post's description.

    pip install yt-dlp faster-whisper pillow
    python watch_video.py https://vm.tiktok.com/XXXX/ [more urls] --out %TEMP%\\ql-videos

For each video, <out>/<id>/ gets:

* info.json        title, uploader, description, duration, url
* transcript.txt   "[mm:ss] text" lines (faster-whisper, runs on the CPU)
* frames/          one JPEG every --every seconds (default 2), 540 px wide
* sheet_NN.jpg     12 frames per sheet with their timestamps, for a quick look

Nothing is uploaded anywhere: the video is downloaded, read locally, and the
outputs stay in --out. Same idea as the "Claude watches YouTube" tools.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def download(url: str, out: Path) -> dict:
    import yt_dlp
    opts = {"outtmpl": str(out / "%(id)s" / "video.%(ext)s"), "format": "best[height<=720]/best",
            "quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    vid = out / str(info["id"])
    files = [p for p in vid.glob("video.*") if p.suffix not in (".part", ".json")]
    meta = {k: info.get(k) for k in ("id", "title", "uploader", "description", "duration", "webpage_url", "upload_date")}
    meta["source_url"] = url
    (vid / "info.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"dir": vid, "video": files[0], "meta": meta}


def _ts(s: float) -> str:
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def transcribe(video: Path, model: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return "(no transcript: faster-whisper is not installed)"
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, info = m.transcribe(str(video), vad_filter=True)
    lines = [f"[{_ts(s.start)}] {s.text.strip()}" for s in segs]
    return f"(language {info.language}, p={info.language_probability:.2f})\n" + "\n".join(lines)


def frames(video: Path, dst: Path, every: float, width: int = 540) -> list:
    import av
    dst.mkdir(exist_ok=True)
    out, nxt = [], 0.0
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base) if fr.pts is not None else 0.0
            if t + 1e-6 < nxt:
                continue
            img = fr.to_image()
            img = img.resize((width, int(img.height * width / img.width)))
            p = dst / f"f{len(out):03d}_{_ts(t).replace(':', 'm')}s.jpg"
            img.save(p, quality=80)
            out.append((t, p))
            nxt = t + every
    return out


def sheets(shots: list, dst: Path, per: int = 12, cols: int = 4) -> int:
    from PIL import Image, ImageDraw
    n = 0
    for k in range(0, len(shots), per):
        chunk = shots[k:k + per]
        ims = [Image.open(p) for _, p in chunk]
        w, h = ims[0].width // 2, ims[0].height // 2
        rows = (len(ims) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * (h + 18)), "white")
        d = ImageDraw.Draw(sheet)
        for i, (im, (t, _)) in enumerate(zip(ims, chunk)):
            x, y = (i % cols) * w, (i // cols) * (h + 18)
            sheet.paste(im.resize((w, h)), (x, y + 18))
            d.text((x + 4, y + 2), _ts(t), fill="black")
        sheet.save(dst / f"sheet_{n:02d}.jpg", quality=80)
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "ql-videos"))
    ap.add_argument("--every", type=float, default=2.0, help="seconds between frames")
    ap.add_argument("--model", default="small", help="whisper model: tiny/base/small/medium")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for url in a.urls:
        try:
            v = download(url, out)
        except Exception as exc:  # keep going with the other videos
            print(f"{url}: download failed: {exc}", file=sys.stderr)
            continue
        (v["dir"] / "transcript.txt").write_text(transcribe(v["video"], a.model), encoding="utf-8")
        shots = frames(v["video"], v["dir"] / "frames", a.every)
        n = sheets(shots, v["dir"]) if shots else 0
        print(f"{url} -> {v['dir']}  ({v['meta'].get('uploader')}: {v['meta'].get('title')!r}, "
              f"{v['meta'].get('duration')} s, {len(shots)} frames, {n} sheets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
