# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""盛り上がり候補（JSON）の時刻で、縦型ショートを1本ずつ作る。

使い方:
    uv run make_clips.py "動画.mp4"              … 候補ごとにショートと字幕（.srt）を作る
    uv run make_clips.py "動画.mp4" --fix-subs   … 直したショートごとの .srt で作り直す

読むファイル（extract_voice.py が作ったもの）:
    <名前>_盛り上がり候補.json … 開始・終了を直したり、「作る」を false にしたりしてよい
    <名前>_声のみ.mp4 / <名前>_作業/字幕_全体.srt
出力:
    <名前>_ショート_01_面白い.mp4 と <名前>_ショート_01_面白い.srt など（番号は JSON の中の順番）
    .srt の時刻は、そのショートの頭を 0 秒としたもの
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import extract_voice as ev


def duration(video: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def main() -> None:
    p = argparse.ArgumentParser(description="盛り上がり候補（JSON）の時刻で縦型ショートを作る")
    p.add_argument("input", type=Path, help="元の動画ファイル（extract_voice.py に渡したもの）")
    p.add_argument("--fix-subs", action="store_true",
                   help="自分で直したショートごとの .srt で、ショートを作り直す")
    args = p.parse_args()
    src: Path = args.input

    if src.stem.endswith("_声のみ"):
        sys.exit("「_声のみ」の動画ではなく、元の動画を指定してください。")
    voice = src.with_name(f"{src.stem}_声のみ.mp4")
    srt = ev.full_srt_path(src)
    js = ev.highlights_path(src)
    for f in (js, voice, srt):
        if not f.exists():
            sys.exit(f"見つかりません: {f}\n先に extract_voice.py を実行してください。")

    try:
        data = json.loads(js.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"{js.name} の書き方が間違っています（{e.lineno} 行目 {e.colno} 文字目あたり）。\n"
                 "「,」の付け忘れ・付けすぎや、「\"」の閉じ忘れがないか確認してください。")
    items = data["候補"] if isinstance(data, dict) else data
    total = duration(voice)

    # 先に全部の時刻を確かめてから作り始める（途中で止まらないように）
    jobs = []
    for n, it in enumerate(items, 1):
        if not it.get("作る", True):
            continue
        try:
            s, e = ev.parse_edit_time(it["開始"]), ev.parse_edit_time(it["終了"])
        except (KeyError, ValueError):
            sys.exit(f"{n} 番目の候補の「開始」「終了」が読めません（例: \"04:07.5\"）")
        if not 0 <= s < e:
            sys.exit(f"{n} 番目の候補: 終了（{it['終了']}）が開始（{it['開始']}）より前です")
        if s >= total:
            sys.exit(f"{n} 番目の候補: 開始（{it['開始']}）が動画の長さ（{ev.fmt_edit_time(total)}）を超えています")
        e = min(e, total)
        label = re.sub(r'[\\/:*?"<>|\s]', "", str(it.get("感情", ""))) or "候補"
        jobs.append((n, s, e, src.with_name(f"{src.stem}_ショート_{n:02}_{label}.mp4")))

    if not jobs:
        sys.exit("作る候補がありません（全部「作る」が false になっています）。")
    if args.fix_subs:
        missing = [out.with_suffix(".srt").name for _, _, _, out in jobs
                   if not out.with_suffix(".srt").exists()]
        if missing:
            sys.exit("字幕ファイルが見つかりません:\n  " + "\n  ".join(missing)
                     + "\n先に --fix-subs なしで一度実行してください。")

    all_cues = ev.parse_srt(srt)
    print(f"{len(jobs)} 本のショートを作ります")
    for n, s, e, out in jobs:
        note = "（60秒を超えています）" if e - s > 60 else ""
        print(f"\n{n}. {ev.fmt_edit_time(s)}〜{ev.fmt_edit_time(e)}（{e - s:.0f}秒）{note}")
        clip_srt = out.with_suffix(".srt")
        if args.fix_subs:
            cues = ev.parse_srt(clip_srt)
        else:
            cues = ev.clip_cues(all_cues, s, e)
            ev.write_srt(cues, clip_srt)  # 前のものは .bak に退避される
            print(f"   字幕 → {clip_srt.name}")
        ev.make_short(voice, out, ev.AVATAR_BOX, cues, start=s, end=e)
    print("\n完了")
    if not args.fix_subs:
        print("字幕を直したら、次で作り直せます:\n"
              f'  uv run make_clips.py "{src.name}" --fix-subs')


if __name__ == "__main__":
    main()
