# /// script
# requires-python = ">=3.11"
# dependencies = ["silero-vad", "onnxruntime", "soundfile", "mlx-whisper", "openai"]
# ///
"""ゲーム実況の動画から、声のある部分だけの動画・AI で整えた字幕・盛り上がり候補・縦型ショートを作る。

使い方:
    uv run extract_voice.py "動画.mp4"

出力（元の動画と同じフォルダ）:
    <名前>_声のみ.mp4 / <名前>_本編.mp4（10秒より長い無音を10秒に詰めたもの）
    <名前>_盛り上がり候補.json / <名前>_ショート.mp4
    <名前>_作業/ … 全体の字幕など、make_clips.py が使う作業用のファイル
    候補の時刻でショートを作るのは make_clips.py
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FFMPEG_FULL = Path("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")

# 声の検出
VAD_THRESHOLD = 0.5   # 声と判定する感度 0〜1（下げると小さい声も拾う）
MERGE_GAP = 1.5       # この秒数未満の間はつなげて残す（上げるとカットが減る）
PAD = 0.3             # 声の前後に残す余白（秒）
MAX_SILENCE = 10.0   # 本編動画で残す無音の最長（秒）。これより長い無音はこの長さに詰める

# 女の子の位置（元の画面に対する割合: 左端, 上端, 幅, 高さ）。切れるときはここを直す
AVATAR_BOX = (0.83, 0.66, 0.17, 0.34)

WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_OPENAI_MODEL = "gpt-5-mini"   # .env の OPENAI_MODEL で変えられる

# ショートのレイアウト（1080×1920 = 上段 1320 + 下段 600）
SHORT_W, SHORT_H = 1080, 1920
BOTTOM_H = 600                 # 下段（女の子）の高さ。小さくすると女の子が小さくなる
TOP_H = SHORT_H - BOTTOM_H
GAME_WIDTH_RATIO = 0.75        # 上段に映すゲーム画面の横幅（元の画面に対する割合）。上げると広く見えるが小さくなる

# 字幕の区切りルール
MAX_CHARS = 16      # 1枚の最大文字数
MAX_SECONDS = 3.5   # 1枚の最長表示時間
GAP_SECONDS = 0.5   # この秒数以上の間があれば区切る
# 無音や BGM のときに Whisper がよく出す「幻聴」
HALLUCINATIONS = ("ご視聴ありがとうございました", "チャンネル登録", "字幕視聴ありがとうございました")


# ---------------------------------------------------------------- 声の抽出
def extract_voice(src: Path, out: Path, main_out: Path) -> None:
    """声のみの動画（out）と、長い無音だけ詰めた本編の動画（main_out）を書き出す。"""
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wav = tmp / "audio16k.wav"
        print("音声を取り出しています…")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                        "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(wav)], check=True)

        print("人の声を検出しています（Silero VAD）…")
        audio, _ = sf.read(wav, dtype="float32")
        ts = get_speech_timestamps(
            torch.from_numpy(audio), load_silero_vad(onnx=True), sampling_rate=16000,
            threshold=VAD_THRESHOLD, min_speech_duration_ms=300, min_silence_duration_ms=800,
            speech_pad_ms=int(PAD * 1000), return_seconds=True)
        if not ts:
            sys.exit("声が検出されませんでした。extract_voice.py の VAD_THRESHOLD を下げて試してください。")

        segs: list[list[float]] = []
        for t in ts:
            if segs and t["start"] - segs[-1][1] < MERGE_GAP:
                segs[-1][1] = t["end"]
            else:
                segs.append([t["start"], t["end"]])
        # 切れ目を映像のコマの境目にそろえる（映像と音声で同じ位置で切るため）
        fps = video_fps(src)
        segs = [[math.ceil(s * fps) / fps, math.ceil(e * fps) / fps] for s, e in segs]
        segs = [seg for seg in segs if seg[1] > seg[0]]
        segments_path(src).write_text(json.dumps(segs))  # 盛り上がり候補で元動画の時刻を出すため
        total = sum(e - s for s, e in segs)
        print(f"   {len(segs)} 区間 / 合計 {total / 60:.1f} 分")

        print("声のみの動画を書き出しています…")
        render_segments(src, segs, out, tmp)

        duration = video_duration(src)
        main_segs = main_segments(segs, duration, fps)
        main_total = sum(e - s for s, e in main_segs)
        print(f"本編の動画を書き出しています…（{MAX_SILENCE:g} 秒より長い無音を {MAX_SILENCE:g} 秒に。"
              f"{duration / 60:.1f} 分 → {main_total / 60:.1f} 分）")
        render_segments(src, main_segs, main_out, tmp)


def main_segments(segs: list[list[float]], duration: float, fps: float) -> list[list[float]]:
    """本編用の残す区間。MAX_SILENCE 秒より長い無音は、前の声の後ろと次の声の前を半分ずつ残して詰める。
    動画の頭と末尾の無音は、声に近い側を MAX_SILENCE 秒まで残す。"""
    half = MAX_SILENCE / 2
    frame = lambda t: math.ceil(t * fps) / fps
    segs = [[s, min(e, duration)] for s, e in segs if s < duration]
    out: list[list[float]] = [[max(0.0, segs[0][0] - MAX_SILENCE), segs[0][1]]]
    for s, e in segs[1:]:
        if s - out[-1][1] <= MAX_SILENCE:
            out[-1][1] = e
        else:
            out[-1][1] = frame(out[-1][1] + half)
            out.append([frame(s - half), e])
    out[-1][1] = min(duration, out[-1][1] + MAX_SILENCE)
    out[0][0] = frame(out[0][0])
    out[-1][1] = frame(out[-1][1]) if out[-1][1] < duration else duration
    return [seg for seg in out if seg[1] > seg[0]]


def render_segments(src: Path, segs: list[list[float]], out: Path, tmp: Path) -> None:
    """元の動画から segs の区間だけをつないで書き出す（映像の大きさはそのまま）。"""
    # 残す区間の判定と、「元の時刻 → 新しい時刻」のずらし量。
    # コマ数・サンプル数を数えて並べ直すと誤差がカットごとに積み重なってズレるので、
    # 元の時刻から直接計算して置き直す。
    keep, shift, kept = [], [], 0.0
    for s, e in segs:
        cond = f"gte(T,{s:.6f})*lt(T,{e:.6f})"
        keep.append(cond)
        shift.append(f"{cond}*{s - kept:.6f}")
        kept += e - s
    keep_expr, shift_expr = sum_tree(keep), sum_tree(shift)
    vf, af = tmp / "vf.txt", tmp / "af.txt"
    vf.write_text(f"select='{keep_expr.replace('T', 't')}',"
                  f"setpts='(T-({shift_expr}))/TB'")
    # 音声は 5ms 単位に細かく分けてから選び、わずかな隙間は aresample で埋める
    af.write_text(f"asetnsamples=n=240:p=0,aselect='{keep_expr.replace('T', 't')}',"
                  f"asetpts='(T-({shift_expr}))/TB',aresample=async=1:first_pts=0")

    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y",
                    "-i", str(src), "-/filter:v", str(vf), "-/filter:a", str(af),
                    "-fps_mode", "passthrough",
                    "-c:v", "h264_videotoolbox", "-b:v", "8M",
                    "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
    print(f"   → {out}")


def highlights_path(src: Path) -> Path:
    return src.with_name(f"{src.stem}_盛り上がり候補.json")


def work_dir(src: Path) -> Path:
    """作業用のファイル（全体の字幕・区間）を置くフォルダ"""
    return src.with_name(f"{src.stem}_作業")


def full_srt_path(src: Path) -> Path:
    """声のみ動画全体の字幕（AI で整えたもの）。ショートごとの字幕はここから切り出す"""
    return work_dir(src) / "字幕_全体.srt"


def segments_path(src: Path) -> Path:
    return work_dir(src) / "区間.json"


def to_original_time(t: float, segs: list[list[float]]) -> float:
    """声のみ動画の時刻 → 元動画の時刻"""
    kept = 0.0
    for s, e in segs:
        if t < kept + (e - s):
            return s + (t - kept)
        kept += e - s
    return segs[-1][1] if segs else t


def sum_tree(terms: list[str]) -> str:
    """a+b+c+… を ((a+b)+(c+d)) の形にする。ffmpeg の式は長く一列に足すと読めなくなるため。"""
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    return f"({sum_tree(terms[:mid])}+{sum_tree(terms[mid:])})"


def video_size(src: Path) -> tuple[int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True, check=True).stdout.strip()
    w, h = r.split(",")[:2]
    return int(w), int(h)


def video_fps(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True, check=True).stdout.strip()
    num, _, den = r.partition("/")
    return float(num) / float(den or 1)


def video_duration(src: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True, check=True).stdout.strip()
    return float(r)


# ---------------------------------------------------------------- 字幕
def srt_time(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def split_into_cues(segments: list[dict]) -> list[tuple[float, float, str]]:
    """Whisper の結果を、縦画面で読みやすい短い字幕に区切る。"""
    cues: list[tuple[float, float, str]] = []

    def flush(chunk: list[dict]) -> None:
        text = "".join(w["word"] for w in chunk).strip().rstrip("、。")
        if text and not any(h in text for h in HALLUCINATIONS):
            cues.append((chunk[0]["start"], chunk[-1]["end"], text))

    for seg in segments:  # Whisper の文のまとまりごと
        words = seg.get("words") or [{"word": seg["text"], "start": seg["start"], "end": seg["end"]}]
        chunk: list[dict] = []
        for w in words:
            if chunk:
                text_len = len("".join(x["word"] for x in chunk).strip() + w["word"].strip())
                if (w["start"] - chunk[-1]["end"] >= GAP_SECONDS
                        or text_len > MAX_CHARS
                        or w["end"] - chunk[0]["start"] > MAX_SECONDS):
                    flush(chunk)
                    chunk = []
            chunk.append(w)
            if w["word"].strip().endswith(("。", "？", "！", "?", "!")):
                flush(chunk)
                chunk = []
        if chunk:
            flush(chunk)
    return cues


def transcribe_to_srt(video: Path, srt: Path, model: str) -> None:
    import mlx_whisper

    print(f"文字起こししています（{model}）…")
    result = mlx_whisper.transcribe(str(video), path_or_hf_repo=model, language="ja",
                                    word_timestamps=True, condition_on_previous_text=False)
    cues = split_into_cues(result["segments"])
    write_srt(cues, srt)
    shutil.copy2(srt, whisper_srt_path(srt))  # AI で直す前の字幕を残しておく
    print(f"   {len(cues)} 個の字幕 → {srt}")


def whisper_srt_path(srt: Path) -> Path:
    return srt.with_name(f"{srt.stem}_whisper.srt")


Cue = tuple[float, float, str]  # (開始秒, 終了秒, 本文。2行なら \n を含む)


def write_srt(cues: list[Cue], srt: Path) -> None:
    """SRT を書く。既にあるファイル（手で直したかもしれない）は .bak に退避してから。"""
    if srt.exists():
        backup = srt.with_name(srt.name + ".bak")
        shutil.copy2(srt, backup)
        print(f"   前の字幕を {backup.name} に退避しました")
    srt.write_text("".join(f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n\n"
                           for i, (s, e, t) in enumerate(cues, 1)), encoding="utf-8")


def parse_srt(srt: Path) -> list[Cue]:
    """手で直した SRT も読めるよう、ゆるく読む。"""
    def secs(t: str) -> float:
        h, m, s, ms = re.split(r"[:,.]", t.strip())
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000

    cues = []
    text = srt.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = re.match(r"\s*(\S+)\s*-->\s*(\S+)", line)
            if m:
                body = "\n".join(l.strip() for l in lines[i + 1:] if l.strip())
                if body:
                    cues.append((secs(m[1]), secs(m[2]), body))
                break
    return cues


# ショートの字幕の大きさ（文字の高さ px）。長い字幕は 2 行に収まるよう MIN まで小さくする
SUB_FONT, SUB_MIN_FONT, SUB_MARGIN = 72, 54, 60
SUB_LINE_W = SHORT_W - 2 * SUB_MARGIN - 20   # 1 行に使える幅（縁取りの分を少し引く）
NO_BREAK_BEFORE = set("、。，．！？!?）」』〉ー〜～…っゃゅょぁぃぅぇぉッャュョァィゥェォ")
GOOD_BREAK_AFTER = set("、。！？!? 　）」")


def char_w(c: str) -> float:
    """文字の幅（全角を 1 とする）"""
    import unicodedata
    return 1.0 if unicodedata.east_asian_width(c) in "WFA" else 0.55


def is_hira(c: str) -> bool:
    return "ぁ" <= c <= "ゖ"


def wrap_subtitle(text: str) -> tuple[int, str]:
    """日本語はスペースが無く自動で改行されないので、自分で改行する。(文字の大きさ, 改行済みの文) を返す"""
    paras = [p for p in text.split("\n") if p.strip()] or [""]
    widths = [sum(map(char_w, p)) for p in paras]

    def n_lines(w: float, fs: int) -> int:
        return max(1, math.ceil(w * fs / SUB_LINE_W))

    def split(p: str, n: int, prefer_punct: bool, fs: int) -> tuple[list[str], bool]:
        """(行のリスト, すべて言葉の切れ目で切れたか)"""
        cum = [0.0]
        for c in p:
            cum.append(cum[-1] + char_w(c))
        limit = SUB_LINE_W / fs  # 1 行に入る文字数（全角換算）
        cuts, last, clean = [], 0, True
        for k in range(1, n):
            ideal = cum[-1] * k / n
            # 理想の位置に近い切れ目。句読点のあとを優先し、小さい「っ」や「ー」の前では切らない
            cands = [i for i in range(last + 1, len(p)) if p[i] not in NO_BREAK_BEFORE]
            # 切ったあと、この行も残りの行も幅に収まる切れ目だけにする
            cands = [i for i in cands if cum[i] - cum[last] <= limit
                     and cum[-1] - cum[i] <= (n - k) * limit] or cands
            if not cands:
                break
            near = [i for i in cands if prefer_punct and abs(cum[i] - ideal) <= 3]
            punct = [i for i in near if p[i - 1] in GOOD_BREAK_AFTER and abs(cum[i] - ideal) <= 2]
            # ひらがな → 漢字・カタカナ に変わるところは、たいてい言葉の切れ目（「感じてる｜辛さ」）
            shift = [i for i in near if is_hira(p[i - 1]) and not is_hira(p[i]) and p[i].isalpha()]
            clean = clean and bool(punct or shift)
            i = min(punct or shift or cands, key=lambda i: abs(cum[i] - ideal))
            cuts.append(i)
            last = i
        return [p[a:b].strip() for a, b in zip([0] + cuts, cuts + [len(p)])], clean

    def wrap(fs: int, prefer_punct: bool) -> tuple[list[str], bool]:
        lines, clean = [], True
        for p, w in zip(paras, widths):
            ls, c = split(p, n_lines(w, fs), prefer_punct, fs)
            lines += ls
            clean = clean and c
        return lines, clean

    def fits(lines: list[str], fs: int) -> bool:
        return all(sum(map(char_w, l)) * fs <= SUB_LINE_W for l in lines)

    fs = SUB_FONT
    while fs > SUB_MIN_FONT and sum(n_lines(w, fs) for w in widths) > 2:
        fs -= 2
    # 言葉の切れ目で切れるなら、文字を少し（最大 8px）小さくしてでもそうする
    for f in range(fs, max(SUB_MIN_FONT, fs - 8) - 1, -2):
        lines, clean = wrap(f, True)
        if clean and fits(lines, f) and len(lines) <= 2:
            return f, "\n".join(l for l in lines if l)
    while True:
        for prefer_punct in (True, False):
            lines, _ = wrap(fs, prefer_punct)
            if fits(lines, fs):
                return fs, "\n".join(l for l in lines if l)
        if fs <= SUB_MIN_FONT - 10:  # どうしても入らないときは、そのまま（まず起きない）
            return fs, "\n".join(l for l in lines if l)
        fs -= 2


def write_ass(cues: list[Cue], ass: Path, margin_v: int) -> None:
    """margin_v: 画面の下端から字幕の下端までの高さ（px）"""
    def ass_time(t: float) -> str:
        cs = round(t * 100)
        return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"

    def ass_text(t: str) -> str:
        fs, wrapped = wrap_subtitle(t)
        body = wrapped.replace("{", "｛").replace("}", "｝").replace("\n", "\\N")
        return body if fs == SUB_FONT else f"{{\\fs{fs}}}{body}"

    style = (f"Style: Default,Hiragino Sans,{SUB_FONT},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
             f"1,0,0,0,100,100,0,0,1,6,0,2,{SUB_MARGIN},{SUB_MARGIN},{margin_v},1")
    events = "\n".join(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Default,,0,0,0,,{ass_text(t)}"
                       for s, e, t in cues)
    ass.write_text(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {SHORT_W}
PlayResY: {SHORT_H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
{events}
""", encoding="utf-8")


# ---------------------------------------------------------------- AI（OpenAI）
def ask_openai(model: str, system: str, user: str, name: str, schema: dict) -> dict:
    from openai import OpenAI

    res = OpenAI().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": name, "strict": True, "schema": schema}})
    msg = res.choices[0].message
    if msg.refusal:
        raise RuntimeError(f"AI が回答を断りました: {msg.refusal}")
    return json.loads(msg.content)


ENV_FILE = Path(__file__).with_name(".env")
ENV_PLACEHOLDER = "ここにキーを貼る"


def load_env() -> None:
    """スクリプトと同じフォルダの .env を読む（すでに設定されている環境変数が優先）。"""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        if value and value != ENV_PLACEHOLDER and not os.environ.get(key):
            os.environ[key] = value


def load_context(src: Path) -> str:
    """AI に伝える作品情報。<動画名>_作品情報.txt → 作品情報.txt の順に探す。"""
    for f in (src.with_name(f"{src.stem}_作品情報.txt"), Path(__file__).with_name("作品情報.txt")):
        if f.is_file():
            print(f"作品情報: {f.name}")
            return "\n".join(l for l in f.read_text(encoding="utf-8").splitlines()
                             if not l.lstrip().startswith("#")).strip()
    return ""


def require_openai_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit(f"OpenAI の API キーが設定されていません。\n"
                 f"{ENV_FILE} を開いて、OPENAI_API_KEY= のあとにキーを貼ってください。")
    if os.environ.get("OPENAI_BASE_URL"):  # OpenAI ライブラリがこの環境変数を自動で使う
        print(f"接続先: {os.environ['OPENAI_BASE_URL']}")


def fmt_mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60:02}:{t % 60:02}"


FIX_SYSTEM = """あなたはゲーム実況動画の字幕編集者です。
音声認識（Whisper）で自動作成した字幕を、視聴者が読みやすい字幕に直してください。

ルール:
- 聞き間違い・変換ミスを、前後の文脈から正しい言葉に直す。固有名詞は【作品情報】を優先する
- 「えーっと」「あのー」「えー」などのつなぎ言葉や言い直しは消す。それだけの字幕は text を空文字にする
- 途中で切れた文は、隣の字幕とまとめてよい（連続する最大3つまで。まとめた後は全角32文字以内）
- 話し手の口調・感情表現（「やばい」「うわっ」「えっ」など）は残す。意味を足したり、要約したりしない
- 文末の「。」は付けない。「？」「！」は必要なら付ける
- 入力のすべての番号を、順番どおりにちょうど1回ずつ、どれかの ids に含める"""

FIX_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["lines"],
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["ids", "text"],
        "properties": {"ids": {"type": "array", "items": {"type": "integer"}},
                       "text": {"type": "string"}}}}},
}
FIX_BATCH = 80


def ai_fix_srt(srt: Path, model: str, context: str) -> None:
    """今の字幕（手で直したものでもよい）を AI で直す。"""
    import openai

    cues = parse_srt(srt)
    print(f"AI で字幕を整えています（{model}、{len(cues)} 個）…")

    fixed: list[Cue] = []
    for b in range(0, len(cues), FIX_BATCH):
        ids = list(range(b, min(b + FIX_BATCH, len(cues))))
        prev = "\n".join(t.replace("\n", " ") for _, _, t in fixed[-5:]) or "なし"
        user = (f"【作品情報】\n{context or 'なし'}\n\n"
                f"【直前の字幕（参考。出力しない）】\n{prev}\n\n【直す字幕】\n"
                + "\n".join(f"{i}: {cues[i][2].replace(chr(10), ' ')}" for i in ids))
        for attempt in range(2):
            try:
                lines = ask_openai(model, FIX_SYSTEM, user, "subtitles", FIX_SCHEMA)["lines"]
                got = [i for line in lines for i in line["ids"]]
                if got != ids or any(not 1 <= len(l["ids"]) <= 4 for l in lines):
                    raise ValueError("字幕の番号が入力と合いません")
                break
            except (openai.AuthenticationError, openai.PermissionDeniedError,
                    openai.NotFoundError, openai.BadRequestError):
                raise  # キーやモデル名の間違いは、続けても直らないので止める
            except Exception as e:  # 2回だめならこの区切りは Whisper のまま
                print(f"   {ids[0] + 1}〜{ids[-1] + 1} 番: {e}" + ("（やり直します）" if attempt == 0 else "（元のまま残します）"))
                lines = [{"ids": [i], "text": cues[i][2]} for i in ids] if attempt else None
        for line in lines:
            text = line["text"].strip()
            if text:
                fixed.append((cues[line["ids"][0]][0], cues[line["ids"][-1]][1], text))
        print(f"   {ids[-1] + 1}/{len(cues)}")

    write_srt(fixed, srt)
    print(f"   {len(cues)} → {len(fixed)} 個の字幕 → {srt.name}")


EMOTIONS = ["アツい", "面白い", "悲しい", "感動", "怖い", "驚き", "かわいい", "その他"]

HIGHLIGHT_SYSTEM = f"""あなたはゲーム実況のショート動画の編集者です。
字幕（話した内容と時刻）から、視聴者の感情が大きく動きそうで、ショート動画として切り抜く価値がある場面を探してください。

ルール:
- 候補は 3〜10 個。良いものから順に並べる
- 1 つの候補は 15〜60 秒。前後の流れが分かるよう、盛り上がりの少し前から始めて、オチや反応のあとで終わる
- 感情は {"・".join(EMOTIONS)} から選ぶ
- 「(声大)」は声が大きかった字幕。叫び・驚き・笑いのヒントにする
- 時刻は字幕に書かれた秒数をそのまま使う
- reason には、なぜ盛り上がるかを1〜2文で書く。quote にはその場面を代表するセリフを1つ書く
- score は 1〜5（5 が一番切り抜きたい）"""

HIGHLIGHT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["highlights"],
    "properties": {"highlights": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["start", "end", "emotion", "score", "reason", "quote"],
        "properties": {"start": {"type": "number"}, "end": {"type": "number"},
                       "emotion": {"type": "string", "enum": EMOTIONS},
                       "score": {"type": "integer"},
                       "reason": {"type": "string"}, "quote": {"type": "string"}}}}},
}


def loud_flags(video: Path, cues: list[Cue]) -> list[bool]:
    """字幕ごとの声の大きさを測り、上位 15% を「声大」とする。"""
    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(wav)], check=True)
        audio, sr = sf.read(wav, dtype="float32")
    db = [20 * np.log10(np.sqrt(np.mean(audio[int(s * sr):max(int(e * sr), int(s * sr) + 1)] ** 2)) + 1e-9)
          for s, e, _ in cues]
    if not db:
        return []
    limit = np.percentile(db, 85)
    return [d >= limit for d in db]


def suggest_highlights(video: Path, srt: Path, out: Path, model: str, context: str,
                       segs_file: Path) -> None:
    cues = parse_srt(srt)
    if not cues:
        sys.exit(f"字幕が空です: {srt}")
    print(f"盛り上がりそうな場面を探しています（{model}）…")
    loud = loud_flags(video, cues)
    user = (f"【作品情報】\n{context or 'なし'}\n\n【字幕】\n"
            + "\n".join(f"[{s:.1f}-{e:.1f}]{' (声大)' if l else ''} {t.replace(chr(10), ' ')}"
                        for (s, e, t), l in zip(cues, loud)))
    hs = ask_openai(model, HIGHLIGHT_SYSTEM, user, "highlights", HIGHLIGHT_SCHEMA)["highlights"]

    segs = json.loads(segs_file.read_text()) if segs_file.exists() else None
    end_all = cues[-1][1]
    items = []
    for h in hs:
        st, en = max(0.0, h["start"]), min(end_all, h["end"])
        if en <= st:
            continue
        items.append({
            "作る": True,
            "感情": h["emotion"],
            "おすすめ度": max(1, min(5, h["score"])),
            "開始": fmt_edit_time(st),
            "終了": fmt_edit_time(en),
            "元の動画（参考）": (f"{fmt_mmss(to_original_time(st, segs))}〜"
                           f"{fmt_mmss(to_original_time(en, segs))}") if segs else "",
            "理由": h["reason"],
            "セリフ": h["quote"],
        })
    if out.exists():
        backup = out.with_name(out.name + ".bak")
        shutil.copy2(out, backup)
        print(f"   前の候補を {backup.name} に退避しました")
    out.write_text(json.dumps({"説明": HIGHLIGHT_NOTE, "候補": items}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    for n, it in enumerate(items, 1):
        print(f"   {n}. {it['感情']} {'★' * it['おすすめ度']}  {it['開始']}〜{it['終了']}  {it['セリフ']}")
    print(f"   → {out}")


HIGHLIGHT_NOTE = ("開始・終了は「声のみ動画」の時刻（分:秒）。直したら make_clips.py でショートを作れます。"
                  "作らない候補は「作る」を false にするか、消してください。")


def fmt_edit_time(t: float) -> str:
    """JSON に書く、人が直しやすい時刻（分:秒.小数1桁）"""
    m, sec = divmod(round(t, 1), 60)
    return f"{int(m):02}:{sec:04.1f}"


def parse_edit_time(v) -> float:
    """「04:07.5」「1:02:03」「247.5」のどれでも秒にする"""
    if isinstance(v, (int, float)):
        return float(v)
    total = 0.0
    for part in str(v).strip().replace("：", ":").split(":"):
        total = total * 60 + float(part)
    return total


# ---------------------------------------------------------------- ショート
def clip_cues(cues: list[Cue], start: float, end: float) -> list[Cue]:
    """start〜end の範囲の字幕を取り出し、start を 0 秒とした時刻にする。"""
    return [(round(max(s, start) - start, 3), round(min(e, end) - start, 3), t)
            for s, e, t in cues if e > start and s < end]


def make_short(video: Path, out: Path, avatar: tuple[float, float, float, float],
               cues: list[Cue], start: float = 0.0, end: float | None = None) -> None:
    """縦型ショートを作る。start / end（声のみ動画の秒）を指定すると、その部分だけ切り出す。
    cues の時刻は、できあがるショートの頭を 0 秒としたもの。"""
    if not FFMPEG_FULL.exists():
        sys.exit("字幕の焼き付けには ffmpeg-full が必要です。\n"
                 "ターミナルで `brew install ffmpeg-full` を実行してから、もう一度試してください。")

    x, y, w, h = avatar
    vw, vh = video_size(video)
    # 上段: ゲーム画面の横幅 GAME_WIDTH_RATIO を切り出して横幅いっぱいに。女の子の端が入らないよう左に寄せる
    cw = min(vw, round(vw * GAME_WIDTH_RATIO / 2) * 2)
    cx = max(0, min((vw - cw) // 2, int(vw * x) - cw))
    game_h = min(TOP_H, round(SHORT_W * vh / cw / 2) * 2)
    game_y = round((TOP_H - game_h) * 0.35 / 2) * 2   # 余白は上を少なめ、下（字幕を置く）を多めに
    # 字幕: ゲーム画面の下の余白の中央あたり（2 行ぶんの高さを見込む）
    pad_below = TOP_H - game_y - game_h
    margin_v = BOTTOM_H + max(20, int((pad_below - SUB_FONT * 2.4) / 2))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        graph = (
            "[0:v]split=4[a][t][b][c];"
            # 上段: ぼかしたゲーム画面の上に、切り出したゲーム画面
            f"[t]scale={SHORT_W}:{TOP_H}:force_original_aspect_ratio=increase,"
            f"crop={SHORT_W}:{TOP_H},boxblur=20:2,setsar=1[tbg];"
            f"[a]crop={cw}:{vh}:{cx}:0,scale={SHORT_W}:{game_h},setsar=1[game];"
            f"[tbg][game]overlay=0:{game_y}[top];"
            # 下段の背景: ゲーム画面をぼかしたもの
            f"[b]scale={SHORT_W}:{BOTTOM_H}:force_original_aspect_ratio=increase,"
            f"crop={SHORT_W}:{BOTTOM_H},boxblur=20:2,setsar=1[bg];"
            # 下段: 女の子を拡大
            f"[c]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},"
            f"scale={SHORT_W}:{BOTTOM_H}:force_original_aspect_ratio=decrease,setsar=1[av];"
            "[bg][av]overlay=(W-w)/2:(H-h)/2[bot];"
            "[top][bot]vstack"
        )
        ass = tmp / "sub.ass"
        write_ass(cues, ass, margin_v)
        graph += f",ass=filename={ass},format=yuv420p[v]"
        script = tmp / "graph.txt"
        script.write_text(graph)

        clip = ["-ss", f"{start:.3f}"] + (["-t", f"{end - start:.3f}"] if end is not None else [])
        audio = ["-c:a", "aac", "-b:a", "192k"] if start or end is not None else ["-c:a", "copy"]
        print(f"縦型ショートを書き出しています… {out.name}")
        subprocess.run([str(FFMPEG_FULL), "-hide_banner", "-loglevel", "error", "-stats", "-y",
                        *clip, "-i", str(video), "-/filter_complex", str(script),
                        "-map", "[v]", "-map", "0:a:0",
                        "-c:v", "h264_videotoolbox", "-b:v", "8M", *audio,
                        "-movflags", "+faststart", str(out)], check=True)
    print(f"   → {out}")


# ---------------------------------------------------------------- メイン
def main() -> None:
    p = argparse.ArgumentParser(
        description="声のある部分だけの動画・AI で整えた字幕・盛り上がり候補・縦型ショートを作る")
    p.add_argument("input", type=Path, help="元の動画ファイル")
    args = p.parse_args()
    load_env()

    src: Path = args.input
    voice = src.with_name(f"{src.stem}_声のみ.mp4")
    main_video = src.with_name(f"{src.stem}_本編.mp4")
    srt = full_srt_path(src)
    short = src.with_name(f"{src.stem}_ショート.mp4")
    highlights = highlights_path(src)

    if not FFMPEG_FULL.exists():
        sys.exit("字幕の焼き付けには ffmpeg-full が必要です。\n"
                 "ターミナルで `brew install ffmpeg-full` を実行してから、もう一度試してください。")

    if not src.exists():
        sys.exit(f"ファイルが見つかりません: {src}")
    if src.stem.endswith("_声のみ"):
        sys.exit("「_声のみ」の動画ではなく、元の動画を指定してください。")
    require_openai_key()  # 長いカットと文字起こしのあとで止まらないよう、先に確かめる
    model = os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
    context = load_context(src)
    work_dir(src).mkdir(exist_ok=True)

    extract_voice(src, voice, main_video)
    transcribe_to_srt(voice, srt, WHISPER_MODEL)
    ai_fix_srt(srt, model, context)
    suggest_highlights(voice, srt, highlights, model, context, segments_path(src))
    make_short(voice, short, AVATAR_BOX, parse_srt(srt))
    print("完了")


if __name__ == "__main__":
    main()
