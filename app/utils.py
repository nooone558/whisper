import subprocess
import os
def download_with_ytdlp(url: str, out_path: str):
    cmd = [
        "yt-dlp",
        "-f", "bv*+ba/b",
        "-S", "res,ext:mp4:m4a",
        "-o", out_path,
        url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0 or not os.path.exists(out_path):
        audio_out = os.path.splitext(out_path)[0] + ".m4a"
        cmd2 = ["yt-dlp", "-f", "ba/b", "-o", audio_out, url]
        proc2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc2.returncode != 0 or not os.path.exists(audio_out):
            raise RuntimeError(f"yt-dlp failed. Output:\n{proc.stdout}\n{proc2.stdout}")
        import ffmpeg 
        (
            ffmpeg
            .input(audio_out)
            .output(out_path)
            .overwrite_output()
            .run(quiet=True)
        )

def safe_filename(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in (".", "_","-")) or "audio.wav"