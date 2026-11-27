"""Download what the demo needs from SoccerTrack v2 (Scott et al. 2025, CC BY 4.0) on Hugging Face.

The dataset is gated: accept its terms at https://huggingface.co/datasets/atomscott/soccertrack-v2 and log in
once (`huggingface-cli login`, or set HF_TOKEN). Then:

    python demo/download_soccertrack.py --match 128057             # tracking + labels, about 230 MB
    python demo/download_soccertrack.py --match 128057 --video     # + first-half panoramic video, about 3.3 GB

Files land in data_external/soccertrack/ with the dataset's own layout (raw/, ball/, videos/), which is what
training/external.py and the demo scripts read.
"""

import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "atomscott/soccertrack-v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="128057")
    ap.add_argument("--video", action="store_true", help="also the first-half panoramic video (for make_video.py)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data_external", "soccertrack"))
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download

    m = args.match
    files = [f"raw/{m}/{m}_tracker_box_data.xml", f"raw/{m}/{m}_tracker_box_metadata.xml",
             f"ball/{m}_1st_ball.npz", f"ball/{m}_2nd_ball.npz"]
    if args.video:
        files.append(f"videos/{m}/{m}_panorama_1st_half.mp4")
    for f in files:
        print("downloading", f, flush=True)
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.out)
    print("done:", args.out)


if __name__ == "__main__":
    main()
