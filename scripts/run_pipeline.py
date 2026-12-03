# full rough pipeline: video -> detector -> hand on shelf moments -> frames -> gemini -> results
# usage: python scripts/run_pipeline.py --video data/test.mp4
#        python scripts/run_pipeline.py --video data/test.mp4 --no-llm   (just find the moments, no api calls)
# saves runs/<video>/cases.jsonl

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shelfsentinel.frames import get_keyframes, reach_window
from shelfsentinel.llm.provider_manager import ProviderManager
from shelfsentinel.llm.provider_status import ProviderStatus
from shelfsentinel.perception.detector import PoseDetector
from shelfsentinel.perception.events import ShelfEventDetector
from shelfsentinel.perception.zones import load_zones
from shelfsentinel.privacy.blur import blur_faces

PROMPT = (
    "These are {n} frames from a store camera, in order, taken at {times} seconds. "
    "They start when a person reaches into the shelf and continue for a few seconds after their hand leaves it. "
    "Focus on the person whose hand is at the shelf. "
    "Describe only what their hands do with items (picking up, putting back, putting in pocket or bag). "
    "Do not describe or guess who the person is. "
    'Answer as JSON: {{"hands": "...", "item_taken": true/false, "item_hidden": true/false, "clear_view": true/false}}'
)


def find_shelf_moments(
    detector,
    video_path,
    shelf,
    fps,
    counter_polygon=None,
    exit_polygon=None,
    min_frames=3,
    cooldown=3.0,
    one_person=False,
):
    event_detector = ShelfEventDetector(
        shelf,
        counter_polygon=counter_polygon,
        exit_polygon=exit_polygon,
        min_frames=min_frames,
        suppression_seconds=cooldown,
    )
    moments = []
    t = 0.0

    def add(event):
        moment = dict(event)
        moment["t"] = round(event["timestamp"], 2)
        moments.append(moment)
        print(f"{moment['t']:6.1f}s  track {moment['track_id']} {moment['event']} llm_call={moment['llm_call']}")

    for frame, result in enumerate(detector.track(video_path)):
        t = frame / fps
        people = detector.get_people(result, t)
        if one_person:
            people = main_person(people)
        for event in event_detector.process_frame(people, round(t, 3)):
            add(event)

        if frame % 300 == 0:
            print(f"... {t:.0f}s")

    for event in event_detector.finish(round(t, 3)):  # someone left right before the video ended
        add(event)
    return moments


def main_person(people):
    """the biggest person in view, always as track 1, so tracker id switches dont split one visit
    into many (same as live mode). only for videos with one person in them"""
    if not people:
        return []
    person = max(people, key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))
    person.track_id = 1
    return [person]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--zones", default="configs/zones.yaml")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--max-calls", type=int, default=5, help="max gemini calls per run, to save quota")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--one-person", action="store_true", help="only one person in the video (like live recordings)")
    parser.add_argument("--delay", type=float, default=13, help="seconds between gemini calls (free tier is 5 per minute)")
    args = parser.parse_args()

    zones = load_zones(args.zones)
    if "shelf" not in zones:
        sys.exit(f"no shelf zone in {args.zones}, run draw_zones.py first")

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    print("finding events:")
    moments = find_shelf_moments(
        PoseDetector(),
        args.video,
        zones["shelf"],
        fps,
        counter_polygon=zones.get("counter"),
        exit_polygon=zones.get("exit"),
        one_person=args.one_person,
    )
    print(f"found {len(moments)} moments\n")

    out_dir = Path(args.out) / Path(args.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "cases.jsonl"

    provider_manager = None
    if not args.no_llm:
        from dotenv import load_dotenv
        load_dotenv()

        from shelfsentinel.llm.gemini import Gemini
        providers = [
            ProviderStatus("gemini" if i == 0 else f"gemini-{model}", Gemini(model=model))
            for i, model in enumerate(Gemini.configured_models())
        ]
        if os.getenv("GROQ_API_KEY"):
            from shelfsentinel.llm.groq_api import GroqApi
            providers.append(ProviderStatus("groq", GroqApi(schema_mode="legacy")))
        provider_manager = ProviderManager(providers)


    print("2) asking llm" if provider_manager else "2) skipping gemini (--no-llm)")

    with open(out_file, "w") as f:
        for i, m in enumerate(moments):
            case = dict(m)
            t0, t1 = reach_window(moments, i)
            frames = get_keyframes(args.video, t0, t1, n=5)
            case["frame_times"] = [ft for ft, _ in frames]

            if provider_manager and m["llm_call"]:
                case["llm"] = ""
                prompt = PROMPT.format(n=len(frames), times=case["frame_times"])
                case["llm"] = provider_manager.ask_with_images(prompt,
                                                     [fr for _, fr in frames])
                print(f"{m['t']:6.1f}s  track {m['track_id']}  ->  {case.get('llm')}")


            f.write(json.dumps(case) + "\n")

    print(f"\ndone, saved to {out_file}")


if __name__ == "__main__":
    main()
