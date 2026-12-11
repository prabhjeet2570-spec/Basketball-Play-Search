import argparse
import json
import re
from pathlib import Path

from .commentary import SEGMENT, transcript
from .generation import generate

JSON_FENCE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", re.DOTALL | re.IGNORECASE)


def parse_plays(completion, offsets):
    text = completion.strip()
    fenced = JSON_FENCE.fullmatch(text)
    plays = json.loads(fenced[1] if fenced else text)
    if not isinstance(plays, list):
        raise ValueError("Expected a JSON array")
    for play in plays:
        fields = ("timestamp", "key_player", "play_type", "description")
        if not isinstance(play, dict) or any(
            not isinstance(play.get(field), str) or not play[field].strip()
            for field in fields
        ):
            raise ValueError("Invalid play fields")
        timestamp = play["timestamp"]
        if timestamp not in offsets:
            raise ValueError(f"Timestamp outside source segments: {timestamp}")
        play["timestamp"] = offsets[timestamp]
    return plays


def extract_play(offset):
    for line in transcript().splitlines():
        match = SEGMENT.match(line)
        if match and match[1] == offset:
            start, end = match.groups()
            break
    else:
        raise ValueError(f"No transcript segment starts at {offset}")
    messages = [{"role": "user", "content": (
        "Extract the decisive basketball event explicitly described in each supplied segment. "
        "Prefer a whistle or foul call over the action that led to it. "
        "Return only a JSON array with string fields timestamp, key_player, play_type and description. "
        "Use the exact start offset of a source segment. Return [] if there are no clear events.\n\n"
        + line
    )}]
    return parse_plays(generate(messages, max_new_tokens=500), {start: start, f"{start} - {end}": start})


def main():
    parser = argparse.ArgumentParser(description="Extract a play from a broadcast transcript segment.")
    parser.add_argument("offset", help="Start timestamp as shown in the transcript")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    result = json.dumps(extract_play(args.offset), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
