#!/usr/bin/env python3
"""
Step 1 helper: split the raw capture folder into esca/ and healthy/.

Source filenames look like 2024_0816_HHMMSS_NNN.JPG / .RAW.
Each JPG is paired with the RAW immediately before it (sequence N-1).
The Esca-positive photos are listed in esca_list.txt as "<time> <seq>";
everything else is treated as healthy.

Dry run by default. Pass --apply to actually write the folders.
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


NAME_RE = re.compile(r"^(?P<date>\d{4}_\d{4})_(?P<time>\d{6})_(?P<seq>\d{3})\.(?P<ext>JPG|RAW)$")


def load_photos(srcs):
    """Return ordered photo records across every session folder, plus JPG->RAW pairing.

    Pairing is resolved WITHIN each session: a RAW can only pair with a JPG from
    the same folder, so two sessions can never pair across their boundary.
    """
    if isinstance(srcs, str):
        srcs = [srcs]
    entries = []
    for src in srcs:
        session = os.path.basename(os.path.normpath(src))
        names = sorted(n for n in os.listdir(src) if NAME_RE.match(n))
        for n in names:
            m = NAME_RE.match(n)
            entries.append({
                "name": n, "time": m.group("time"), "seq": int(m.group("seq")),
                "ext": m.group("ext"), "date": m.group("date"),
                "session": session, "dir": src,
            })

    jpgs, pairing, unpaired = [], {}, []
    prev = None
    for e in entries:
        if prev and prev["session"] != e["session"]:
            prev = None                      # never pair across a session boundary
        if e["ext"] == "JPG":
            jpgs.append(e)
            if prev and prev["ext"] == "RAW" and e["seq"] - prev["seq"] == 1:
                pairing[e["name"]] = prev["name"]
            else:
                unpaired.append(e["name"])
        prev = e
    return jpgs, pairing, unpaired


def parse_list(path):
    """Read esca_list.txt -> list of (lineno, time6, seq_int, raw_text)."""
    wanted = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            parts = re.split(r"[\s\-_,]+", text)
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                sys.exit(f"{path}:{lineno}: cannot parse {line.strip()!r} "
                         f"(expected '<time> <seq>')")
            wanted.append((lineno, parts[0].zfill(6), int(parts[1]), text))
    return wanted


def tdiff(a, b):
    """Absolute difference between two HHMMSS strings, in seconds."""
    to_s = lambda t: int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:])
    return abs(to_s(a) - to_s(b))


def resolve(wanted, jpgs):
    """Match each list entry to exactly one JPG.

    The notes were transcribed by hand, so a digit is occasionally off in one
    field. Time is the more distinctive field (6 digits, near-unique), so it
    outranks the 3-digit sequence number, which repeats after each counter reset.
    """
    by_time = defaultdict(list)
    by_seq = defaultdict(list)
    for e in jpgs:
        by_time[e["time"]].append(e)
        by_seq[e["seq"]].append(e)

    resolved, notes, failed, ambiguous = {}, [], [], []
    for lineno, time6, seq, text in wanted:
        exact = [e for e in by_time[time6] if e["seq"] == seq]
        if len(exact) > 1:
            # Two sessions produced the same time AND sequence number. Picking one
            # would silently mislabel a leaf, so refuse and name both files.
            ambiguous.append((lineno, text, [e["name"] for e in exact]))
            continue
        if exact:
            hit, how = exact[0], "exact"
        elif len(by_time[time6]) == 1:
            hit, how = by_time[time6][0], "time matched, seq corrected"
        elif len(by_seq[seq]) == 1:
            hit, how = by_seq[seq][0], "seq matched, time corrected"
        elif by_seq[seq]:
            hit = min(by_seq[seq], key=lambda e: tdiff(e["time"], time6))
            how = "seq matched, nearest time chosen"
        else:
            failed.append((lineno, text))
            continue
        if how != "exact":
            notes.append((lineno, text, hit["name"], how))
        resolved.setdefault(hit["name"], []).append((lineno, text))

    dupes = {n: v for n, v in resolved.items() if len(v) > 1}
    return resolved, notes, failed, dupes, ambiguous


def clone(src, dst):
    """APFS copy-on-write clone; falls back to a normal copy."""
    try:
        subprocess.run(["cp", "-c", src, dst], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        shutil.copy2(src, dst)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+",
                    default=[d for d in (os.path.join(ROOT, "Photo"),
                                         os.path.join(ROOT, "Photo_2"))
                             if os.path.isdir(d)],
                    help="one or more capture-session folders")
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--list", default=os.path.join(here, "esca_list.txt"))
    ap.add_argument("--exclude", default=os.path.join(here, "exclude_list.txt"),
                    help="photos belonging to neither class")
    ap.add_argument("--apply", action="store_true",
                    help="actually write files (default is a dry run)")
    ap.add_argument("--move", action="store_true",
                    help="move instead of copy (destructive; originals are gone)")
    args = ap.parse_args()

    jpgs, pairing, unpaired = load_photos(args.src)
    wanted = parse_list(args.list)
    resolved, notes, failed, dupes, ambiguous = resolve(wanted, jpgs)

    excluded = {}
    if os.path.exists(args.exclude):
        ex_wanted = parse_list(args.exclude)
        excluded, ex_notes, ex_failed, ex_dupes, ex_amb = resolve(ex_wanted, jpgs)
        notes += ex_notes; failed += ex_failed; dupes.update(ex_dupes)
        ambiguous += ex_amb
        both = set(excluded) & set(resolved)
        if both:
            sys.exit("a photo is in both esca_list and exclude_list: " + ", ".join(sorted(both)))

    print("sources           : " + ", ".join(args.src))
    print(f"JPGs found        : {len(jpgs)}")
    print(f"esca_list entries : {len(wanted)}")
    print(f"resolved to       : {len(resolved)} distinct photos")

    if notes:
        print("\nEntries corrected against the folder (check these against your notes):")
        for lineno, text, name, how in notes:
            print(f"  line {lineno}: '{text}' -> {name}   [{how}]")

    if unpaired:
        print(f"\nJPGs with no matching RAW ({len(unpaired)}) - copied without one:")
        for n in unpaired:
            print(f"  {n}")

    if failed:
        print("\nERROR: these list entries match no file:")
        for lineno, text in failed:
            print(f"  line {lineno}: '{text}'")
    if dupes:
        print("\nERROR: these list entries collide on the same photo:")
        for name, hits in dupes.items():
            print(f"  {name} <- " + ", ".join(f"line {l} '{t}'" for l, t in hits))
    if ambiguous:
        print("\nERROR: these entries match more than one photo (two sessions "
              "sharing a time and sequence number):")
        for lineno, text, names in ambiguous:
            print(f"  line {lineno}: '{text}' -> " + ", ".join(names))
    if failed or dupes or ambiguous:
        sys.exit("\nFix esca_list.txt and re-run. Nothing was written.")

    esca = [e for e in jpgs if e["name"] in resolved]
    excl = [e for e in jpgs if e["name"] in excluded]
    healthy = [e for e in jpgs if e["name"] not in resolved and e["name"] not in excluded]
    print(f"\nesca              : {len(esca)} photos")
    print(f"healthy           : {len(healthy)} photos")
    print(f"excluded          : {len(excl)} photos (neither class)")

    if not args.apply:
        print("\nDry run - nothing written. Re-run with --apply to write the folders.")
        return

    verb = "moved" if args.move else "copied"
    rows = []
    for label, group in (("esca", esca), ("healthy", healthy), ("excluded", excl)):
        dst = os.path.join(args.out, label)
        os.makedirs(dst, exist_ok=True)
        for e in group:
            members = [e["name"]]
            if e["name"] in pairing:
                members.append(pairing[e["name"]])
            for name in members:
                s, d = os.path.join(e["dir"], name), os.path.join(dst, name)
                # Skip anything that already lives somewhere in the dataset. A
                # later step may have MOVED a photo out of its class folder
                # (dedup_triples -> setaside_triples/), and re-copying it here
                # would silently undo that and put it back in training.
                if any(os.path.exists(os.path.join(args.out, sub, name))
                       for sub in ("esca", "healthy", "excluded",
                                   "setaside_triples")):
                    continue
                shutil.move(s, d) if args.move else clone(s, d)
            rows.append({
                "label": label, "session": e["session"], "date": e["date"],
                "jpg": e["name"], "raw": pairing.get(e["name"], ""),
                "time": e["time"], "seq": e["seq"],
            })

    manifest = os.path.join(args.out, "manifest.csv")
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "session", "date", "jpg",
                                           "raw", "time", "seq"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n{verb.capitalize()} {len(rows)} photo pairs into {args.out}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
