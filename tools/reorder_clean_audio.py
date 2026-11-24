#!/usr/bin/env python3
"""Reorder the audio tracks in already-processed tEODor CLEAN files.

CLEAN files produced between 2026-10-29 (commit 41549df) and the ce934d6 fix
have the defused track FIRST and marked default, with the originals after it.
This rewrites them to the current convention:

    [originals in source order, defused inserted after the first English
     original, remaining originals]   -- original is default, defused is not

The default track follows the same rule defuse.py uses: the English original
when the show/movie was originally English (looked up in Sonarr/Radarr), else
the first original track.

Streams are copied, never re-encoded. Each file is written to a staging
directory on the same filesystem, verified, then swapped in. The original is
left untouched if anything fails. Safe to re-run: files already in the new
order are skipped.

Usage:
    reorder_clean_audio.py                 # scan the library and fix everything
    reorder_clean_audio.py --dry-run       # show what would change
    reorder_clean_audio.py --limit 3       # first 3 only
    reorder_clean_audio.py --targets FILE  # explicit list instead of scanning
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from teodor import defuse as _defuse_mod  # noqa: E402
from teodor.defuse import is_english_original  # noqa: E402

# is_english_original fetches the full Sonarr/Radarr catalog per call; cache it
# so a whole-library run makes two requests instead of one per file.
_orig_fetch = _defuse_mod._fetch_arr_records
_cache = {}


def _cached_fetch(url, api_key, endpoint):
    key = (url, endpoint)
    if key not in _cache:
        _cache[key] = _orig_fetch(url, api_key, endpoint)
    return _cache[key]


_defuse_mod._fetch_arr_records = _cached_fetch

ROOTS = ['/srv/plex-storage/plex/tv', '/srv/plex-storage/plex/movies']
STAGING = '/srv/plex-storage/.reorder-staging'
REPORT = os.path.expanduser('~/.local/state/teodor-reorder-report.csv')


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=index,codec_type,codec_name,channels,bit_rate:'
                        'stream_tags=language,title:stream_disposition=default',
                        '-of', 'json', path], capture_output=True, text=True)
    try:
        return json.loads(r.stdout).get('streams', [])
    except json.JSONDecodeError:
        return None


def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'format=duration', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def is_defused(s):
    return 'Defused' in ((s.get('tags') or {}).get('title') or '')


def scan_library():
    """Return paths of CLEAN files whose first audio stream is the defused one."""
    broken = []
    for root in ROOTS:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.endswith('-CLEAN.mkv'):
                    continue
                path = os.path.join(dirpath, f)
                streams = probe(path)
                if streams and len(streams) > 1:
                    audio = [s for s in streams if s['codec_type'] == 'audio']
                    if audio and is_defused(audio[0]):
                        broken.append(path)
    return broken


def plan(path):
    """Return ((map_args, disposition_args, description), None) or (None, reason)."""
    streams = probe(path)
    if streams is None:
        return None, 'probe failed'

    video = [s for s in streams if s['codec_type'] == 'video']
    audio = [s for s in streams if s['codec_type'] == 'audio']
    other = [s for s in streams if s['codec_type'] not in ('video', 'audio')]

    defused = [s for s in audio if is_defused(s)]
    originals = [s for s in audio if not is_defused(s)]
    if len(audio) < 2 or not defused:
        return None, 'nothing to reorder'
    if defused[0] is not audio[0]:
        return None, 'already in the new order'

    anchor = 0
    for i, s in enumerate(originals):
        if ((s.get('tags') or {}).get('language') or '').lower() == 'eng':
            anchor = i
            break

    english_original = is_english_original(path)
    has_eng_original = any(
        ((s.get('tags') or {}).get('language') or '').lower() == 'eng'
        for s in originals)
    default_idx = anchor if (english_original and has_eng_original) else 0

    map_args = []
    for s in video:
        map_args += ['-map', f"0:{s['index']}"]
    defused_out = None
    for i, s in enumerate(originals):
        map_args += ['-map', f"0:{s['index']}"]
        if i == anchor:
            map_args += ['-map', f"0:{defused[0]['index']}"]
            defused_out = anchor + 1
    for s in other:
        map_args += ['-map', f"0:{s['index']}"]

    out_ordinal = lambda i: i if i <= anchor else i + 1  # noqa: E731

    disposition_args = []
    for i in range(len(originals)):
        disposition_args += ['-disposition:a:%d' % out_ordinal(i),
                             '+default' if i == default_idx else '-default']
    disposition_args += ['-disposition:a:%d' % defused_out, '-default']

    desc = (f"orig({len(originals)}) default=a:{out_ordinal(default_idx)} "
            f"defused->a:{defused_out} english_original={english_original}")
    return (map_args, disposition_args, desc), None


def verify(old_path, new_path):
    o, n = probe(old_path), probe(new_path)
    if o is None:
        return 'original unreadable'
    if n is None:
        return 'new file unreadable'
    oa = [s for s in o if s['codec_type'] == 'audio']
    na = [s for s in n if s['codec_type'] == 'audio']
    if len(oa) != len(na):
        return f'audio count {len(oa)} -> {len(na)}'
    ov = len([s for s in o if s['codec_type'] == 'video'])
    nv = len([s for s in n if s['codec_type'] == 'video'])
    if ov != nv:
        return f'video count {ov} -> {nv}'

    def key(s):
        return (s['codec_name'] or '',
                (s.get('tags') or {}).get('language') or '',
                (s.get('tags') or {}).get('title') or '')
    if sorted(map(key, oa)) != sorted(map(key, na)):
        return 'audio stream set changed'
    defaults = [s for s in na if s['disposition']['default']]
    if len(defaults) != 1:
        return f'{len(defaults)} default audio tracks'
    if is_defused(defaults[0]):
        return 'defused track is default'
    if duration(new_path) < duration(old_path) - 1.0:
        return 'duration shrank'
    audio_of_new = [s for s in n if s['codec_type'] == 'audio']
    if audio_of_new and is_defused(audio_of_new[0]):
        return 'defused still first'

    # Decode a few seconds and compare messages with the original. Stream copies
    # inherit the source's timestamp quirks (e.g. "non monotonically increasing
    # dts"), so only messages the ORIGINAL did not produce count as damage.
    def decode_msgs(path):
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-t', '5',
                            '-f', 'null', '-'], capture_output=True, text=True)
        msgs = set()
        for line in r.stderr.splitlines():
            line = re.sub(r'0x[0-9a-f]+', 'ADDR', line)
            line = re.sub(r'\d+', 'N', line).strip()
            if line:
                msgs.add(line)
        return r.returncode, msgs

    old_rc, old_msgs = decode_msgs(old_path)
    new_rc, new_msgs = decode_msgs(new_path)
    if new_rc != 0:
        return f'decode exited {new_rc}'
    new_only = new_msgs - old_msgs
    if new_only:
        return f'new decode errors: {sorted(new_only)[:2]}'

    # The video is stream-copied, so its packet hash must be identical.
    def video_hash(path):
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v',
                            '-c', 'copy', '-f', 'hash', '-hash', 'md5', '-'],
                           capture_output=True, text=True)
        return r.stdout.strip()

    old_hash, new_hash = video_hash(old_path), video_hash(new_path)
    if not old_hash or not new_hash:
        return 'video hash unavailable'
    if old_hash != new_hash:
        return 'video stream hash changed'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--targets', help='file with one path per line')
    args = ap.parse_args()

    if args.targets:
        with open(args.targets) as fh:
            targets = [l.strip() for l in fh if l.strip()]
    else:
        print('scanning library for CLEAN files with the defused track first...')
        targets = scan_library()
        print(f'found {len(targets)}')
    if args.limit:
        targets = targets[:args.limit]

    os.makedirs(STAGING, exist_ok=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    new_report = not os.path.exists(REPORT)
    report = open(REPORT, 'a', newline='')
    writer = csv.writer(report)
    if new_report:
        writer.writerow(['path', 'status', 'detail', 'seconds'])

    counts = {}
    for i, path in enumerate(targets, 1):
        t0 = time.time()
        name = os.path.basename(path)
        if not os.path.exists(path):
            status, detail = 'missing', ''
        else:
            p, reason = plan(path)
            if p is None:
                status, detail = 'skipped', reason
            elif args.dry_run:
                status, detail = 'dry-run', p[2]
            else:
                map_args, disposition_args, desc = p
                tmp = os.path.join(STAGING, name)
                cmd = (['ffmpeg', '-v', 'error', '-y', '-i', path] + map_args +
                       ['-c', 'copy', '-map_metadata', '0', '-map_chapters', '0']
                       + disposition_args + [tmp])
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    status, detail = 'ffmpeg-failed', r.stderr.strip()[-200:]
                else:
                    problem = verify(path, tmp)
                    if problem:
                        status, detail = 'verify-failed', problem
                    else:
                        os.replace(tmp, path)
                        status, detail = 'fixed', desc
                if os.path.exists(tmp) and status != 'fixed':
                    os.remove(tmp)
        counts[status] = counts.get(status, 0) + 1
        writer.writerow([path, status, detail, f"{time.time()-t0:.1f}"])
        report.flush()
        print(f"[{i}/{len(targets)}] {status:<14} {name[:64]} {detail}", flush=True)

    print()
    print('summary:', counts)
    print('report:', REPORT)
    report.close()


if __name__ == '__main__':
    main()
