"""Independent synthetic frame lineage checks; no sensor data or LeRobot weights."""
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import tempfile

FPS = 30
TOL = Fraction(1, 50)  # illustrative 20 ms capture-age limit, not an SDK default


def make_rows(sources, n, episode, revision):
    # Explicit causal hold for pixels, but never treat stale pixels as valid.
    times = [t for t, _ in sources]
    assert all(a < b for a, b in zip(times, times[1:]))
    rows = []
    for k in range(n):
        t = Fraction(k, FPS)
        i = bisect_right(times, t) - 1
        if i < 0:
            raise ValueError('no past source frame')
        age = t - times[i]
        rows.append(dict(index=k, episode=episode, revision=revision,
                         source_id=sources[i][1], source_time=times[i],
                         grid_time=t, valid=age <= TOL,
                         repeated=bool(rows and rows[-1]['source_id'] == sources[i][1])))
    return rows


def join_checked(rows, labels):
    keys = ('episode', 'index', 'revision', 'source_id')
    key = lambda r: tuple(r[k] for k in keys)
    lookup = {key(r): r for r in labels}
    if len(lookup) != len(labels) or set(lookup) != {key(r) for r in rows}:
        raise ValueError('missing, duplicate, or stale lineage key')
    return [lookup[key(r)] for r in rows]


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('expected rejection')


def codec_test(rows):
    # Encode a tiny lossless RGB clip with a source ID in every pixel.
    # CFR PTS alone cannot distinguish a repeated source frame from a fresh one.
    w = h = 16
    size = w * h * 3
    raw = b''.join(bytes([r['source_id']]) * size for r in rows)
    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / 'fixture.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pixel_format',
                        'rgb24', '-video_size', '16x16', '-framerate', '30', '-i', '-',
                        '-c:v', 'libx264rgb', '-crf', '0', '-y', path], input=raw, check=True)
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
            '-select_streams', 'v:0', '-show_frames', '-show_streams',
            '-show_entries', 'frame=pts:stream=time_base', '-of', 'json', path]))
        base = Fraction(probe['streams'][0]['time_base'])
        pts = [int(f['pts']) * base for f in probe['frames']]
        assert pts == [r['grid_time'] for r in rows]
        decoded = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path,
                                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
        assert decoded == raw
        print('PASS actual CFR MP4 PTS and lossless pixel IDs:', [decoded[i] for i in range(0, len(decoded), size)])


def main():
    src = [(Fraction(k, FPS), 10 + k) for k in (0, 1, 3, 4)]
    rows = make_rows(src, 5, 'clip-A', 'v1')
    assert [r['source_id'] for r in rows] == [10, 11, 11, 13, 14]
    assert [r['valid'] for r in rows] == [True, True, False, True, True]
    assert rows[2]['repeated'] and rows[2]['grid_time'] - rows[2]['source_time'] == Fraction(1, FPS)
    print('PASS exact grid and stale hold rejection; physical coverage 4/5')
    labels = [dict(r, annotation=1) for r in reversed(rows)]
    assert [r['index'] for r in join_checked(rows, labels)] == list(range(5))
    reject(lambda: join_checked(rows, labels + labels[:1]))
    reject(lambda: join_checked(rows, [dict(r, revision='v0') for r in labels]))
    reject(lambda: join_checked(rows, [dict(r, episode='clip-B') for r in labels]))
    reject(lambda: join_checked(rows, [dict(r, source_id=99) if r['index']==2 else r for r in labels]))
    print('PASS index reorder, duplicate, stale revision, cross-episode and source swap checks')
    codec_test(rows)
    print('PASS ALL: EGO video lineage synthetic contracts')


if __name__ == '__main__':
    main()
