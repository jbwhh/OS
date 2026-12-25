#!/usr/bin/env python3
"""Pure-stdlib summary of raw 666-frame output against reference_all.json."""
import array, json, math, sys

FRAMES = 666
OUT_BYTES = 24 * 4

def main():
    if len(sys.argv) != 4:
        print('usage: %s OUTPUT_RAW REFERENCE_ALL_JSON STATS_JSON' % sys.argv[0], file=sys.stderr)
        return 2
    out_path, ref_path, stats_path = sys.argv[1:4]
    raw = array.array('f')
    with open(out_path, 'rb') as f:
        raw.fromfile(f, FRAMES * 24)
    if sys.byteorder != 'little':
        raw.byteswap()
    ref = json.load(open(ref_path))
    stats = json.loads(open(stats_path).read())
    frames = ref['frames']
    action = stats['action']
    q01 = list(action['q01'][:3])
    q99 = list(action['q99'][:3])
    d = [(q99[c] - q01[c]) if q99[c] != q01[c] else 1e-8 for c in range(3)]

    def denorm_first(idx):
        base = idx * 24
        return [((raw[base + c] + 1.0) / 2.0) * d[c] + q01[c] for c in range(3)]

    def direction(left, right):
        if abs(left - right) < 1e-6:
            return 'straight'
        return 'right' if left > right else 'left'

    errors = []
    cand_dirs = {'left': 0, 'right': 0, 'straight': 0}
    crit = crit_err = noncrit = noncrit_err = 0
    first_den = []
    first_ref = []
    for i, f in enumerate(frames):
        den = denorm_first(i)
        first_den.append(den)
        rf = f['first_step']
        first_ref.append(rf)
        cd = direction(den[0], den[1])
        rd = f['direction']
        cand_dirs[cd] = cand_dirs.get(cd, 0) + 1
        is_crit = abs(rf[0] - rf[1]) < 5e-4
        if is_crit: crit += 1
        else: noncrit += 1
        if cd != rd:
            errors.append(f['frame'])
            if is_crit: crit_err += 1
            else: noncrit_err += 1
    correct = FRAMES - len(errors)
    # first-step error and normalized chunk cosine
    first_abs = 0.0; first_max = 0.0; d_bias = 0.0
    for i in range(FRAMES):
        for c in range(3):
            e = first_den[i][c] - first_ref[i][c]
            first_abs += abs(e)
            first_max = max(first_max, abs(e))
        d_bias += (first_den[i][0] - first_den[i][1]) - (first_ref[i][0] - first_ref[i][1])
    first_mae = first_abs / (FRAMES * 3)
    d_bias /= FRAMES
    # cosine of raw normalized output vs normalized reference chunk
    cos_sum = 0.0; cos_min = 2.0
    for i, f in enumerate(frames):
        a = [raw[i * 24 + j] for j in range(24)]
        r = []
        for row in f['action_chunk']:
            for c in range(3):
                r.append(2.0 * (row[c] - q01[c]) / d[c] - 1.0)
        dot = sum(x * y for x, y in zip(a, r))
        na = math.sqrt(sum(x * x for x in a))
        nr = math.sqrt(sum(y * y for y in r))
        cs = dot / (na * nr) if na and nr else 0.0
        cos_sum += cs
        cos_min = min(cos_min, cs)
    print('STARRY_SUMMARY frames=%d correct=%d errors=%d acc=%.6f' % (FRAMES, correct, len(errors), correct / FRAMES), flush=True)
    print('STARRY_SUMMARY critical_frames=%d critical_errors=%d noncritical_frames=%d noncritical_errors=%d' % (crit, crit_err, noncrit, noncrit_err), flush=True)
    print('STARRY_SUMMARY cand_left=%d cand_right=%d cand_straight=%d ref_left=%d ref_right=%d' % (cand_dirs.get('left', 0), cand_dirs.get('right', 0), cand_dirs.get('straight', 0), sum(1 for f in frames if f['direction'] == 'left'), sum(1 for f in frames if f['direction'] == 'right')), flush=True)
    print('STARRY_SUMMARY cos_norm_mean=%.9f cos_norm_min=%.9f first_step_mae=%.9f first_step_max_abs=%.9f d_bias=%.9f' % (cos_sum / FRAMES, cos_min, first_mae, first_max, d_bias), flush=True)
    print('STARRY_SUMMARY error_frames=' + ','.join(errors), flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
