#!/usr/bin/env python3
"""Pure-stdlib summary of raw 666-frame output against reference_all.json."""
import array, json, math, sys

FRAMES = 666
OUT_BYTES = 24 * 4
RAW_BYTES = FRAMES * OUT_BYTES

def main():
    if len(sys.argv) != 4:
        print('usage: %s OUTPUT_RAW REFERENCE_ALL_JSON STATS_JSON' % sys.argv[0], file=sys.stderr)
        return 2
    out_path, ref_path, stats_path = sys.argv[1:4]
    with open(out_path, 'rb') as f:
        buf = f.read(RAW_BYTES + 1)
    if len(buf) != RAW_BYTES:
        print('ERROR: raw output size %d != expected %d' % (len(buf), RAW_BYTES), file=sys.stderr)
        return 2
    raw = array.array('f')
    raw.frombytes(buf)
    if sys.byteorder != 'little':
        raw.byteswap()
    with open(ref_path) as f:
        ref = json.load(f)
    with open(stats_path) as f:
        stats = json.load(f)
    frames = ref['frames']
    if len(frames) != FRAMES:
        print('ERROR: reference frames %d != %d' % (len(frames), FRAMES), file=sys.stderr)
        return 2
    nonfinite = sum(1 for v in raw if not math.isfinite(v))
    if nonfinite:
        print('STARRY_SUMMARY nonfinite_values=%d' % nonfinite, flush=True)
        print('ERROR: %d non-finite values in raw output' % nonfinite, file=sys.stderr)
        return 1
    action = stats['action']
    q01 = list(action['q01'][:3])
    q99 = list(action['q99'][:3])
    d = [(q99[c] - q01[c]) if q99[c] != q01[c] else 1e-8 for c in range(3)]

    def denorm_first(idx):
        base = idx * 24
        return [((raw[base + c] + 1.0) / 2.0) * d[c] + q01[c] for c in range(3)]

    def direction(left, right):
        if not (math.isfinite(left) and math.isfinite(right)):
            return 'unknown'
        if abs(left - right) < 1e-6:
            return 'straight'
        return 'right' if left > right else 'left'

    errors = []
    cand_dirs = {'left': 0, 'right': 0, 'straight': 0, 'unknown': 0}
    crit = crit_err = noncrit = noncrit_err = 0
    first_den = []
    first_ref = []
    chunk_abs = 0.0
    chunk_max = 0.0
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
        rows = f['action_chunk']
        if len(rows) != 8 or any(len(row) != 3 for row in rows):
            print('ERROR: invalid action_chunk shape at frame %d' % i, file=sys.stderr)
            return 2
        for k in range(24):
            c = k % 3
            dv = ((raw[i * 24 + k] + 1.0) / 2.0) * d[c] + q01[c]
            diff = abs(dv - rows[k // 3][c])
            chunk_abs += diff
            if diff > chunk_max:
                chunk_max = diff
    correct = FRAMES - len(errors)
    chunk_mae = chunk_abs / (FRAMES * 24)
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
    print('STARRY_SUMMARY cos_norm_mean=%.9f cos_norm_min=%.9f first_step_mae=%.9f first_step_max_abs=%.9f d_bias=%.9f chunk_mae=%.9f chunk_max_abs=%.9f nonfinite_values=%d' % (cos_sum / FRAMES, cos_min, first_mae, first_max, d_bias, chunk_mae, chunk_max, nonfinite), flush=True)
    print('STARRY_SUMMARY error_frames=' + ','.join(errors), flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
