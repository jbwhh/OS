#!/usr/bin/env python3
"""Stream 666 preprocessed ACT inputs through cviruntime on StarryOS (model loaded once)."""
import ctypes, os, sys, time

IMAGE_BYTES = 3 * 224 * 224 * 4
STATE_BYTES = 2 * 4
FRAME_BYTES = IMAGE_BYTES + STATE_BYTES
OUT_BYTES = 24 * 4

class CVI_SHAPE(ctypes.Structure):
    _fields_ = [('dim', ctypes.c_int32 * 6), ('dim_size', ctypes.c_size_t)]

class CVI_TENSOR(ctypes.Structure):
    _fields_ = [
        ('name', ctypes.c_char_p),
        ('shape', CVI_SHAPE),
        ('fmt', ctypes.c_int),
        ('count', ctypes.c_size_t),
        ('mem_size', ctypes.c_size_t),
        ('sys_mem', ctypes.POINTER(ctypes.c_uint8)),
        ('paddr', ctypes.c_uint64),
        ('mem_type', ctypes.c_int),
        ('qscale', ctypes.c_float),
        ('zero_point', ctypes.c_int),
        ('pixel_format', ctypes.c_int),
        ('aligned', ctypes.c_bool),
        ('mean', ctypes.c_float * 3),
        ('scale', ctypes.c_float * 3),
        ('owner', ctypes.c_void_p),
        ('reserved', ctypes.c_char * 32),
    ]

assert ctypes.sizeof(CVI_TENSOR) == 168
lib = ctypes.CDLL('/usr/bin/lib/libcviruntime.so')
lib.CVI_NN_RegisterModel.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.CVI_NN_RegisterModel.restype = ctypes.c_int
lib.CVI_NN_GetInputOutputTensors.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(CVI_TENSOR)), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.POINTER(CVI_TENSOR)), ctypes.POINTER(ctypes.c_int32)]
lib.CVI_NN_GetInputOutputTensors.restype = ctypes.c_int
lib.CVI_NN_Forward.argtypes = [ctypes.c_void_p, ctypes.POINTER(CVI_TENSOR), ctypes.c_int32, ctypes.POINTER(CVI_TENSOR), ctypes.c_int32]
lib.CVI_NN_Forward.restype = ctypes.c_int
lib.CVI_NN_TensorPtr.argtypes = [ctypes.POINTER(CVI_TENSOR)]
lib.CVI_NN_TensorPtr.restype = ctypes.c_void_p
lib.CVI_NN_CleanupModel.argtypes = [ctypes.c_void_p]
lib.CVI_NN_CleanupModel.restype = ctypes.c_int

def read_exact(f, buf):
    n = len(buf); off = 0
    while off < n:
        r = f.readinto(memoryview(buf)[off:])
        if not r:
            raise EOFError('unexpected EOF at offset %d/%d' % (off, n))
        off += r

def main():
    if len(sys.argv) < 4:
        print('usage: %s MODEL INPUT_RAW OUTPUT_RAW [LIMIT]' % sys.argv[0], file=sys.stderr)
        return 2
    model_path, input_path, output_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) >= 5 else None
    file_bytes = os.path.getsize(input_path)
    if file_bytes % FRAME_BYTES:
        print('bad input size', file_bytes, file=sys.stderr); return 2
    total_frames = file_bytes // FRAME_BYTES
    frames = min(total_frames, limit) if limit else total_frames
    print('STARRY_INFER total_frames=%d run_frames=%d frame_bytes=%d' % (total_frames, frames, FRAME_BYTES), flush=True)

    t_load0 = time.time()
    model = ctypes.c_void_p()
    rc = lib.CVI_NN_RegisterModel(model_path.encode(), ctypes.byref(model))
    if rc != 0:
        print('RegisterModel rc=%d' % rc, file=sys.stderr, flush=True); return 1
    load_s = time.time() - t_load0
    print('STARRY_INFER load_s=%.3f' % load_s, flush=True)

    inputs_p = ctypes.POINTER(CVI_TENSOR)()
    outputs_p = ctypes.POINTER(CVI_TENSOR)()
    in_num = ctypes.c_int32(); out_num = ctypes.c_int32()
    rc = lib.CVI_NN_GetInputOutputTensors(model, ctypes.byref(inputs_p), ctypes.byref(in_num), ctypes.byref(outputs_p), ctypes.byref(out_num))
    if rc != 0 or in_num.value != 2 or out_num.value != 1:
        print('GetInputOutputTensors rc=%d in=%d out=%d' % (rc, in_num.value, out_num.value), file=sys.stderr, flush=True); return 1
    InArr = CVI_TENSOR * in_num.value
    OutArr = CVI_TENSOR * out_num.value
    in_arr = InArr(); out_arr = OutArr()
    ctypes.memmove(in_arr, inputs_p, ctypes.sizeof(CVI_TENSOR) * in_num.value)
    ctypes.memmove(out_arr, outputs_p, ctypes.sizeof(CVI_TENSOR) * out_num.value)
    idx = {}
    for i in range(in_num.value):
        name = in_arr[i].name.decode()
        idx[name] = i
        dims = list(in_arr[i].shape.dim)[:4]
        print('STARRY_INFER in[%d] %s fmt=%d count=%d mem=%d shape=%s' % (i, name, in_arr[i].fmt, in_arr[i].count, in_arr[i].mem_size, dims), flush=True)
    print('STARRY_INFER out[0] %s fmt=%d count=%d mem=%d shape=%s' % (out_arr[0].name.decode(), out_arr[0].fmt, out_arr[0].count, out_arr[0].mem_size, list(out_arr[0].shape.dim)[:4]), flush=True)
    if set(idx) != {'image', 'state'}:
        print('unexpected input names', idx, file=sys.stderr, flush=True); return 1
    if in_arr[idx['image']].mem_size != IMAGE_BYTES or in_arr[idx['state']].mem_size != STATE_BYTES:
        print('unexpected input mem sizes', file=sys.stderr, flush=True); return 1
    if out_arr[0].mem_size < OUT_BYTES:
        print('unexpected output mem size', out_arr[0].mem_size, file=sys.stderr, flush=True); return 1
    img_ptr = lib.CVI_NN_TensorPtr(ctypes.byref(in_arr[idx['image']]))
    state_ptr = lib.CVI_NN_TensorPtr(ctypes.byref(in_arr[idx['state']]))
    out_ptr = lib.CVI_NN_TensorPtr(ctypes.byref(out_arr[0]))
    if not img_ptr or not state_ptr or not out_ptr:
        print('null tensor ptr', file=sys.stderr, flush=True); return 1

    buf = bytearray(FRAME_BYTES)
    buf_addr = ctypes.addressof((ctypes.c_char * FRAME_BYTES).from_buffer(buf))
    total_fwd = 0.0; min_fwd = 1e9; max_fwd = 0.0
    t_loop0 = time.time()
    with open(input_path, 'rb', buffering=1024 * 1024) as fin, open(output_path, 'wb', buffering=1024 * 1024) as fout:
        for i in range(frames):
            read_exact(fin, buf)
            ctypes.memmove(img_ptr, buf_addr, IMAGE_BYTES)
            ctypes.memmove(state_ptr, buf_addr + IMAGE_BYTES, STATE_BYTES)
            t0 = time.time()
            rc = lib.CVI_NN_Forward(model, in_arr, in_num.value, out_arr, out_num.value)
            t1 = time.time()
            if rc != 0:
                print('Forward failed at frame %d rc=%d' % (i, rc), file=sys.stderr, flush=True); return 1
            dt = (t1 - t0) * 1000.0
            total_fwd += dt
            if dt < min_fwd: min_fwd = dt
            if dt > max_fwd: max_fwd = dt
            fout.write(ctypes.string_at(out_ptr, OUT_BYTES))
            if (i + 1) % 50 == 0 or i + 1 == frames:
                print('STARRY_INFER progress %d/%d elapsed_s=%.2f fwd_avg_ms=%.3f' % (i + 1, frames, time.time() - t_loop0, total_fwd / (i + 1)), flush=True)
    loop_s = time.time() - t_loop0
    print('STARRY_INFER DONE frames=%d loop_s=%.3f fwd_total_s=%.3f fwd_avg_ms=%.3f fwd_min_ms=%.3f fwd_max_ms=%.3f fps=%.3f' % (frames, loop_s, total_fwd / 1000.0, total_fwd / frames, min_fwd, max_fwd, frames / loop_s), flush=True)
    lib.CVI_NN_CleanupModel(model)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
