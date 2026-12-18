"""Prepare on PC; run either stage independently with only NumPy and ONNX Runtime."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent/"m5-tts"
TEXT = "别着急，我在呢。你慢慢说，我们一起想办法。等一下，刚刚不是还好好的吗？怎么又断了？"


def prepare(path, voice_b=False):
    import sys
    sys.path.insert(0, str(ROOT))
    import infer_onnx as m
    import text_normalization

    model = m.M5Onnx(str(ROOT/"weights"), threads=4, device="cpu")
    # This fixed fixture contains no numbers or abbreviations.
    text_normalization.normalize_text = lambda text, lang: text
    first = {}
    run = model.sessions["backbone"].run
    def capture(output, feed):
        if "hidden" not in first:
            first.update(feed)
        return run(output, feed)
    model.sessions["backbone"].run = capture
    encode = model.encode_reference
    def reference(audio):
        prompt = encode(audio)
        first["prefix"] = prompt[-8:]
        return prompt
    model.encode_reference = reference
    audio = ROOT/"assets/aslp_default_voice.wav"
    transcript = "猪携带该疾病，然后通过蚊子传染给人类。"
    if voice_b:
        audio = ROOT.parent/"output/m5_cpu/paired-15rkxw4q/1-api.wav"
        transcript = "这台机器人能听懂人话，还能聊天、讲故事、查天气、设提醒。它还能帮你控制智能家居，比如开灯、放音乐，甚至陪你散步、做运动。"
        first["transcript"] = transcript
    pcm = model.infer(TEXT, audio, transcript, stream=True,
                      seed=1234, first_frames=2, chunk_frames=4, max_frames=200)
    if not model.stats["eos"] or not np.isfinite(pcm).all():
        raise RuntimeError("Invalid reference")
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path/("voice-b.npz" if voice_b else "fixture.npz"), **first, codes=model.generated_codes, pcm=pcm)
    print(len(model.generated_codes), "frames,", len(pcm)/24000, "s")


def session(path, threads, spin=False):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.add_session_config_entry("session.intra_op.allow_spinning", str(int(spin)))
    stage = {'backbone':'b','depth_frame':'d','codec_decoder_cached':'c'}[path.stem]
    if stage == "d" and os.getenv("M5_PIN")=="1":
        assert threads == 6
        opt.add_session_config_entry("session.intra_op_thread_affinities", "2;3;4;5;6")
    if stage not in os.getenv('M5_GPU',''):
        return ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])
    cuda = ('CUDAExecutionProvider', {'cudnn_conv_algo_search':'HEURISTIC'})
    model = ort.InferenceSession(str(path), opt, providers=[cuda,'CPUExecutionProvider'])
    print(stage, model.get_providers(), flush=True)
    if model.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError('CUDA unavailable')
    model.disable_fallback()
    return model


def language(weights, data, threads, spin=False, emit=None, *, bb_threads=None, variant=None):
    bb = session(weights/"backbone.onnx", bb_threads or threads)
    depth_dir = variant or weights.parent / os.getenv("M5_DEPTH", weights.name)
    depth = session(depth_dir / "depth_frame.onnx", threads, spin or os.getenv("M5_SPIN")=="1")
    if variant and depth.get_outputs()[0].shape[-1] != 12:
        raise ValueError("Expected a 12-codebook Depth graph")
    def run():
        hidden, positions, past = (data[k] for k in ("hidden","positions","past"))
        cached = os.getenv('M5_KV') == '1'
        if cached:
            kv = ort.OrtValue.ortvalue_from_numpy(past, 'cuda', 0)
            keys = [o.name for o in bb.get_outputs()]
        rng = np.random.default_rng(1234)
        codes, timestamps, parts = [], [], []
        start = clock()
        for index in range(200):
            t = clock()
            if cached:
                io = bb.io_binding()
                io.bind_cpu_input('hidden', hidden)
                io.bind_cpu_input('positions', positions)
                io.bind_ortvalue_input('past', kv)
                io.bind_output(keys[0], 'cpu')
                io.bind_output(keys[1], 'cuda')
                bb.run_with_iobinding(io)
                out, kv = io.get_outputs()
                last = out.numpy()
            else:
                last, past = bb.run(None, dict(hidden=hidden, positions=positions, past=past))
            t1 = clock()
            noise = rng.exponential(size=(16,1,2051)).astype(np.float32)
            np.maximum(noise, np.finfo(np.float32).tiny, out=noise)
            t2 = clock()
            token, hidden = depth.run(None, dict(hidden=last, noise=noise,
                                                  allow_eos=np.array([index > 6])))
            parts.append((t1-t, clock()-t2))
            if np.all(token == 0):
                break
            codes.append(np.clip(token[0]-1,0,2047))
            if emit is not None:
                emit(codes[-1])
            positions = positions[:,-1:]+1
            timestamps.append(clock()-start)
        else:
            raise RuntimeError("No EOS in 200 steps")
        elapsed = clock()-start
        if len(codes)<3:
            raise RuntimeError("Insufficient output")
        times = np.diff(timestamps)
        return dict(frames=len(codes), elapsed_s=elapsed, first_two_ms=timestamps[1]*1000,
                    codes_sha256=hashlib.sha256(np.asarray(codes,dtype="<i8").tobytes()).hexdigest(),
                    steady_fps=1/np.mean(times), p95_frame_ms=np.percentile(times,95)*1000,
                    backbone_s=sum(v[0] for v in parts), depth_s=sum(v[1] for v in parts),
                    reference_codes_equal=np.array_equal(codes,data["codes"]) if "codes" in data else None)
    return run


def codec(weights, data, threads, streaming=False, *, variant=None):
    meta = json.loads((weights/"codec_cached.json").read_text())
    dec = session((variant or weights)/"codec_decoder_cached.onnx", threads)
    def decode(codes, offset, state):
        # Reference voice prefix uses the original 16 levels. At runtime the
        # B12 decoder maps reserved index 2048 to an exact zero residual.
        if variant and offset:
            if codes.shape[1] != 12:
                raise ValueError("Expected 12 generated codebooks")
            padded = np.full((len(codes), 16), 2048, dtype=np.int64)
            padded[:, :12] = codes
            codes = padded
        x = np.ascontiguousarray(codes.T[None], dtype=np.int64)
        assert len(meta["inputs"]) == len(state)+2
        feed = dict(zip(meta["inputs"],[x,np.array([offset],np.int64),*state]))
        pcm, *state = dec.run(None,feed)
        return pcm.reshape(-1), state
    zero = [np.zeros((8,2,1,16,0,64),np.float32)]
    zero.extend(np.zeros(s["shape"],np.float32) for s in meta["states"])
    _, snapshot = decode(data["prefix"],0,zero)
    if streaming:
        return decode, snapshot
    def run():
        codes, state = data["codes"], snapshot
        chunks, times = [], []
        start = clock()
        for i in [0,*range(2,len(codes),4)]:
            block = codes[i:i+(2 if i==0 else 4)]
            t = clock()
            pcm,state = decode(block,len(data["prefix"])+i,state)
            times.append(clock()-t)
            chunks.append(pcm)
        elapsed = clock()-start
        audio = np.concatenate(chunks)[:-2400]
        if audio.shape!=data["pcm"].shape or not np.isfinite(audio).all():
            raise RuntimeError("Invalid PCM")
        return dict(frames=len(codes), elapsed_s=elapsed, first_two_ms=times[0]*1000,
                    steady_fps=(len(codes)-2)/sum(times[1:]),
                    p95_full_chunk_ms=np.percentile(times[1:1+(len(codes)-2)//4],95)*1000,
                    peak_pcm_delta=float(np.max(np.abs(audio-data["pcm"]))))
    return run


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","lm","codec"])
    parser.add_argument("--dir",type=Path,default=ROOT.parent/"output/m5_cpu/stages")
    parser.add_argument("--weights",type=Path,default=ROOT/"weights")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--repeat",type=int,default=3)
    parser.add_argument("--depth-spin",action="store_true")
    parser.add_argument("--voice-b",action="store_true")
    args = parser.parse_args()
    if args.stage=="prepare":
        prepare(args.dir, args.voice_b)
    else:
        with np.load(args.dir/"fixture.npz") as f:
            data = dict(f)
        if args.depth_spin and args.stage!="lm":
            parser.error("--depth-spin requires lm")
        run = (language(args.weights,data,args.threads,args.depth_spin) if args.stage=="lm"
               else codec(args.weights,data,args.threads))
        run()  # warm up
        for _ in range(args.repeat):
            r = run()
            r.update(stage=args.stage, weights=str(args.weights), threads=args.threads, depth_spin=args.depth_spin, arch=platform.machine(),
                     ort=ort.__version__, rtf=r["elapsed_s"]/(r["frames"]*.08-.1),
                     cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None)
            print(json.dumps(r),flush=True)
            with (args.dir/"stages.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(r),file=f)
