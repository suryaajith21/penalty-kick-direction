import argparse, glob, json, math, os, subprocess, sys, time
from multiprocessing import Pool

import cv2, numpy as np, pandas as pd, torch

COMP = os.environ.get("PK_DATA", "data")
S2 = "artifacts/s2"
WORK = "artifacts/m4"
T, KEEP, RES, SIZE = 16, 18, 240, 224
CLASSES = ["left", "middle", "right"]
KEEPER_CLASSES = ["left", "stands in the middle", "right"]
TARGET = {"kicker": "kick_direction", "keeper": "goalkeeper_direction"}
AMP = False; OUT_SIZE = 224; ARCH = "videomae"
STRIDE_FAST, STRIDE_SLOW = 2, 1
CROP_K = 2.7
TSAMPLE = False
TGRID = None
DENSE_GRID = [0, .02, .04, .06, .08, .10, .12, .14, .17, .20, .25, .32, .40, .50, .60, .72]
END_JITTER = True
TTA_VIEWS = 1
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def find(name):
    hits = glob.glob(f"{COMP}/**/{name}", recursive=True)
    return hits[0] if hits else None

def load_meta():
    pub = pd.read_csv(find("public_ground_truth.csv") or find("train_ground_truth.csv")); pub["split"] = "public"
    pm = find("private_metadata.csv")
    prv = pd.read_csv(pm) if pm else pd.read_csv(find("submission_template.csv"))[["clip"]]
    prv["split"] = "private"
    meta = pd.concat([pub, prv], ignore_index=True)
    folds = pd.read_csv(f"{S2}/folds.csv")
    meta = meta.merge(folds[["clip", "fold"]], on="clip", how="left"); meta["fold"] = meta["fold"].fillna(-1).astype(int)
    paths = {os.path.basename(p): p for p in glob.glob(f"{COMP}/**/*.mp4", recursive=True)}
    meta["path"] = meta["clip"].map(paths)
    assert meta["path"].notna().all(), "missing clips"
    return meta.reset_index(drop=True)

def windows(tracks, role="kicker", part="full"):
    out = {}
    k = tracks[(tracks.role == role) & (tracks.tracked)]
    for clip, g in k.groupby("clip"):
        g = g.set_index("tag")
        tag0 = "f0" if "f0" in g.index else g.index[0]
        b0 = g.loc[tag0, ["x1", "y1", "x2", "y2"]].to_numpy(float)
        hs = [float(g.loc[t, "y2"] - g.loc[t, "y1"]) for t in ("f0", "f1", "f2") if t in g.index] or [b0[3] - b0[1]]
        h = max(float(np.median(hs)), 8.0); c0 = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2]); c1 = c0
        for tag in ("t16", "t12", "t08"):
            if tag in g.index:
                b = g.loc[tag, ["x1", "y1", "x2", "y2"]].to_numpy(float); c1 = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); break
        if part == "lower":
            cl = 0.8 * c0 + 0.2 * c1; cl[1] = c0[1] + 0.28 * h
            side = max(1.3 * h, float(np.linalg.norm(c0 - c1)) + 0.9 * h)
            out[clip] = (float(cl[0]), float(cl[1]), float(side)); continue
        c = 0.6 * c0 + 0.4 * c1
        side = max(CROP_K * h, float(np.linalg.norm(c0 - c1)) + (CROP_K - 0.4) * h)
        out[clip] = (float(c[0]), float(c[1]), float(side))
    return out

def _decode(args):
    i, path, win, cache_path, n_total = args
    try:
        cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            return i, False
        if TSAMPLE:
            last = len(frames) - 1
            offs = TGRID if TGRID is not None else [k * 0.040 for k in range(KEEP)]
            idx = [max(0, int(round(last - o * fps))) for o in reversed(offs)]
        else:
            stride = STRIDE_FAST if fps > 45 else STRIDE_SLOW
            idx = list(range(len(frames) - 1, -1, -stride))[:KEEP][::-1]
        while len(idx) < KEEP:
            idx.insert(0, idx[0])
        if win is None:
            h, w = frames[0].shape[:2]; win = (w / 2, h / 2, min(h, w))
        cx, cy, side = win; s = RES / side
        M = np.array([[s, 0, RES / 2 - s * cx], [0, s, RES / 2 - s * cy]], np.float64)
        arr = np.load(cache_path, mmap_mode="r+")
        for j, fi in enumerate(idx):
            im = cv2.warpAffine(frames[fi], M, (RES, RES), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            arr[i, j] = im[:, :, ::-1]
        arr.flush(); del arr
        return i, True
    except Exception as e:
        print("decode failed", path, repr(e), flush=True); return i, False

def load_windows(s2, role, part="full"):
    if os.path.exists(f"{s2}/tracks.parquet"):
        return windows(pd.read_parquet(f"{s2}/tracks.parquet"), role, part)
    return {k: tuple(v) for k, v in json.load(open(f"{s2}/windows_{role}.json")).items()}

def build_cache(meta, tracks, cache_path, workers=4, role="kicker"):
    if os.path.exists(cache_path) and os.path.exists(cache_path + ".ok.npy"):
        return np.load(cache_path + ".ok.npy")
    t0 = time.time()
    arr = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=(len(meta), KEEP, RES, RES, 3)); del arr
    win = tracks if isinstance(tracks, dict) else windows(tracks, role)
    jobs = [(i, r.path, win.get(r.clip), cache_path, len(meta)) for i, r in enumerate(meta.itertuples())]
    ok = np.zeros(len(meta), bool)
    with Pool(workers) as pool:
        for n, (i, good) in enumerate(pool.imap_unordered(_decode, jobs, chunksize=8)):
            ok[i] = good
            if n % 200 == 0:
                print(f"cache {n}/{len(meta)} {time.time()-t0:.0f}s", flush=True)
    np.save(cache_path + ".ok.npy", ok)
    print(f"cache done: {ok.sum()}/{len(ok)} clips in {time.time()-t0:.0f}s", flush=True)
    return ok

class ClipSet(torch.utils.data.Dataset):
    def __init__(self, arr, idx, y, train, offset=None):
        self.arr, self.idx, self.y, self.train, self.offset = arr, idx, y, train, offset

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]; y = int(self.y[k]) if self.y is not None else -1
        v = self.arr[i]
        flip = False
        if self.train:
            end = KEEP - int(np.random.choice([0, 0, 0, 1, 2])) if END_JITTER else KEEP
            v = v[end - T:end]
            ox, oy = np.random.randint(0, RES - SIZE + 1, 2)
            flip = bool(np.random.rand() < 0.5)
        else:
            v = v[KEEP - T:]; ox, oy = self.offset if self.offset is not None else ((RES - SIZE) // 2, (RES - SIZE) // 2)
        v = np.ascontiguousarray(v[:, oy:oy + SIZE, ox:ox + SIZE])
        x = v.astype(np.float32) / 255.0
        if self.train:
            x = x * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.08, 0.08)
            x = np.clip(x, 0, 1)
        x = (x - MEAN) / STD
        if flip:
            x = x[:, :, ::-1]
            if y == 0: y = 2
            elif y == 2: y = 0
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
        if OUT_SIZE != SIZE:
            x = torch.nn.functional.interpolate(x, size=(OUT_SIZE, OUT_SIZE), mode="bilinear", align_corners=False)
        return x, y

def make_model(num_labels=3, model="videomae-base-finetuned-kinetics", wroot="weights", arch="videomae", train_blocks=-1, grad_ckpt=False):
    wdir = os.path.dirname(glob.glob(f"{wroot}/**/{model}/**/config.json", recursive=True)[0])
    if arch == "vjepa2":
        from transformers import VJEPA2ForVideoClassification
        m = VJEPA2ForVideoClassification.from_pretrained(wdir, num_labels=num_labels, ignore_mismatched_sizes=True)
        layers = list(m.vjepa2.encoder.layer)
    else:
        from transformers import VideoMAEForVideoClassification
        m = VideoMAEForVideoClassification.from_pretrained(wdir, num_labels=num_labels, ignore_mismatched_sizes=True)
        layers = list(m.videomae.encoder.layer)
    if grad_ckpt:
        m.gradient_checkpointing_enable()
    if train_blocks >= 0:
        for n, p in m.named_parameters():
            p.requires_grad = not (n.startswith("videomae.") or n.startswith("vjepa2."))
        for blk in layers[len(layers) - train_blocks:] if train_blocks > 0 else []:
            for p in blk.parameters():
                p.requires_grad = True
    return m

def logits(model, x, arch):
    return model(pixel_values_videos=x).logits if arch == "vjepa2" else model(pixel_values=x).logits

def _tta_offsets():
    c = (RES - SIZE) // 2; m = RES - SIZE
    views = [(c, c), (0, 0), (m, m), (0, m), (m, 0)]
    return views[:max(1, TTA_VIEWS)]

@torch.no_grad()
def predict(model, arr, idx, dev, bs=8):
    model.eval(); acc = None
    for off in _tta_offsets():
        ds = ClipSet(arr, idx, None, train=False, offset=off)
        dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=3)
        out = []
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda" or AMP):
                p1 = torch.softmax(logits(model, x, ARCH).float(), -1)
                p2 = torch.softmax(logits(model, torch.flip(x, dims=[-1]), ARCH).float(), -1)[:, [2, 1, 0]]
            out.append(((p1 + p2) / 2).cpu().numpy())
        p = np.concatenate(out); acc = p if acc is None else acc + p
    return acc / len(_tta_offsets())

def run_fold(meta, arr, ok, fold, dev, a):
    pub = np.where((meta.split == "public").to_numpy() & ok)[0]
    prv = np.where((meta.split == "private").to_numpy() & ok)[0]
    classes = CLASSES if a.role == "kicker" else KEEPER_CLASSES; tcol = TARGET[a.role]
    y_all = meta[tcol].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr = pub[meta.fold.to_numpy()[pub] != fold]; va = pub[meta.fold.to_numpy()[pub] == fold]
    suffix = ("" if a.role == "kicker" else "g")
    prefix = a.prefix or ("m4j" if a.arch == "vjepa2" else "m4v")
    if os.path.exists(f"{WORK}/{prefix}{suffix}_fold{fold}_e{a.epochs}.parquet"):
        print(f"fold {fold} already done", flush=True); return
    model = make_model(model=a.model, wroot=a.wroot, arch=a.arch, train_blocks=a.train_blocks, grad_ckpt=a.grad_ckpt).to(dev)
    cuda = dev.type == "cuda"
    head = [p for n, p in model.named_parameters() if p.requires_grad and not (n.startswith("videomae.") or n.startswith("vjepa2."))]
    body = [p for n, p in model.named_parameters() if p.requires_grad and (n.startswith("videomae.") or n.startswith("vjepa2."))]
    print(f"trainable: head {sum(p.numel() for p in head)/1e6:.1f}M body {sum(p.numel() for p in body)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr_bb}, {"params": head, "lr": a.lr_head}], weight_decay=0.05)
    tr_idx, tr_y = tr, y_all[tr]
    if a.pseudo:
        ps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(a.pseudo + "*.csv"))]); ps = ps[(ps["fold"] == fold) & (ps["conf"] >= a.pseudo_min)]
        cmap = {c: i for i, c in enumerate(meta["clip"].to_numpy())}
        keep = [(cmap[c], l) for c, l in zip(ps["clip"], ps["label"]) if c in cmap and ok[cmap[c]] and meta.split.iloc[cmap[c]] == "private"]
        pidx = np.array([i for i, _ in keep], int); py = np.array([classes.index(l) for _, l in keep], float)
        tr_idx = np.concatenate([tr, pidx]); tr_y = np.concatenate([y_all[tr], py])
        print(f"fold {fold}: +{len(pidx)} pseudo-labelled private clips (conf >= {a.pseudo_min}) on {len(tr)} labelled", flush=True)
    dl = torch.utils.data.DataLoader(ClipSet(arr, tr_idx, tr_y, True), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    steps = a.epochs * len(dl); warm = len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.cuda.amp.GradScaler(enabled=cuda); lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    log = []; t0 = time.time(); start_ep = 1
    ck = f"{a.ckpt_dir or WORK}/ckpt_{prefix}{suffix}_fold{fold}.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep = st["epoch"] + 1; log = st["log"]; print(f"fold {fold}: resumed at epoch {start_ep}", flush=True)
    for ep in range(start_ep, a.epochs + 1):
        model.train(); tot = 0.0; n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda or a.amp):
                loss = lossf(logits(model, x, ARCH).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        pv = predict(model, arr, va, dev); acc = float((pv.argmax(1) == y_all[va]).mean())
        rec = {"fold": fold, "epoch": ep, "loss": tot / n, "val_acc": acc, "t": time.time() - t0}; log.append(rec)
        print(json.dumps(rec), flush=True)
        if ep >= a.save_from and ep % a.save_every == 0:
            pp = predict(model, arr, prv, dev)
            df = pd.concat([pd.DataFrame({"clip": meta["clip"].to_numpy()[va], "split": "public", "fold": fold, "y": meta[tcol].to_numpy()[va], "p0": pv[:, 0], "p1": pv[:, 1], "p2": pv[:, 2]}),
                            pd.DataFrame({"clip": meta["clip"].to_numpy()[prv], "split": "private", "fold": -1, "y": None, "p0": pp[:, 0], "p1": pp[:, 1], "p2": pp[:, 2]})])
            df.to_parquet(f"{WORK}/{prefix}{suffix}_fold{fold}_e{ep}.parquet", index=False)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "log": log}, ck)
    json.dump(log, open(f"{WORK}/{prefix}{suffix}_fold{fold}_log.json", "w"))
    if os.path.exists(ck): os.remove(ck)
    del model
    if cuda: torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None, help="comma folds to run in this process"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr_bb", type=float, default=3e-5); ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--save_from", type=int, default=4); ap.add_argument("--save_every", type=int, default=2)
    ap.add_argument("--role", default="kicker", help="kicker (kick_direction head) or keeper (goalkeeper_direction head)")
    ap.add_argument("--data", default=None); ap.add_argument("--s2", default=None); ap.add_argument("--work", default=None)
    ap.add_argument("--device", default=None, help="cuda:N / mps / cpu; default cuda worker per fold list")
    ap.add_argument("--model", default="videomae-base-finetuned-kinetics"); ap.add_argument("--wroot", default="weights")
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--arch", default="videomae", choices=["videomae", "vjepa2"]); ap.add_argument("--out_size", type=int, default=224)
    ap.add_argument("--train_blocks", type=int, default=-1, help="-1: full fine-tune; N: freeze all but the last N blocks")
    ap.add_argument("--ckpt_dir", default=None, help="where per-epoch resume checkpoints go (default: --work)")
    ap.add_argument("--stride_fast", type=int, default=2); ap.add_argument("--stride_slow", type=int, default=1)
    ap.add_argument("--prefix", default=None, help="member name prefix (default m4v / m4j)")
    ap.add_argument("--crop_k", type=float, default=2.7, help="crop side as a multiple of player height (2.2 = tighter)")
    ap.add_argument("--tsample", action="store_true", help="timestamp sampling: KEEP frames 40 ms apart ending at the last frame")
    ap.add_argument("--no_end_jitter", action="store_true", help="never drop the last frames during training")
    ap.add_argument("--crop_part", default="full", choices=["full", "lower"], help="lower: hips-to-ground detail crop instead of the whole-player crop")
    ap.add_argument("--tgrid", default="40ms", choices=["40ms", "dense"], help="tsample offsets: uniform 40 ms, or dense over the last 140 ms (10 frames) + 6 sparse")
    ap.add_argument("--tta_views", type=int, default=1, help="eval: spatial crop offsets to average (each also flipped)")
    ap.add_argument("--pseudo", default=None, help="path prefix; all <prefix>*.csv (fold,clip,label,conf) are per-fold pseudo-labels for private clips")
    ap.add_argument("--pseudo_min", type=float, default=0.7, help="min confidence for a pseudo-label to be used")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (fits VideoMAE-L bs 6 on a 16 GB GPU)")
    a = ap.parse_args()
    global COMP, S2, WORK, AMP, OUT_SIZE, ARCH, STRIDE_FAST, STRIDE_SLOW, CROP_K, TSAMPLE, END_JITTER, TTA_VIEWS, TGRID
    OUT_SIZE = a.out_size; ARCH = a.arch; STRIDE_FAST, STRIDE_SLOW = a.stride_fast, a.stride_slow
    CROP_K, TSAMPLE, END_JITTER, TTA_VIEWS = a.crop_k, a.tsample, not a.no_end_jitter, a.tta_views
    TGRID = DENSE_GRID if a.tgrid == "dense" else None
    if a.data: COMP = a.data
    if a.s2: S2 = a.s2
    if a.work:
        WORK = a.work
    os.makedirs(WORK, exist_ok=True)
    if a.ckpt_dir: os.makedirs(a.ckpt_dir, exist_ok=True)
    AMP = a.amp
    meta = load_meta(); tracks = load_windows(S2, a.role, a.crop_part)
    assert a.crop_part == "full" or isinstance(tracks, dict) and os.path.exists(f"{S2}/tracks.parquet"), "lower crop needs tracks.parquet"
    prefix = a.prefix or ("m4j" if a.arch == "vjepa2" else "m4v")
    cache = f"{WORK}/frames{RES}_{a.role}" + (f"_s{a.stride_fast}{a.stride_slow}" if (a.stride_fast, a.stride_slow) != (2, 1) else "") \
        + (f"_c{int(round(a.crop_k * 10))}" if a.crop_k != 2.7 else "") + ("_t" if a.tsample else "") + ("_td" if a.tgrid == "dense" else "") + ("_lo" if a.crop_part == "lower" else "") + ".npy"
    if a.worker is None or a.device:
        ok = build_cache(meta, tracks, cache, role=a.role, workers=a.workers)
    if a.worker is None:
        ngpu = torch.cuda.device_count(); print("gpus", ngpu, flush=True)
        assert ngpu >= 1, "no GPU attached: push with --accelerator NvidiaTeslaT4"
        plans = [[0, 2, 4], [1, 3]] if ngpu >= 2 else [[0, 1, 2, 3, 4]]
        procs = [subprocess.Popen([sys.executable, __file__, "--worker", ",".join(map(str, f)), "--gpu", str(g)] + sys.argv[1:]) for g, f in enumerate(plans)]
        for p in procs:
            p.wait()
        files = sorted(glob.glob(f"{WORK}/{prefix}*_fold*_e*.parquet")); print("outputs", files)
        return
    ok = np.load(cache + ".ok.npy"); arr = np.load(cache, mmap_mode="r")
    dev = torch.device(a.device) if a.device else torch.device(f"cuda:{a.gpu}")
    if dev.type == "cuda": torch.cuda.set_device(dev)
    for f in [int(x) for x in a.worker.split(",")]:
        run_fold(meta, arr, ok, f, dev, a)

if __name__ == "__main__":
    main()
