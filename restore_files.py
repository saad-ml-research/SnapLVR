"""Download the released checkpoint and Tetris data and put them where the scripts expect them."""
import glob, json, os, shutil, tarfile, zipfile

W = os.environ.get("W", "/workspace")


def link(src, dst):
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if src == dst or os.path.exists(dst):
        return
    if os.path.islink(dst):
        os.unlink(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(src, dst)


def unpack(root):
    for f in sorted(glob.glob(root + "/**/*", recursive=True)):
        done = f + ".unpacked"
        if os.path.isfile(f) and f.endswith((".zip", ".tar", ".tar.gz", ".tgz")) and not os.path.exists(done):
            print("unpacking", os.path.basename(f), flush=True)
            if f.endswith(".zip"):
                with zipfile.ZipFile(f) as z:
                    z.extractall(os.path.dirname(f))
            else:
                with tarfile.open(f) as t:
                    t.extractall(os.path.dirname(f), filter="data")
            open(done, "w").close()


def shallowest(root, name):
    hits = [h for h in glob.glob(root + "/**/" + name, recursive=True) if "/.cache/" not in h]
    return min(hits, key=lambda h: h.count(os.sep)) if hits else None


TRACE = ("pre_visual_text_think", "post_visual_text_think", "text_think")


def convert(raw, out):
    """Released Parquet files -> pictures + train.json / eval.json, the layout LanteRn's loader reads.
    Picture bytes are written unchanged and the row order is kept."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    for split in ("train", "eval"):
        if os.path.exists(f"{out}/{split}.json"):
            continue
        files = sorted(glob.glob(f"{raw}/data/{split}-*.parquet"))
        rows = [r for f in files for r in pq.read_table(f).to_pylist()]
        blob = lambda v: v.get("bytes") if isinstance(v, dict) else v if isinstance(v, bytes) else None
        pics = [k for k, v in rows[0].items() if blob(v)]
        strip = [k for k in pics if any(w in k.lower() for w in ("intermediate", "strip", "latent"))]
        comp = [k for k in pics if k not in strip]
        recs, jobs = [], []
        ok = len(strip) == 1 and len(comp) == 1
        for i, r in enumerate(rows if ok else []):
            rec = {k: v for k, v in r.items() if k not in pics}
            tr = rec.get("reasoning_traces") or {}
            tr = dict(json.loads(tr) if isinstance(tr, str) else tr)
            for k in TRACE:
                if tr.get(k) is None and rec.get(k) is not None:
                    tr[k] = rec[k]
            post = tr.get("post_visual_text_think")
            tr["post_visual_text_think"] = [post] if isinstance(post, str) else post
            tr["answer"] = tr.get("answer") or rec.get("answer")
            tr["text_think"] = tr.get("text_think") or ""
            if not (rec.get("question") and tr.get("pre_visual_text_think") and tr["answer"] in tuple("abcd")
                    and tr["post_visual_text_think"] and any(tr["post_visual_text_think"])):
                ok = False
                break
            rec["img_path"] = f"images/{split}_{i:05d}.png"
            tr["intermediate_img_path"] = f"intermediate/{split}_{i:05d}.png"
            rec["reasoning_traces"], rec["answer"] = tr, tr["answer"]
            jobs += [(rec["img_path"], blob(r[comp[0]])), (tr["intermediate_img_path"], blob(r[strip[0]]))]
            recs.append(rec)
        if not ok or not recs:
            print(f"PROBLEM: {split} columns are not what the converter expects. First row:")
            short = lambda v: f"<{len(v)} bytes>" if isinstance(v, bytes) else {a: short(b) for a, b in v.items()} \
                if isinstance(v, dict) else v
            for k, v in (rows[0] if rows else {}).items():
                print("  ", k, "=", str(short(v))[:300])
            return False
        for sub in ("images", "intermediate"):
            os.makedirs(f"{out}/{sub}", exist_ok=True)

        def write(job):
            with open(os.path.join(out, job[0]), "wb") as f:
                f.write(job[1])

        print(f"writing {len(jobs)} {split} pictures", flush=True)
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(write, jobs))
        with open(f"{out}/{split}.json.tmp", "w") as f:
            json.dump(recs, f, default=str)
        os.replace(f"{out}/{split}.json.tmp", f"{out}/{split}.json")
        print("fields:", sorted(k for k in recs[0]), flush=True)
        if "shape_C_name" not in recs[0]:
            print("PROBLEM: no shape_C_name column (needed by the shape / rotation evaluation)")
    return True


def check_data(d):
    ok = True
    for split, n in (("train", 7935), ("eval", 417)):
        recs = json.load(open(f"{d}/{split}.json"))
        paths = []
        for r in recs:
            for p in (r["img_path"], r["reasoning_traces"]["intermediate_img_path"]):
                i = p.find("analogy_data/")
                paths.append(os.path.join(d, p[i + 13:] if i != -1 else p))
        missing = sum(not os.path.exists(p) for p in paths)
        good = len(recs) == n and not missing
        ok &= good
        print(f"{'ok' if good else 'PROBLEM'}: {split} {len(recs)} questions (expected {n}), {missing} pictures missing")
    return ok


def show(root):
    for r, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x != ".cache"]
        if r.count(os.sep) - root.count(os.sep) <= 2:
            print(" ", r, "|", len(ds), "folders,", len(fs), "files:", sorted(fs)[:6])


def main():
    from huggingface_hub import snapshot_download
    raw = f"{W}/ckpt/lantern_tetris"
    snapshot_download("AGViveiros/LanteRn-3B-Tetris", local_dir=raw)
    cfg = shallowest(raw, "config.json")
    if cfg:
        link(os.path.dirname(cfg), f"{raw}/checkpoint-0")
    good = bool(cfg) and bool(glob.glob(f"{raw}/checkpoint-0/*.safetensors"))
    print("ok: released checkpoint" if good else "PROBLEM: checkpoint layout")
    if not good:
        show(raw)

    raw = f"{W}/data/tetris_download"
    snapshot_download("AGViveiros/LanteRn-Tetris-Data", repo_type="dataset", local_dir=raw)
    unpack(raw)
    out = f"{W}/data/tetris"
    tr = shallowest(raw, "train.json")
    if tr and os.path.exists(os.path.join(os.path.dirname(tr), "eval.json")):
        link(os.path.dirname(tr), out)
        ready = True
    else:
        ready = bool(glob.glob(f"{raw}/data/*.parquet")) and convert(raw, out)
    if not ready or not check_data(out):
        show(raw)
    print("free disk (GB):", shutil.disk_usage(W).free // 2**30)


if __name__ == "__main__":
    main()
