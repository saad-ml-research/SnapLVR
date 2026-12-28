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
    tr = shallowest(raw, "train.json")
    if tr and os.path.exists(os.path.join(os.path.dirname(tr), "eval.json")):
        link(os.path.dirname(tr), f"{W}/data/tetris")
        if not check_data(f"{W}/data/tetris"):
            show(raw)
    else:
        print("PROBLEM: train.json / eval.json not found")
        show(raw)
    print("free disk (GB):", shutil.disk_usage(W).free // 2**30)


if __name__ == "__main__":
    main()
