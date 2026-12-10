#!/usr/bin/env python3
"""Fetch a small DSEC subsequence in the layout expected by HSM/dataloader.py.

usage: fetch_dsec_subset.py <data_dir> <sequence> <num_images>

Downloads calibration, timestamps, GT disparity (image) and right events in full
(~0.9 GB for interlaken_00_c), but only the first <num_images> left rectified
images (HTTP range requests on the zip), then truncates the timestamp file and
the events.h5 to that time window so the authors' loader builds a small
processed hdf5.
"""
import io, os, sys, zipfile, shutil
import numpy as np, requests, h5py, hdf5plugin
from remotezip import RemoteZip

BASE = "https://download.ifi.uzh.ch/rpg/DSEC/train"
root, seq, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
sd = os.path.join(root, seq)
os.makedirs(sd, exist_ok=True)
url = lambda f: f"{BASE}/{seq}/{seq}_{f}"

def download(f, dst):
    if os.path.exists(dst):
        return
    print("[fetch] downloading", url(f), flush=True)
    with requests.get(url(f), stream=True, timeout=60) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with open(dst + ".part", "wb") as fo:
            shutil.copyfileobj(r.raw, fo, 1 << 22)
    os.rename(dst + ".part", dst)

def unzip(f, sub):
    out = os.path.join(sd, f"{seq}_{sub}")
    if os.path.isdir(out) and os.listdir(out):
        return out
    z = os.path.join(sd, f)
    download(f, z)
    os.makedirs(out, exist_ok=True)
    zipfile.ZipFile(z).extractall(out)
    os.remove(z)
    return out

unzip("calibration.zip", "calibration")
unzip("disparity_image.zip", "disparity_image")
download("disparity_timestamps.txt", os.path.join(sd, f"{seq}_disparity_timestamps.txt"))
full_ts_path = os.path.join(sd, f"{seq}_image_timestamps_full.txt")
download("image_timestamps.txt", full_ts_path)

# calibration zip may hold a subfolder
cal = os.path.join(sd, f"{seq}_calibration")
for dp, _, fs in os.walk(cal):
    if "cam_to_cam.yaml" in fs and dp != cal:
        shutil.copy(os.path.join(dp, "cam_to_cam.yaml"), cal)

ts = np.loadtxt(full_ts_path, dtype=np.int64)
n = min(n, len(ts))
np.savetxt(os.path.join(sd, f"{seq}_image_timestamps.txt"), ts[:n], fmt="%d")

# first n left rectified images via range requests
img_dir = os.path.join(sd, f"{seq}_images_rectified_left")
os.makedirs(img_dir, exist_ok=True)
with RemoteZip(url("images_rectified_left.zip")) as rz:
    names = sorted(m for m in rz.namelist() if m.endswith(".png"))[:n]
    print(f"[fetch] {len(names)} left images (range requests)", flush=True)
    for m in names:
        dst = os.path.join(img_dir, os.path.basename(m))
        if not os.path.exists(dst):
            with open(dst, "wb") as fo:
                fo.write(rz.read(m))

# The loader only checks len(right images) == len(left images); right frames are
# used for optional debug views. Symlink the left ones instead of downloading 1.4 GB.
r_dir = os.path.join(sd, f"{seq}_images_rectified_right")
os.makedirs(r_dir, exist_ok=True)
for m in names:
    b = os.path.basename(m); dst = os.path.join(r_dir, b)
    if not os.path.lexists(dst):
        os.symlink(os.path.join("..", f"{seq}_images_rectified_left", b), dst)

# right events, truncated to the image window (+ one frame)
ev_dir = os.path.join(sd, f"{seq}_events_right")
os.makedirs(ev_dir, exist_ok=True)
ev_out = os.path.join(ev_dir, "events.h5")
if not os.path.exists(ev_out):
    z = os.path.join(sd, "events_right.zip")
    download("events_right.zip", z)
    tmp = os.path.join(sd, "events_right_full")
    zipfile.ZipFile(z).extractall(tmp)
    os.remove(z)
    src = [os.path.join(dp, f) for dp, _, fs in os.walk(tmp) for f in fs if f == "events.h5"][0]
    with h5py.File(src, "r") as fi, h5py.File(ev_out, "w") as fo:
        t_off = int(fi["t_offset"][()])
        t_end = ts[min(n, len(ts) - 1)] - ts[0] + 50000   # loader aligns t=0 to first image
        t = fi["events/t"]
        # binary search on the chunked dataset
        lo, hi = 0, t.shape[0]
        while lo < hi:
            mid = (lo + hi) // 2
            if t[mid] < t_end: lo = mid + 1
            else: hi = mid
        print(f"[fetch] keeping {lo} of {t.shape[0]} events (t_offset={t_off})", flush=True)
        g = fo.create_group("events")
        for k in ("x", "y", "t", "p"):
            g.create_dataset(k, data=fi["events/" + k][:lo])
        fo.create_dataset("t_offset", data=t_off)
    shutil.rmtree(tmp)
print("[fetch] done:", sd)
