#!/usr/bin/env python3
"""Headless driver for HSM/main.py (same loop), run from /opt/HSM.

Replication-only shims (upstream files untouched):
  * glob.glob -> sorted(glob.glob): the loader pairs images / GT disparity by list
    index, but glob order is filesystem dependent (unsorted on ext4/overlayfs).
  * FeatureTracker.FeatureTrackerKeyframeBased alias (missing upstream class).
  * cv2.imshow / cv2.waitKey -> save a few frames to $OUT instead of a window.
Prints the authors' metric_print/time_print output plus a PASS/FAIL line.
"""
import os, sys, glob, time
import numpy as np
_glob = glob.glob
glob.glob = lambda *a, **k: sorted(_glob(*a, **k))
import cv2
OUT = os.environ.get("OUT", "/data/out"); os.makedirs(OUT, exist_ok=True)
_cnt = {}
def _imshow(name, img):
    c = _cnt.get(name, 0); _cnt[name] = c + 1
    if c % 20 == 0:
        cv2.imwrite(os.path.join(OUT, f"{name}_{c:04d}.png"), img)
cv2.imshow = _imshow
cv2.waitKey = lambda *a, **k: -1

sys.path.insert(0, "/opt/HSM")
# HSM.py imports FeatureTrackerKeyframeBased, which is not in the released
# FeatureTracker.py (unused): alias it so the import succeeds.
import FeatureTracker as _FT
if not hasattr(_FT, "FeatureTrackerKeyframeBased"):
    _FT.FeatureTrackerKeyframeBased = _FT.FeatureTracker
from HSM import HSM
from dataloader import DataLoaderDSEC
import metric as M

dir_path, data_seq = sys.argv[1], sys.argv[2]
# The loader leaves an empty processed hdf5 behind if conversion fails; drop it.
_proc = dir_path + data_seq + "_processed_data.hdf5"
if os.path.exists(_proc):
    import h5py
    try:
        with h5py.File(_proc, "r") as f:
            _ok = all(k in f for k in ("images", "image_ts", "events"))
    except Exception:
        _ok = False
    if not _ok:
        print("[demo] removing incomplete", _proc); os.remove(_proc)
loader = DataLoaderDSEC(dir_path, data_seq)
params = loader.load_params()
hsm = HSM(params)
t0 = time.time()
for idx in range(0, loader.image_num - 1):
    image, image_ts, event = loader.get_data(idx)
    hsm.process(image, image_ts, event)
    hsm.evaluate(idx)
    if idx % 10 == 0:
        print('processing: {0} / {1}'.format(idx + 1, loader.image_num), flush=True)
wall = time.time() - t0
hsm.metric_print('init')
hsm.metric_print('proposed')
hsm.time_print()

res = {}
for m in ('init', 'proposed'):
    e = hsm.eval_data.get(m)
    if not e:
        continue
    vg = e['gt']['depth_valid_num']
    res[m] = dict(n=len(e['gt']['depth']), RMSE=M.RMSE(e['disparity'], e['gt']['disparity']),
                  MAE=M.MAE(e['disparity'], e['gt']['disparity']),
                  DT=M.DTdelta(e['disparity'], e['gt']['disparity'], vg),
                  RT=M.RTdelta(e['disparity_all'], e['gt']['disparity_all']),
                  ARD=M.ARD(e['depth'], e['gt']['depth']))
print("[demo] frames=%d wall=%.1fs (%.1f ms/frame incl. 10x timing repeats)" % (
    loader.image_num - 1, wall, 1e3 * wall / max(1, loader.image_num - 1)))
for m, r in res.items():
    print("[demo] %-8s eval_px=%d disp_RMSE=%.3f MAE=%.3f DT1/2/3=%s RT1/2/3=%s depth_ARD=%.4f" % (
        m, r['n'], r['RMSE'], r['MAE'], np.round(r['DT'], 4), np.round(r['RT'], 4), r['ARD']))
ok = 'proposed' in res and res['proposed']['n'] > 0 and np.isfinite(res['proposed']['RMSE'])
if ok and 'init' in res:
    print("[demo] proposed vs init: RT1 %+.4f, RT3 %+.4f, MAE %+.3f" % (
        res['proposed']['RT'][0] - res['init']['RT'][0], res['proposed']['RT'][2] - res['init']['RT'][2],
        res['proposed']['MAE'] - res['init']['MAE']))
print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))
