---
venue: RAL
year: 2023
repo: Haram-kim__Hetero_Stereo_Matching
url: https://github.com/Haram-kim/Hetero_Stereo_Matching
commit: cc3389e
paper: Real-Time Hetero-Stereo Matching for Event and Frame Camera With Aligned Events Using Maximum Shift Distance
languages: Python, CUDA (pyCUDA)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_dsec_subset.py, docker/run_hsm.py, docker/run_demo.sh
base_image: nvidia/cuda:11.8.0-devel-ubuntu20.04
gpu_required: "yes"
data: downloaded DSEC interlaken_00_c subset (first 120 of 537 frames; ~1 GB fetched, ~3 GB on disk incl. processed hdf5)
demo: HSM on 120 DSEC frames (left frames + right events) on GPU, evaluated vs GT disparity for the init (NCC, no event alignment) and the proposed (MSD+AEI) estimates, with per-kernel timing
run_command: docker build -t osrr/haram-kim__hetero_stereo_matching:demo . && docker run --rm -v <data>:/data osrr/haram-kim__hetero_stereo_matching:demo python3 /opt/docker/fetch_dsec_subset.py /data interlaken_00_c 120 && docker run --rm --gpus all -v <data>:/data osrr/haram-kim__hetero_stereo_matching:demo
result: success
result_detail: "interlaken_00_c 119 frames: proposed disp MAE 0.866 px / RMSE 1.100 / 1px-acc 0.533 vs init MAE 1.031 / RMSE 1.264 / 1px-acc 0.448; GPU stereo time 17.9 ms/frame (~715k events/frame); RESULT: PASS"
fixes: alias missing FeatureTrackerKeyframeBased import; sort glob results (loader pairs files by unsorted glob order); symlink right images to left (loader only checks counts); headless cv2.imshow -> PNG dumps; HOME=/tmp for pyCUDA cache with non-root user; gzip-transparent download of timestamps; truncate events.h5 to the subsequence
image_size: 8.0 GB
build_minutes: 4
work_minutes: 35
date: "2026-12-07"
---

## Summary
HSM estimates semi-dense disparity between a frame camera and an event camera in
stereo (DSEC: left rectified frames, right event camera), aligning events with the
estimated 6-DoF camera motion per depth hypothesis (aligned event images, AEI) and
pruning hypotheses with the Maximum Shift Distance. The code is Python + pyCUDA.
I containerised it (CUDA 11.8, Python 3.8). It then ran on the GPU on the first
120 frames of DSEC interlaken_00_c with the authors' own evaluation, which compares
the proposed estimate with the "init" estimate (plain NCC between dI/dt and the
event image, without event alignment). The proposed method beats init on every
metric, and the GPU stereo pipeline takes 17.9 ms per frame, so it is real-time.

## Repository
- `HSM/main.py <DSEC_dir/> <seq>`: loop over frames: `HSM.process` then `HSM.evaluate`, then metrics and timing.
- `HSM/dataloader.py`: converts the DSEC sequence once into `<seq>_processed_data.hdf5`. GT is `disparity_image` (10 Hz, every second frame).
- `HSM/HSM.py` + `HSM/cuda/source.cu`: rectification, KLT tracking/PnP, event projection, NCC stereo, MSD/AEI stereo, post-processing.
- `HSM/config/config.yaml`: `time_estimation: True` by default (each kernel runs 10x for timing).
- No Dockerfile, no tests, no bundled data. The preprocessed hdf5 files (8.7 to 34 GB) are on larr.snu.ac.kr, which did not answer a HEAD request, so I used the raw DSEC files.

## Steps
1. Read the code. The only runnable entry point is `main.py`, and it needs DSEC (raw interlaken_00_c is about 2.3 GB: 1.36 GB left images and 0.8 GB right events).
2. Wrote `Dockerfile` (nvidia/cuda:11.8.0-devel-ubuntu20.04, Python 3.8, numpy 1.23.5, scipy 1.10.1, h5py 3.8, hdf5plugin 4.1.3, opencv-python-headless 4.7, pycuda 2022.2.2 built from source). The build succeeded first time (about 4 min).
3. Wrote `docker/fetch_dsec_subset.py`. It downloads calibration, timestamps and GT disparity, fetches only the first N left images with HTTP range requests (remotezip), downloads the right events and truncates `events.h5` to the N-frame window (87.3M of 428.6M events kept). It also truncates the image timestamp file to N.
   - First attempt: `UnicodeDecodeError ... 0x8b`. The server gzip-encodes the .txt files, so I set `r.raw.decode_content = True`.
4. Wrote `docker/run_hsm.py`, a headless copy of the main.py loop:
   - `ImportError: cannot import name 'FeatureTrackerKeyframeBased'`: the class is not in the released FeatureTracker.py and is unused. Fixed with an alias.
   - `Exception: Image file length is not equal`: the loader requires as many right images as left ones, but right frames are only used in optional debug views. The fetch script now symlinks them to the left images. A failed conversion leaves an empty processed hdf5 behind, so the wrapper now deletes incomplete ones.
   - `PermissionError: '/.cache'` (pyCUDA kernel cache when running as a non-root uid). Fixed with `HOME=/tmp`.
   - `glob.glob` order is filesystem dependent, and the loader pairs images and GT by list index. The wrapper sorts the results.
   - `cv2.imshow`/`waitKey` are replaced by PNG dumps every 20 frames in `$OUT`.
5. GPU run: one process, about 40 s. GPU temperature peaked at 55 C and power at about 190 W. Host load average 0.23 at the start.

## Result
```
Method: init
Eval data num: 639760
Erros: {'RMSE': 1.2638, 'MAE': 1.0315, 'DTdelta': [0.4381, 0.6986, 0.7914], 'RTdelta': [0.4480, 0.7143, 0.8092], 'depth_RMSE': 3.4424, 'depth_ARD': 0.0732, 'depth_ATdelta': [0.3246, 0.6057, 0.7244]}
Method: proposed
Eval data num: 646513
Erros: {'RMSE': 1.1003, 'MAE': 0.8656, 'DTdelta': [0.5218, 0.7341, 0.7997], 'RTdelta': [0.5331, 0.7501, 0.8171], 'depth_RMSE': 3.1865, 'depth_ARD': 0.0624, 'depth_ATdelta': [0.4362, 0.6555, 0.7370]}
{'clear_AEI': 0.007, 'compute MSD': 1.00, 'copy texture': 0.72, 'compute AEI': 1.62, 'stereo NCC': 6.00, 'stereo NCC AEI': 5.27, 'stereo postprocessing': 3.08, 'copy device to host': 0.18, 'total time': 17.92, 'the number of event': 714572.6}   (ms per frame, RTX 3090)
[demo] frames=119 wall=35.6s (299.5 ms/frame incl. 10x timing repeats)
[demo] proposed vs init: RT1 +0.0851, RT3 +0.0079, MAE -0.166
[demo] RESULT: PASS
```
The disparity PNGs (`disparity_*.png`, `disparity_inlier_*.png`) show plausible semi-dense disparity: the road, a wall and a pedestrian are visible.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Haram-kim__Hetero_Stereo_Matching.git
cd Haram-kim__Hetero_Stereo_Matching
docker build --progress=plain -t osrr/haram-kim__hetero_stereo_matching:demo .
docker run --rm -u $(id -u):$(id -g) -v <data>:/data osrr/haram-kim__hetero_stereo_matching:demo \
    python3 /opt/docker/fetch_dsec_subset.py /data interlaken_00_c 120
docker run --rm --gpus all -u $(id -u):$(id -g) -v <data>:/data --name osrr_hsm \
    osrr/haram-kim__hetero_stereo_matching:demo
```
Increase 120 (up to 537) to run the full interlaken_00_c sequence.

## Limitations / notes
- Only a 6-second prefix (120 of 537 frames) of one of the five paper sequences was run, to keep the GPU run and the download short. Absolute numbers are therefore not directly comparable to the paper.
- I could not compare with the paper's tables: the paper is not on arXiv, IEEE Xplore returned nothing to an automated fetch, and the project page has no tables. The other event/frame stereo baselines in the paper are not in the repository. The in-repo comparison (init NCC vs proposed MSD/AEI) supports the paper's main claim that aligned events improve accuracy, and the 17.9 ms/frame GPU time supports the real-time claim.
- No CPU path: every stereo step is a pyCUDA kernel.
- The right "images" are symlinks to the left ones; this only affects unused debug views.
- Image size is 8.0 GB because of the CUDA devel base, which pyCUDA needs for nvcc at runtime.
