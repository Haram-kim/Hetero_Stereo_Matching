# Hetero Stereo Matching (RAL 2023) - headless GPU demo on a DSEC subsequence.
#
# Build:
#   docker build --progress=plain -t osrr/haram-kim__hetero_stereo_matching:demo .
# Fetch data (once; ~1 GB: calibration, timestamps, right events, GT disparity,
# and only the first N left rectified images via HTTP range requests):
#   docker run --rm --cpus=3 -v <data>:/data osrr/haram-kim__hetero_stereo_matching:demo \
#       python3 /opt/docker/fetch_dsec_subset.py /data interlaken_00_c 120
# Run demo (GPU required; pyCUDA kernels):
#   docker run --rm --cpus=3 --gpus all -v <data>:/data --name osrr_hsm \
#       osrr/haram-kim__hetero_stereo_matching:demo
#   -> prints init (NCC w/o AEI) and proposed (HSM) disparity metrics, then
#      "[demo] RESULT: PASS|FAIL". Env: SEQ (default interlaken_00_c),
#      OUT (/data/out, saves a few disparity PNGs).
FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev unzip ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Python 3.8 (Ubuntu 20.04) as tested by the authors.
RUN pip3 install --no-cache-dir "numpy==1.23.5" "scipy==1.10.1" "pyyaml" "tqdm" \
        "h5py==3.8.0" "hdf5plugin==4.1.3" "opencv-python-headless==4.7.0.72" \
        "pycuda==2022.2.2" "remotezip==0.12.3" "requests"

COPY HSM /opt/HSM
COPY docker /opt/docker
WORKDIR /opt/HSM
ENV SEQ=interlaken_00_c DATA=/data/ OUT=/data/out HOME=/tmp
CMD ["bash", "/opt/docker/run_demo.sh"]
