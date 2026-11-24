# Zarr conversion benchmarks

Stitched, deskewed OME-Zarr conversion of acquisition 3500009582 with `bioio-conversion`
(`OmeZarrConverter`) and this plugin. Measured on the HPC, 8 workers, 16 CPUs, deskew rows
`all`. Shape per timepoint: 2 x 958 x 1200 x 1221 (CZYX), 7 pyramid levels.

## Inputs and outputs (on `/allen/aics/users/brian.whitney/lls`)

| What | Path |
|---|---|
| 100-timepoint source (symlinks to raw CZIs) | `subset_tp100-199` |
| 8-timepoint source | `bench/subset_tp100-107` |
| 100-timepoint output (213 GB) | `tp100-199/stitched.ome.zarr` |
| Bench scripts and logs | `bench/` (`convert.py`, `job.sbatch`, `full.sbatch`, `logs/`) |
| Reference calibration | `calibration_ours.json` |

## Measured times

| Run | Backend | Timepoints | Per timepoint | Total | Largest worker memory |
|---|---|---|---|---|---|
| Full (job 27874482, `aics_gpu` V100) | `opencl` | 100 | 22.2 s | 37.5 min | 9.8 GB |
| Test (job 28090220, `aics_gpu` V100) | `opencl` | 8 | 18.6 s | 2.8 min | 8.7 GB |
| Test (job 28090219, `aibs_debug`) | `numpy` | 8 | 46.0 s | 6.5 min | 11.9 GB |
| Earlier test (`lls_gpu_v3`) | `opencl` | 8 | 18.5 s | | 8.8 GB |
| Earlier test (`lls_cpu_v3`) | `numpy` | 8 | 47.2 s | | 8.3 GB |

The GPU is about 2.5 times faster than the CPU. GPU time per timepoint rose from 18.6 s
(8 timepoints) to 22.2 s (100 timepoints), so plan on the higher number for long runs.

## Estimates for a full acquisition

| | 538 timepoints (3500009582) | 560 timepoints |
|---|---|---|
| CPU (`numpy`), 46-47 s each | about 7.0 h | about 7.2 h |
| GPU (`opencl`), 18.6-22.2 s each | about 2.8-3.3 h | about 2.9-3.5 h |

The CPU numbers are extrapolated from 8-timepoint runs. `full.sbatch` asks for 3 h, which is too
short for a full GPU run; use 4-5 h.

## Disk space

The 100-timepoint output is 213 GB, about 2.1 GB per timepoint, so a full acquisition is about
1.1-1.2 TB. `/allen` had about 111 GB free (159 GB total) on 2026-11-18, so the destination for a
full run needs a different location with more room.

## Notes

- **Partitions:** submit only to `aics` (CPU) or `aics_gpu` (GPU), always with `--partition`.
  `job.sbatch` has no partition line and falls back to `aibs_debug`; the CPU test above ran there
  by mistake.
- **GPU backend:** `opencl` needs an fp64 GPU, so it cannot run on a Mac.
- **Calibration:** `bioio_lls_czi.calibrate()` measures slab offsets and per-channel shading from
  6 timepoints spread over the run and can be passed straight to `Reader(..., calibration=...)`,
  so no JSON file is needed. Its run time is not included above.
- **Verification:** none of these runs compared output against a reference; `bench/verify.py`
  exists for that.
