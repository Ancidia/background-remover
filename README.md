# Background Remover

A local background-removal application based on the project brief. It merges DUTS-TR and DIS5K foreground masks, fine-tunes U²-Net in Jupyter, and serves transparent PNGs through FastAPI and React.

## Where to find the main code

| What | Where |
| --- | --- |
| Training | [`bgremove/train.py`](bgremove/train.py) — `run_training()` fine-tunes U²-Net, evaluates it, and saves the checkpoints. |
| Inference | [`bgremove/model.py`](bgremove/model.py) — `predict_mask()` runs the trained model on an image. [`backend/main.py`](backend/main.py) calls it and returns a transparent PNG. |
| Demo | [`frontend/src/main.jsx`](frontend/src/main.jsx) — React demo. [`background_removal.ipynb`](background_removal.ipynb) — notebook walkthrough and cutout preview. |

## Run the app

Clone the repository or download and extract its source ZIP. Open a terminal in the directory that contains this README. Use Python 3.11 or 3.12 and Node.js 22.12 or newer.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. On Windows/Linux with no NVIDIA GPU, you can install the CPU-only version of PyTorch first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```bash
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Background Remover](http://127.0.0.1:8000). Choose a JPG, PNG, or WebP, click **Remove background**, and download the cutout. **Try the example** runs the same API against the included photo. The comparison slider and preview tabs let you inspect the result. **Processing options** lets you change the model input size and choose a soft or hard mask. The output keeps the original dimensions after EXIF orientation.

The app loads the bundled pretrained `weights/u2netp.pth` by default. Use [the API reference](http://127.0.0.1:8000/docs) to try the endpoints directly. The POST endpoint accepts multipart fields `file`, `resolution` (192, 256, 320, 384, or 512), and optional `threshold` (0–1).

### Choose which model the website uses

Download [the fine-tuned `best.pth` checkpoint](https://github.com/Ancidia/background-remover/releases/download/v0.1.0/best.pth) from the [v0.1.0 release](https://github.com/Ancidia/background-remover/releases/tag/v0.1.0). Create `runs/full/` in the project root and save the file as `runs/full/best.pth`. This checkpoint is all you need in addition to the app setup above to run the fine-tuned demo.

After completing the app setup, stop FastAPI if it is running. Start it from the project root with `BG_MODEL_PATH` set to the downloaded file. If you saved it elsewhere, use that path instead.

**Windows PowerShell**

```powershell
$env:BG_MODEL_PATH = "runs/full/best.pth"
python -m uvicorn backend.main:app
```

**macOS or Linux**

```bash
BG_MODEL_PATH=runs/full/best.pth python -m uvicorn backend.main:app
```

Open [the health endpoint](http://127.0.0.1:8000/api/health) and check for `"ready": true` and `"checkpoint": "best.pth"`.

### Develop the frontend

For frontend development, keep FastAPI running on port 8000. From a second terminal run the following with Node.js 22.12 or newer and open [Vite](http://localhost:5173).

```bash
cd frontend
npm ci
npm run dev
```

Run `npm run build` inside `frontend` and restart FastAPI to serve a new build.

## Merge the real datasets

```bash
python -m pip install -r requirements-training.txt
python -m bgremove.merge --hub --out data/merged
```

The Hub mode downloads verified Parquet shards from pinned revisions into `data/hub-parquet` and reads DUTS `train`, DIS5K `DIS_TR`, and DIS5K `DIS_VD`. Allow roughly 10 GB of free space for the downloaded shards and merged output. Set `--cache` to place the shards on a different drive. For a small export, add `--limit-per-split 16` and choose a separate output directory. This still downloads one Parquet shard per source split. The resulting folder contains `images/`, `masks/`, and `manifest.csv`. The manifest includes source, split, relative file paths, dimensions, and a fingerprint used to deduplicate exact decoded RGB matches. The merge checks each image–mask size and keeps validation over training on a duplicate. The validation split keeps official DIS-VD and adds a seeded 5% holdout from DUTS-TR. The merge stages exports, then publishes the completed directory together. Use a new output directory to run it again.

| Input already available | Command |
| --- | --- |
| Official extracted images and masks | `python -m bgremove.merge --duts path/to/DUTS-TR --dis5k path/to/DIS5K --out data/merged` |
| Image and mask folders from the supplied notebook | `python -m bgremove.merge --legacy path/to/data --out data/merged` |
| Hub Parquet files organized in `duts/` and `dis5k/` | `python -m bgremove.merge --parquet-dir path/to/shards --out data/merged` |

The official DUTS path contains `DUTS-TR-Image/` and `DUTS-TR-Mask/`. The DIS5K path contains `DIS-TR/` and `DIS-VD/`, each with `im/` and `gt/`. The legacy path uses `images/`, `masks/`, `validation/images/`, and `validation/masks/` with `duts_`, `dis_`, and `disval_` filename prefixes. It retains an existing DUTS holdout when present.

Obtain the dataset images and masks from the sources below and use them under their respective terms. The merge command generates `data/merged/manifest.csv` alongside `images/` and `masks/`. If you already have a merged dataset, keep those three together because the trainer resolves paths relative to the manifest. [DUTS mirror](https://huggingface.co/datasets/nobg/DUTS) · [DIS5K mirror and terms](https://huggingface.co/datasets/nobg/DIS5K)

## Fine-tune and evaluate

Launch `jupyter lab` from the project root and open `background_removal.ipynb`. The default smoke profile runs locally with generated image–mask pairs. For the real run, switch to `MODE = "full"`, place your full pretrained checkpoint at `weights/u2net.pth`, and use a CUDA-capable environment. The full checkpoint is available from the upstream project. You can also use the notebook download toggle or `python -m bgremove.model u2net`.

For headless training, run the same pipeline from the command line.

```bash
python -m pip install -r requirements-training.txt
python -m bgremove.model u2net
python -m bgremove.train --manifest data/merged/manifest.csv --out runs/full
```

The trainer evaluates the pretrained model and fine-tuned epochs on the same validation examples. It writes Dice, IoU, and MAE overall, by dataset, and by original aspect ratio in `metrics.json`. Dice and IoU use a mask threshold of 0.5. MAE uses raw probabilities. The average weights each example equally and excludes letterbox padding. DUTS-TR contributed to U²-Net pretraining, so the DUTS holdout is an adaptation check. Reserve an independent test split for claims about generalization.

`best.pth` contains the fine-tuned weights from the epoch with the highest validation Dice. Compare it with the baseline before selecting a deployment checkpoint. `latest.pth` contains optimizer, scheduler, epoch, and training state and is generated in your local run directory. To resume, use the original manifest and run settings, point `--out` to the existing run directory, and pass `--resume` with the total number of epochs you want to reach. Keep both checkpoints in that directory if you have them.

For a fresh run, choose a new output directory such as `runs/fresh` and omit `--resume`. Add `--pretrained path/to/best.pth` if you want to initialize from fine-tuned weights and start a fresh optimizer and epoch count. If GPU memory is limited, try `--batch-size 2 --sizes 256 320` in a new run.

To use your trained checkpoint in the app, see [Choose which model the website uses](#choose-which-model-the-website-uses).

## Verification results

The merge produced 14,012 verified image–mask pairs from the pinned mirrors. It omitted 11 exact decoded RGB duplicates.

| Split | DUTS-TR | DIS5K | Total |
| --- | ---: | ---: | ---: |
| Train | 10,015 | 3,000 | 13,015 |
| Val | 527 | 470 | 997 |

The CPU pilot used full U²-Net and ran for 2 epochs with 48 training and 48 validation pairs sampled across the two sources. Its validation Dice was 0.736 for the pretrained model and 0.710 at the best fine-tuned epoch. See `reports/pilot-fine-tuning.json` for the pilot's per-source and aspect-ratio metrics.

The notebook smoke run, checkpoint resume, FastAPI image handling, and browser upload-to-download flow were exercised locally.

## Project layout

| Path | Role |
| --- | --- |
| `background_removal.ipynb` | Merge walkthrough, training, baseline comparison, and inference examples |
| `bgremove/merge.py` | Paired dataset indexing, deduplication, and export |
| `bgremove/imaging.py` and `bgremove/model.py` | Shared transforms and model inference |
| `bgremove/train.py` | Fine-tuning, evaluation, and checkpointing |
| `backend/main.py` | Health check, multipart upload, and PNG response |
| `frontend/` | React app and reproducible Vite build |
| `reports/` | Merge and pilot verification results |

## Sources

- U²-Net by Qin et al., *Pattern Recognition* (2020). Architecture and pretrained checkpoint from the upstream repository. The vendored architecture uses current PyTorch names for interpolation and sigmoid with the same behavior. [U²-Net source and checkpoints](https://github.com/xuebinqin/U-2-Net/tree/ac7e1c817ecab7c7dff5ce6b1abba61cd213ff29)
- DUTS from Wang et al., “Learning to Detect Salient Objects with Image-level Supervision,” CVPR 2017. [DUTS project](https://saliencydetection.net/duts/)
- DIS5K from Qin et al., “Highly Accurate Dichotomous Image Segmentation,” ECCV 2022. [DIS project](https://github.com/xuebinqin/DIS)
- Example photo by Ryan Waring. The preview cutout was produced by the bundled pretrained U²-NetP checkpoint. [Photo](https://unsplash.com/photos/unpaired-red-nike-sneaker-164_6wVEHfI)
