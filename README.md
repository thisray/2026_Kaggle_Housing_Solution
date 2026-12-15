# Predicting Housing Affordability in the U.S. - thisray

Code for Kaggle submission 56967631 by team thisray in [Predicting Housing Affordability in the U.S.](https://www.kaggle.com/competitions/predicting-housing-affordability-in-the-u-s) (Private RMSE 7.634). The method is described in [METHODOLOGY.md](METHODOLOGY.md).

## Environment

| Stages | Hardware | OS |
| --- | --- | --- |
| `gbdt`, `compose` | NVIDIA GB10 (ARM64), 128 GB memory, CPU only | Ubuntu 24.04.4 LTS |
| `pfn`, `kumo`, `c16`, `tarte`, `c17` | AMD Ryzen 5 1600, 48 GiB RAM, NVIDIA GeForce GTX 1070 Ti 8 GB | Windows 10 Home x64 (10.0.19045) |

Python 3.12.14. Library versions are pinned in `requirements.txt`.

```bash
conda create -n housing python=3.12.14 pip -y
conda activate housing
python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

On Windows, run the install from Git Bash after `export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.autocrlf GIT_CONFIG_VALUE_0=false`. The `kumo` stage checks the SHA-256 of the installed `structured-data-models` source files, and line-ending conversion would change them.

## Data and pretrained models

```bash
kaggle competitions download -c predicting-housing-affordability-in-the-u-s -p data/raw
unzip data/raw/predicting-housing-affordability-in-the-u-s.zip -d data/raw
```

| Save to | Download |
| --- | --- |
| `assets/tabpfn/tabpfn-v3.5-20260909.safetensors` | https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/tabpfn-v3.5-20260909.safetensors |
| `assets/kumo/large/regressor.pt` | https://huggingface.co/nvidia/Kumo-Tabular/resolve/3c3e10bbdb590ace29e7026847f92db3c603096d/large/regressor.pt |
| `assets/fasttext/cc.en.300.bin` | https://huggingface.co/hi-paris/fastText/resolve/96f36288c269c029268ee44f370791679a906117/cc.en.300.bin |

## Run

From the repository root, in this order:

```bash
python src/pipeline.py gbdt
python src/pipeline.py pfn --member raw2026
python src/pipeline.py pfn --member raw2027
python src/pipeline.py pfn --member raw2028
python src/pipeline.py pfn --member tecf2026
python src/pipeline.py pfn --member ctx2026
python src/pipeline.py pfn --member ctx2027
python src/pipeline.py pfn --member ctx2028
python src/pipeline.py compose
python src/pipeline.py kumo
python src/pipeline.py c16
python src/pipeline.py tarte
python src/pipeline.py c17
```

Each stage trains its models and predicts the test set. The submission is written to `runtime/submission.csv`.

## License

MIT. `src/tarte_model.py` contains code from [TARTE](https://github.com/soda-inria/tarte-ai) under the BSD 3-Clause License (`licenses/`).
