# Bean leaf checker: MLOps pipeline (student copy)

Teaching repository for MK:U **AI for Strategic Impact**, Sessions 9 and 10.

## What this repository does
Every time you change a file on the `main` branch, **GitHub Actions** runs the pipeline in `.github/workflows/ci_cd.yml`:

1. **Test job:** downloads the model version named in `model_config.json` from the Hugging Face Hub and runs the 4 tests in `tests/`.
2. **Deploy job:** only if every test passed, publishes the app in `app/` to your Hugging Face Space (the same `leaf-checker` app you made by hand in Notebook 1). It is a free static page: the model runs in the visitor's browser.

## The files you edit (on the GitHub website, with the pencil icon)
| File | What it controls |
|---|---|
| `model_config.json` | which model version is live (`revision`) and where the app is published |
| `quality_gate.json` | the minimum scores a model must reach before it can be released |

## First steps
1. **Settings → Secrets and variables → Actions → New repository secret**: name `HF_TOKEN`, value = your Hugging Face **Write** token.
2. Open `model_config.json`, click the pencil icon, replace both `YOUR_HF_USERNAME` with your Hugging Face user name (exactly, including capital letters), and **Commit changes**.
3. Open the **Actions** tab and watch the pipeline run.

A red run straight after you created the repository is expected: the settings still said `YOUR_HF_USERNAME`.

## Files you do not need to edit
| File | What it does |
|---|---|
| `src/predict.py` | loads the model by name and version and makes predictions (used by the tests) |
| `tests/test_model.py` | the automatic checks (works, including the browser copy; accuracy; speed; poor light) |
| `app/index.html` | the web app (one page; the model runs in the browser with Transformers.js) |
| `scripts/deploy_space.py` | copies the app to your Hugging Face Space |

Data: Beans dataset by AI-Lab-Makerere (MIT licence). Base model: google/mobilenet_v2_1.0_224.
