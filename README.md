# MLOps Project

An end-to-end machine learning project for building, training, evaluating, packaging, deploying, and monitoring ML models. This repository is currently in its initial setup phase.

## First milestones

- [x] Set up the Python project
- [x] Run a pretrained YOLO model
- [x] Build a FastAPI inference service
- [x] Write unit and integration tests
- [x] Package the inference API with a Dockerfile
- [x] Configure Docker Compose
- [x] Test inference over HTTP in the container

## Overview

This project provides a workspace for applying MLOps practices across the complete model lifecycle:

- Reproducible data and model training
- Experiment and model tracking
- Automated testing and validation
- Containerized deployment
- Continuous integration and delivery
- Model and service monitoring
- Secure and documented configuration

## Planned Architecture

```text
Raw Data
   |
   v
Data Validation -> Feature Processing -> Model Training
                                          |
                                          v
                                  Experiment Tracking
                                          |
                                          v
                                  Model Evaluation
                                          |
                                  Pass / Fail Gate
                                          |
                                          v
                                  Model Registry
                                          |
                                          v
                                  Container / API Deployment
                                          |
                                          v
                              Monitoring and Feedback
```

## Project Structure

The following structure can be created as the implementation grows:

```text
.
├── data/               # Raw and processed datasets
├── notebooks/          # Exploratory data analysis and experiments
├── src/                # Application and ML source code
├── tests/              # Unit and integration tests
├── configs/            # Training and deployment configuration
├── models/             # Local model artifacts
├── deployment/         # Docker and deployment configuration
├── .github/workflows/  # CI/CD pipelines
├── .gitignore
└── README.md
```

Do not commit large datasets, credentials, secrets, or trained model files unless they are intentionally managed through an appropriate storage or registry system.

## Getting Started

### Prerequisites

- Python 3.10 or later
- Git
- A virtual-environment tool such as `venv`
- Docker, if containerized deployment is used
- Access to any required data sources or cloud services

### Installation

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/Susanta-Adak/MlOps.git
cd MlOps

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
PYTHONPATH=src python -c "import mlops_yolo; print(mlops_yolo.__file__)"
```

The import should print the path to `src/mlops_yolo/__init__.py`. Run `source .venv/bin/activate` in each new terminal from the project root. The commands below load the local source directly, even if Python skips the editable install's hidden `.pth` file on macOS.

No environment variables are required for the initial setup. Add runtime dependencies to `pyproject.toml` as each feature is implemented.

Never commit real secrets to Git. Use environment variables or a secret manager in deployed environments.

## Run object detection

From the project root with the virtual environment active, run YOLO11 Nano on the Ultralytics bus sample.

```bash
PYTHONPATH=src python -m mlops_yolo.predict
```

For your own image, run `PYTHONPATH=src python -m mlops_yolo.predict /path/to/image.jpg`.

The first run downloads `yolo11n.pt` if missing. Inference runs on the CPU with a confidence threshold of 0.25. The command saves an annotated JPEG and a JSON list of detections under `runs/predict/`. Each detection includes a label, confidence score and bounding box in pixels. Running again with the same image stem replaces those outputs.

## Run the inference API

From the project root, activate the environment and start the local server.

```bash
source .venv/bin/activate
python -m pip install -e .
python -m uvicorn mlops_yolo.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Each server process loads YOLO11 Nano once at startup and handles one prediction at a time. Open [Swagger UI](http://127.0.0.1:8000/docs) to upload an image, or run these commands in another terminal from the project root.

```bash
curl http://127.0.0.1:8000/health
sample=$(echo .venv/lib/python*/site-packages/ultralytics/assets/bus.jpg)
curl -F "file=@$sample" http://127.0.0.1:8000/predict
```

`POST /predict` accepts a multipart field named `file`. It returns the same JSON array as the CLI, or an empty array when no objects are detected. The API returns HTTP 400 for invalid JPEG or PNG data, 413 for images over 10 MiB or 20 megapixels, and 422 for a missing file. Press Ctrl+C in the server terminal to stop it.

## Development Workflow

A typical workflow for this project will be:

1. Add or update a dataset and validate its schema.
2. Create a reproducible preprocessing and feature pipeline.
3. Train and evaluate a model.
4. Track parameters, metrics, and artifacts.
5. Register the best validated model.
6. Package the model behind an API or batch job.
7. Run tests and deploy through CI/CD.
8. Monitor performance, data drift, and service health.

## Training

Document the training command after the training entry point is implemented, for example:

```bash
python src/train.py --config configs/train.yaml
```

## Testing

Run these commands from the project root. FastAPI's TestClient runs the app in the test process, so no separate server is needed.

```bash
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

Run `python -m pytest tests/unit -q` for the detector and CLI checks or `python -m pytest tests/integration -q` for the API checks. The real YOLO test uses the bundled bus image and downloads `yolo11n.pt` if missing. To skip that download and run only mocked inference, use `python -m pytest -q -k 'not real_yolo'`.

## Run the API with Docker Compose

Start Docker Desktop or Docker Engine and run these commands from the repository root. Docker installs the application in its own Python 3.12 environment. The first build needs internet access to fetch dependencies and the checksum-verified YOLO11 Nano weights.

```bash
docker compose up --build -d --wait
docker compose ps
docker compose exec -T api python - < tests/smoke_inference.py
```

The container listens on port 8000. Docker maps it to port 8001 on your computer so you can run the local Python server alongside it. Once startup completes, open [Swagger UI](http://127.0.0.1:8001/docs) or run the following commands with a local image.

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS -F "file=@/path/to/image.jpg" http://127.0.0.1:8001/predict
```

The smoke test sends the bundled bus image to the running API and checks for a bus and people. It also checks rejection of an invalid upload. Use `docker compose logs -f api` to follow requests and `docker compose down` to remove the container and network. The image stays available locally.

If port 8001 is busy, run `API_PORT=8002 docker compose up --build -d --wait` and open port 8002 instead. After editing the code, rerun the build and startup command.

## Continuous integration

[Inference CI](.github/workflows/ci.yml) runs on pushes to `dev` and `main` and on pull requests targeting either branch. See the repository's Actions tab for results.

The workflow builds the CPU image once, mounts the tests read-only in a disposable container, and installs the test extras there. After pytest passes, it starts the original image, checks the published port, and runs the HTTP smoke test. It prints service logs on failure and removes the Compose resources after each run. It does not publish images or deploy the service.

## Monitoring

Recommended production metrics include:

- Request latency and error rate
- Prediction volume
- Input data distribution
- Feature drift
- Prediction drift
- Model performance when labels become available
- Resource usage and availability

## Reproducibility and Quality

For reliable releases:

- Pin dependencies and environment versions.
- Keep raw data immutable and versioned.
- Use configuration files rather than hard-coded values.
- Run automated tests and model-quality checks in CI.
- Record model lineage, parameters, metrics, and artifacts.
- Require review and an approval gate before promotion to production.
- Document model assumptions and known limitations.

## Contributing

1. Create a feature branch.
2. Make focused changes.
3. Add or update tests.
4. Run validation locally.
5. Open a pull request with a clear summary and test evidence.

## License

Add a license file and specify the license here before distributing the project.
