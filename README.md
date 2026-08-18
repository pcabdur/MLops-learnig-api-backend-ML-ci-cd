# ML Ops Learning API

> End-to-end Machine Learning + FastAPI + React + Docker + CI/CD learning project.

This repository is a deliberately small but production-oriented MLOps project built to understand how a machine-learning model moves from **training → evaluation → inference API → frontend → automated testing → Docker → CI/CD → container registry → deployment → Infrastructure as Code**.

The ML problem is intentionally simple: classify Iris flowers using a `RandomForestClassifier`. The goal is not the dataset itself. The goal is to learn the engineering lifecycle around an ML model.

---

## 1. What This Project Teaches

This project is designed to answer a practical question:

> **How do I take a trained ML model and turn it into a deployable software system?**

The complete target architecture is:

```text
                         ┌──────────────────────┐
                         │      Developer       │
                         │                      │
                         │  Code / Git / PR     │
                         └──────────┬───────────┘
                                    │
                                 git push
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │       GitHub         │
                         │                      │
                         │   Source Control     │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   GitHub Actions     │
                         │                      │
                         │  CI: Test/Lint/Build │
                         └──────────┬───────────┘
                                    │
                             Docker build
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │  Container Registry  │
                         │                      │
                         │  Docker Images       │
                         └──────────┬───────────┘
                                    │
                              docker pull
                                    │
                                    ▼
                 ┌──────────────────────────────────────┐
                 │             Deployment               │
                 │                                      │
                 │   Frontend          Backend          │
                 │   React             FastAPI          │
                 │     │                  │             │
                 │     └────── HTTP ──────┘             │
                 │                        │             │
                 │                        ▼             │
                 │                   model.pkl          │
                 └──────────────────────────────────────┘

                           Infrastructure
                                  ▲
                                  │
                             Terraform
```

---

# 2. Current Application

The application performs Iris flower classification.

Input:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

Output:

```json
{
  "prediction": "setosa",
  "confidence": 1.0,
  "class_probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  },
  "model_version": "v1.0.0"
}
```

The important part is the separation of responsibilities:

```text
ML Training
    ↓
model.pkl
    ↓
Model Service
    ↓
FastAPI
    ↓
React Frontend
```

The frontend does not contain the ML model.

The backend does not contain UI logic.

The trained model is treated as an artifact.

---

# 3. Project Structure

```text
ml-ops-learning/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── backend/
│   ├── __init__.py
│   ├── app.py
│   ├── model_service.py
│   └── schemas.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── public/
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── ml/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── model.pkl
│   ├── metrics.json
│   └── model_metadata.json
│
├── tests/
│   ├── test_api.py
│   └── test_model.py
│
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

---

# 4. ML Pipeline

The ML pipeline is intentionally explicit.

```text
Iris Dataset
     │
     ▼
train.py
     │
     ├── Load dataset
     ├── Split train/test data
     ├── Train RandomForestClassifier
     ├── Calculate metrics
     ├── Save model
     └── Save metrics
          │
          ├──────────────► model.pkl
          │
          └──────────────► metrics.json
```

## Training

Run:

```bash
source .venv/bin/activate
python ml/train.py
```

The training pipeline produces:

```text
ml/model.pkl
ml/metrics.json
```

The current trained model uses:

- Algorithm: `RandomForestClassifier`
- Dataset: `Iris`
- Test size: `0.2`
- Random state: `42`
- Model version: `v1.0.0`

The current recorded evaluation results are:

| Metric | Value |
|---|---:|
| Accuracy | 0.9000 |
| Precision | 0.9024 |
| Recall | 0.9000 |
| F1 Score | 0.8997 |

Confusion matrix:

```text
[[10, 0, 0],
 [ 0, 9, 1],
 [ 0, 2, 8]]
```

These metrics describe this particular training/test split. They are not intended to represent production model quality.

---

# 5. Model Artifact

The trained model is serialized to:

```text
ml/model.pkl
```

The API loads this artifact during startup.

The metadata file describes the model:

```text
ml/model_metadata.json
```

Conceptually:

```text
model.pkl
    ↓
"What model do I actually execute?"

metrics.json
    ↓
"How well did it perform?"

model_metadata.json
    ↓
"What is this model and what does it expect?"
```

This distinction becomes important in larger MLOps systems where models are versioned and promoted through environments.

---

# 6. Prediction Script

The standalone prediction script can load the trained artifact without starting FastAPI.

Run:

```bash
python ml/predict.py
```

Example:

```text
Input:
[5.1, 3.5, 1.4, 0.2]

Prediction:
setosa

Confidence:
1.0000
```

This provides a simple way to validate the model independently from the API.

---

# 7. Backend Architecture

The backend is built using FastAPI.

```text
backend/
│
├── app.py
│       │
│       └── HTTP routes
│
├── schemas.py
│       │
│       └── Request / response validation
│
└── model_service.py
        │
        └── Model loading / inference
```

This separation prevents `app.py` from becoming a giant file.

---

# 8. API

## Health Check

```http
GET /health
```

Example:

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "v1.0.0"
}
```

This endpoint is useful for:

- container health checks
- deployment systems
- monitoring
- load balancers
- operational debugging

---

## Prediction

```http
POST /predict
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
```

Response:

```json
{
  "prediction": "setosa",
  "confidence": 1.0,
  "class_probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  },
  "model_version": "v1.0.0"
}
```

---

# 9. Request Validation

The API uses Pydantic schemas.

The prediction request requires exactly four numerical features:

```json
{
  "features": [
    5.1,
    3.5,
    1.4,
    0.2
  ]
}
```

Invalid requests are rejected before reaching the model.

Examples of invalid input:

```json
{
  "features": [5.1, 3.5]
}
```

or:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2, 10.0]
}
```

or:

```json
{
  "features": ["hello", "world", 1.4, 0.2]
}
```

This is important because an ML model should not be treated as an uncontrolled black box at the API boundary.

---

# 10. FastAPI Local Development

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start the backend:

```bash
uvicorn backend.app:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

OpenAPI schema:

```text
http://127.0.0.1:8000/openapi.json
```

---

# 11. Frontend

The frontend is built with:

- React
- Vite
- JavaScript
- ESLint

The frontend provides:

1. Input fields for the four Iris features
2. Prediction button
3. API request to FastAPI
4. Prediction result
5. Confidence
6. Class probabilities
7. Error handling

Architecture:

```text
Browser
   │
   ▼
React
   │
   │ POST /predict
   ▼
FastAPI
   │
   ▼
RandomForest
   │
   ▼
JSON
   │
   ▼
React UI
```

---

# 12. Frontend Development

From the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start development server:

```bash
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

# 13. Frontend Quality Checks

Run ESLint:

```bash
npm run lint
```

Run production build:

```bash
npm run build
```

The production build is generated under:

```text
frontend/dist/
```

The CI pipeline uses both linting and production builds.

---

# 14. CORS

During local development:

```text
Frontend
http://localhost:5173

        ↓

Backend
http://127.0.0.1:8000
```

These are different origins.

FastAPI therefore enables CORS for the local frontend development origins.

In production, CORS should be restricted to the actual frontend domain instead of allowing arbitrary origins.

---

# 15. Testing Strategy

Testing is divided into two layers.

```text
tests/
│
├── test_api.py
│       │
│       └── FastAPI endpoint tests
│
└── test_model.py
        │
        └── ML model tests
```

## API Tests

The API tests verify:

- root endpoint
- health endpoint
- valid prediction
- invalid feature count
- too many features
- invalid input types

## Model Tests

The model tests verify:

- model file exists
- model can be loaded
- model can make predictions
- probabilities are returned

Run all tests:

```bash
pytest -v
```

Current baseline:

```text
10 passed
```

---

# 16. Why Automated Tests Matter

Without automated testing:

```text
Developer
    ↓
Changes model/API
    ↓
Pushes code
    ↓
"Hopefully it works"
```

With automated testing:

```text
Developer
    ↓
Changes code
    ↓
pytest
    ↓
PASS ───────────────► Continue
    │
    └── FAIL ───────► Fix before deployment
```

Tests become a deployment gate.

---

# 17. Docker

The backend is containerized using Docker.

The Docker image contains:

```text
Python
   +
Dependencies
   +
FastAPI
   +
ML code
   +
model.pkl
```

The Docker architecture is:

```text
Docker Image
│
├── Python 3.12
├── FastAPI
├── Uvicorn
├── scikit-learn
├── NumPy
├── ML application
└── model.pkl
```

---

# 18. Build Docker Image

From the project root:

```bash
docker build -t ml-ops-api .
```

Run:

```bash
docker run \
  --name ml-ops-api-container \
  -p 8000:8000 \
  ml-ops-api
```

The container exposes:

```text
8000
```

Host mapping:

```text
localhost:8000
       ↓
container:8000
```

---

# 19. Test the Dockerized API

Check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
```

View logs:

```bash
docker logs ml-ops-api-container
```

List running containers:

```bash
docker ps
```

---

# 20. CI — Continuous Integration

The repository contains:

```text
.github/workflows/ci.yml
```

The CI pipeline is triggered by pushes and pull requests targeting the main branches.

The current pipeline performs:

```text
Git Push / Pull Request
          │
          ▼
    GitHub Actions
          │
          ├───────────────┐
          ▼               ▼
   Backend Tests    Frontend Checks
          │               │
          │          ┌────┴────┐
          │          ▼         ▼
          │        ESLint    Build
          │
          ▼
        pytest
          │
          └───────┬───────────┘
                  ▼
             Docker Build
```

---

# 21. Backend CI Job

The backend CI job:

1. Checks out the repository
2. Installs Python 3.12
3. Installs `requirements.txt`
4. Runs pytest

Conceptually:

```text
GitHub Runner
     │
     ▼
Python 3.12
     │
     ▼
pip install -r requirements.txt
     │
     ▼
pytest -v
```

If tests fail, CI fails.

---

# 22. Frontend CI Job

The frontend CI job:

1. Checks out the repository
2. Installs Node.js
3. Runs `npm ci`
4. Runs ESLint
5. Runs production build

Conceptually:

```text
GitHub Runner
     │
     ▼
Node.js
     │
     ▼
npm ci
     │
     ├── npm run lint
     │
     └── npm run build
```

---

# 23. Docker CI Job

The Docker job waits for:

```text
backend-tests
        +
frontend-checks
```

because the workflow uses job dependencies.

Conceptually:

```text
Backend Tests ────────┐
                      │
                      ▼
                Docker Build
                      ▲
                      │
Frontend Checks ──────┘
```

This prevents a Docker image from being considered valid when the automated tests or frontend checks are broken.

---

# 24. CI/CD Difference

CI and CD are related but different.

## Continuous Integration

CI answers:

> Is this change safe to integrate?

Typical CI tasks:

```text
Lint
Test
Build
Docker Build
```

## Continuous Delivery / Deployment

CD answers:

> Can the validated application be delivered to an environment?

Typical CD tasks:

```text
Build image
      ↓
Push image
      ↓
Container registry
      ↓
Deploy
      ↓
Health check
```

The current project is establishing CI first.

---

# 25. Target CD Architecture

The next planned stage is:

```text
                    GitHub
                       │
                       ▼
                GitHub Actions
                       │
                       ▼
                     CI
                       │
             Tests / Lint / Build
                       │
                       ▼
                 Docker Build
                       │
                       ▼
              Container Registry
                       │
                       ▼
                 Docker Pull
                       │
                       ▼
              Local Deployment
```

This will allow the project to learn the same core pattern used by production container platforms.

---

# 26. Container Registry

The planned next step is to publish Docker images to a container registry.

The lifecycle becomes:

```text
Source Code
    ↓
GitHub Actions
    ↓
Docker Build
    ↓
Docker Image
    ↓
Container Registry
    ↓
docker pull
    ↓
Deployment
```

This separates:

```text
Building an image
```

from:

```text
Running an image
```

That separation is fundamental to modern container deployment.

---

# 27. Docker Compose — Planned Next Stage

The next local deployment stage will introduce:

```text
docker-compose.yml
```

Target architecture:

```text
                 Docker Compose
                       │
            ┌──────────┴──────────┐
            │                     │
            ▼                     ▼
      Frontend Container    Backend Container
            │                     │
         React                 FastAPI
         :3000                  :8000
                                  │
                                  ▼
                              model.pkl
```

The complete application will eventually start with:

```bash
docker compose up -d
```

and stop with:

```bash
docker compose down
```

---

# 28. Terraform — Planned Stage

Terraform will be introduced after the application and container deployment workflow are understood.

The goal is to learn Infrastructure as Code.

Terraform concepts:

```text
Provider
Resources
Variables
Outputs
State
Plan
Apply
Destroy
```

Typical workflow:

```bash
terraform init
terraform validate
terraform plan
terraform apply
terraform destroy
```

The first Terraform stage will focus on local infrastructure concepts.

Later, the same architecture can be mapped to AWS.

---

# 29. Future AWS Architecture

When an AWS environment is available, the architecture can evolve toward:

```text
                         GitHub
                            │
                            ▼
                     GitHub Actions
                            │
                            ▼
                       Docker Build
                            │
                            ▼
                           ECR
                            │
                            ▼
                    ┌───────┴────────┐
                    │                │
                    ▼                ▼
                 Frontend         Backend
                deployment       deployment
                                     │
                                     ▼
                                  model.pkl
```

Potential AWS services can include:

- Amazon ECR for container images
- EC2 or ECS for container execution
- S3 for model/artifact storage
- CloudWatch for logs and monitoring
- IAM for permissions
- Terraform for infrastructure management

These AWS components are part of the future deployment architecture, not prerequisites for learning the current local pipeline.

---

# 30. Environment Separation

A production-oriented project should eventually distinguish:

```text
development
     │
     ▼
testing
     │
     ▼
staging
     │
     ▼
production
```

The same Docker image should ideally be promoted between environments rather than rebuilding different application code for every environment.

---

# 31. Configuration

Application configuration should eventually move away from hardcoded values.

For example:

```text
API_URL
MODEL_VERSION
ENVIRONMENT
LOG_LEVEL
```

can become environment variables.

Development:

```text
ENVIRONMENT=development
```

Production:

```text
ENVIRONMENT=production
```

This avoids embedding deployment-specific configuration directly into application code.

---

# 32. Model Versioning

The current model uses:

```text
v1.0.0
```

A larger MLOps system would track:

```text
Model
 ├── Version
 ├── Training data
 ├── Metrics
 ├── Parameters
 ├── Artifact
 └── Deployment status
```

For example:

```text
v1.0.0
   ↓
evaluate
   ↓
approved
   ↓
staging
   ↓
production
```

This project intentionally starts with a simple filesystem-based artifact model before introducing a model registry.

---

# 33. Dependency Management

Python dependencies are stored in:

```text
requirements.txt
```

Frontend dependencies are stored in:

```text
frontend/package.json
frontend/package-lock.json
```

The lock file allows CI to reproduce the frontend dependency installation using:

```bash
npm ci
```

The Python environment is isolated locally using:

```text
.venv/
```

---

# 34. Local Development Setup

Clone the repository:

```bash
git clone https://github.com/pcabdur/MLops-learnig-api-backend-ML-ci-cd.git
cd MLops-learnig-api-backend-ML-ci-cd
```

Create Python environment:

```bash
python3 -m venv .venv
```

Activate:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 35. Train the Model

```bash
python ml/train.py
```

Verify artifacts:

```bash
ls -lh ml/
```

Expected artifacts include:

```text
model.pkl
metrics.json
model_metadata.json
```

---

# 36. Run Backend

```bash
source .venv/bin/activate
uvicorn backend.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

# 37. Run Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

---

# 38. Run Tests

Backend:

```bash
pytest -v
```

Frontend:

```bash
cd frontend
npm run lint
npm run build
```

---

# 39. Git Workflow

A simple development workflow:

```text
Create branch
     ↓
Implement change
     ↓
Run local tests
     ↓
Run lint/build
     ↓
Commit
     ↓
Push
     ↓
Pull Request
     ↓
GitHub Actions
     ↓
Review
     ↓
Merge
```

Example:

```bash
git checkout -b feature/new-model

# make changes

pytest -v

cd frontend
npm run lint
npm run build

cd ..
git add .
git commit -m "Add new model feature"
git push origin feature/new-model
```

---

# 40. Useful Docker Commands

List images:

```bash
docker images
```

List running containers:

```bash
docker ps
```

List all containers:

```bash
docker ps -a
```

Build:

```bash
docker build -t ml-ops-api .
```

Run:

```bash
docker run -p 8000:8000 ml-ops-api
```

Stop:

```bash
docker stop ml-ops-api-container
```

Remove:

```bash
docker rm ml-ops-api-container
```

View logs:

```bash
docker logs ml-ops-api-container
```

---

# 41. Engineering Principles Used

This project intentionally follows several engineering principles.

### Separation of concerns

```text
ML        → training
Backend   → inference/API
Frontend  → UI
Tests     → validation
Docker    → packaging
GitHub    → source control/CI
Terraform → infrastructure
```

### Reproducibility

The goal is that another developer can:

```text
clone
  ↓
install
  ↓
test
  ↓
build
  ↓
run
```

without manually recreating the environment.

### Automation

Repeated manual checks should become:

```text
GitHub Actions
```

### Immutable artifacts

The trained model:

```text
model.pkl
```

and Docker image:

```text
ml-ops-api:<version>
```

are treated as deployable artifacts.

---

# 42. Current Status

```text
[x] Iris dataset
[x] Model training
[x] Model evaluation
[x] Metrics artifact
[x] Model artifact
[x] Prediction script
[x] FastAPI API
[x] Pydantic schemas
[x] Model service
[x] Health endpoint
[x] Prediction endpoint
[x] API tests
[x] Model tests
[x] 10 automated tests passing
[x] React frontend
[x] Frontend ESLint
[x] Frontend production build
[x] Backend Docker image
[x] Git repository
[x] GitHub Actions CI workflow

[ ] Dockerized frontend
[ ] Docker Compose
[ ] Container registry
[ ] CD pipeline
[ ] Local image deployment from registry
[ ] Terraform local infrastructure
[ ] Terraform AWS infrastructure
[ ] Model registry
[ ] Production monitoring
[ ] Production observability
```

---

# 43. Learning Roadmap

The intended progression is:

```text
PHASE 1
Machine Learning
    ↓
Train
Evaluate
Serialize
Predict

PHASE 2
Backend
    ↓
FastAPI
Schemas
Model Service
REST API

PHASE 3
Testing
    ↓
pytest
API tests
Model tests

PHASE 4
Frontend
    ↓
React
Vite
API integration
ESLint
Production build

PHASE 5
Containers
    ↓
Docker
Dockerfile
Image
Container

PHASE 6
CI
    ↓
GitHub Actions
Test
Lint
Build
Docker Build

PHASE 7
CD
    ↓
Container Registry
Image publishing
Deployment

PHASE 8
Orchestration
    ↓
Docker Compose

PHASE 9
Infrastructure as Code
    ↓
Terraform

PHASE 10
Cloud
    ↓
AWS
ECR
Compute
IAM
Networking
Monitoring

PHASE 11
Production MLOps
    ↓
Model Registry
Model Versioning
Monitoring
Drift Detection
Retraining
Promotion
Rollback
```

---

# 44. The Core Mental Model

The most important thing to understand from this project is:

```text
             MODEL IS NOT THE PRODUCT
                       │
                       ▼
             MODEL + SOFTWARE + INFRA
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
      Model          Backend        Frontend
        │              │              │
        └──────────────┼──────────────┘
                       ▼
                     Docker
                       │
                       ▼
                      CI
                       │
                       ▼
                      CD
                       │
                       ▼
                  Infrastructure
                       │
                       ▼
                    Cloud
```

A trained `.pkl` file sitting on a laptop is an ML experiment.

A tested API serving that model is an ML application.

An application with reproducible containers, automated CI/CD, versioned artifacts, deployment infrastructure, monitoring, and rollback is an **MLOps system**.

This repository is the learning path from the first to the last.

---

## Repository

GitHub:

https://github.com/pcabdur/MLops-learnig-api-backend-ML-ci-cd.git

## License

Add a license appropriate for your intended use before treating this repository as a public production project.
