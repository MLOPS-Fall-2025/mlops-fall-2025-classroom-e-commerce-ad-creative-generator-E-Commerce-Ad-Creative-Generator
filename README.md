[![Review Assignment Due Date](https://classroom.github.com/assets/
deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.
github.com/a/Sp-sHUGr)

# E-Commerce Ad Creative Generator - MLOps Pipeline

An intelligent system for automatically generating marketing creatives for e-commerce products using Generative AI, supported by a fully operational MLOps pipeline.

## Project Overview

This project implements a production-grade MLOps pipeline that:
- Automatically generates ad creatives from product metadata
- Tracks experiments and models using MLflow
- Deploys scalable inference services on Kubernetes
- Monitors system health and ML metrics with Prometheus and Grafana
- Orchestrates workflows with Apache Airflow
- Implements CI/CD with GitHub Actions

## Project Structure

```
.
├── src/
│   ├── data_ingestion/    # Data loading and preprocessing
│   ├── training/          # Model training with MLflow
│   ├── api/               # FastAPI inference service
│   ├── monitoring/        # Prometheus metrics exporter
│   └── utils/             # Utility functions
├── airflow/
│   └── dags/              # Airflow DAG definitions
├── kubernetes/            # K8s deployment manifests
├── monitoring/
│   └── grafana/           # Grafana dashboard configs
├── config.yaml            # Application configuration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- Docker and Docker Compose
- Kubernetes cluster (AKS/GKE/EKS/DigitalOcean)
- MLflow server (for experiment tracking)
- Apache Airflow (for orchestration)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd e-commerce-ad-creative-generator-aadilumair
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. Update `config.yaml` with your specific settings

## Features

- ✅ Data ingestion from CSV/API
- ✅ Fine-tuned LLM for text generation
- ✅ MLflow experiment tracking
- ✅ Docker containerization
- ✅ Kubernetes deployment
- ✅ CI/CD pipeline
- ✅ Prometheus monitoring
- ✅ Grafana dashboards
- ✅ Airflow orchestration

## Usage

### Training a Model

```bash
python -m src.training.train
```

### Running Inference API

```bash
python -m src.api.main
```

### Running with Docker

```bash
docker-compose up
```

## Documentation

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for detailed implementation plan.

## License

MIT License
