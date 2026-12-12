NeuralEdge-IDS
==============

NeuralEdge-IDS compares two ways to train an intrusion detector for connected devices. It asks what happens when normal network traffic changes after training.

The experiment uses simulated traffic from cameras, thermostats, locks and hubs.

What it does
------------

- Trains one model on all the data and a second model by combining updates from individual devices.
- Tests both models on the same traffic.
- Compares detection rates, false alarms and the amount of data exchanged during training.

[View the dashboard](docs/screenshots/dashboard.jpg)

Run locally
-----------

Install Docker with Docker Compose. From the project folder, run this command.

    docker compose up -d --build

Open [NeuralEdge-IDS](http://127.0.0.1:8094). Run the experiment and compare false alarms before and after the traffic changes.

To stop the services, run this command.

    docker compose down

Tests
-----

On macOS or Linux, run these commands from the project folder with Python 3.12.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pytest -q
    python -m experiments.run --json

In the recorded example, both models detected 99.3% of the simulated attacks after the change. The false alarm rate was 6.0% for centralized training and 6.7% for federated training. Results vary across runs.

[Project overview](docs/PROJECT_OVERVIEW.md) · [Walkthrough](docs/PROJECT_WALKTHROUGH.md) · [Learning guide](docs/LEARNING_GUIDE.md) · [Evaluation guide](docs/evaluation-guide.md)
