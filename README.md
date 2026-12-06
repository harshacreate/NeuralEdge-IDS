NeuralEdge-IDS

NeuralEdge-IDS compares two ways to train a small threat detector using made-up IoT traffic. It checks how the results change when normal traffic changes.

![CI](https://github.com/harshacreate/NeuralEdge-IDS/actions/workflows/ci.yml/badge.svg)

How it works

The project makes sample traffic for cameras, thermostats, locks, and hubs. One model trains on all the data. The other trains on separate device data and combines the results.

The traffic is generated for this project. No live network traffic is used.

Results

These results come from one run with a fixed seed.

Model and test: One model, normal test data; Detection rate: 0.979; False alert rate: 0.000; F1: 0.989

Model and test: One model, changed traffic; Detection rate: 0.993; False alert rate: 0.060; F1: 0.931

Model and test: Combined model, normal test data; Detection rate: 0.979; False alert rate: 0.000; F1: 0.989

Model and test: Combined model, changed traffic; Detection rate: 0.993; False alert rate: 0.067; F1: 0.924

The combined model sent 1,400 numbers during training. The one-model setup counted 9,000. This is only a count of numbers, not total network use. The combined method does not guarantee privacy.

Run it

With Docker:

```bash
docker compose up --build
```

Open http://127.0.0.1:8094.

For local tests and runs:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make run
make plot
```

Limits

The traffic is made up, the feature set is small, and each device type appears in both the training and test data. The results do not show how the model would work on real devices. Shared model updates can also leak information, so this test is not a privacy guarantee.

See the [project overview](docs/PROJECT_OVERVIEW.md), [learning guide](docs/LEARNING_GUIDE.md), and [walkthrough](docs/PROJECT_WALKTHROUGH.md).

Repeat the experiment

Run both methods with five different data seeds. Each run uses the same test
data for both methods, including a separate test after normal traffic changes.

```sh
python -m experiments.repeat --seeds 0 1 2 3 4 > repeated-results.json
```

The report keeps every seed and result. It also gives the mean, sample standard
deviation, minimum, and maximum for each score. These describe variation in
generated traffic. Testing on independently collected traffic is still needed
to measure real-world performance.

Evaluation guide

See the [evaluation guide](docs/evaluation-guide.md) for a repeatable check, result interpretation, and limitations.
