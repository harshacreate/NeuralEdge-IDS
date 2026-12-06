# Paired comparison across data seeds

Does federated training consistently change detection performance compared with centralized training on the same test data?

## Run the check

Use the repository's setup instructions to install its dependencies, then run from the repository root.

```sh
python -m experiments.repeat --seeds 0 1 2 3 4 > repeated-results.json
```

## Read the result

The report includes a paired difference for each metric and condition. It subtracts the centralized score from the federated score within each run, then summarizes the differences. Positive values mean a higher federated score. Higher false alarm rate is worse. Compare the average difference with its variation before choosing a model.

## Record the experiment

Keep the commit ID, Python version, dependency versions, command, input data source, and output together. Record failed runs too. Report measured results with their test conditions.

## Explain the work

Be ready to explain the research question, the implementation you worked on, one failure caught by a test, and what the evidence cannot establish.

## Limits

Five simulated runs provide a small sensitivity study. The standard deviation describes variation across runs and is not a confidence interval. Real traffic and more independent runs are needed for broader claims.
