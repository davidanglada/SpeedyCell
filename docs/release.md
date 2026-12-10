# Release status

Implemented and locally verified: both final single-head architectures, six audited model configurations, real PyTorch inference, point postprocessing, shared uncertainty, local annotation studio, portable training/resume, evaluation, source packaging, tests and CI configuration.

This repository accompanies the SpeedyCell manuscript. It contains no manuscript history, original experiment folders, model binaries, standalone dataset images or private paths. The current manuscript architecture figure, including real PanNuke predictions and A/B uncertainty examples, is reproduced in the README. Local execution is the intended deployment. No public hosting, billing or remote upload service is required or enabled.

## Public weights

Six inference-only checkpoints are published on [Google Drive](https://drive.google.com/drive/folders/16RylWz-T4vOcq-tCqVl9-z8s-osnkCcM). The registry records their public URLs and SHA256 hashes. Every tensor was checked against its audited source checkpoint, and all six files were downloaded anonymously with the project CLI and verified again. No optimizer state is distributed.

The local application was installed in a fresh Python 3.12 environment on macOS and tested with the downloaded BCData ResNeXt weights. See the validation record for inference, editing and export checks. This is a local browser application; a hosted public inference service is not currently provided.

The citation records software metadata and the confirmed manuscript title. Add final author-approved publication metadata when available; no DOI or acceptance is invented. Docker configuration is supplied but untested on the preparation host. See the validation record for executed checks and limits.
