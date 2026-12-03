# Release status

Implemented and locally verified: both final single-head architectures, six audited model configurations, real PyTorch inference, point postprocessing, shared uncertainty, local annotation studio, portable training/resume, evaluation, source packaging, tests and CI configuration.

This repository accompanies the SpeedyCell manuscript. It contains no manuscript history, original experiment folders, model binaries, standalone dataset images or private paths. Figure1 from the manuscript is reproduced in the README at the authors’ request. Local execution is the intended deployment. No public hosting, billing or remote upload service is required or enabled.

Before sharing downloadable weights:

1. Confirm redistribution rights for each checkpoint and its training sources.
2. Export a weights-only checkpoint with `speedycell convert-weights`.
3. Set its direct public HTTPS/Google Drive URL and SHA256 in `speedycell/registry.json`.
4. Check download and real-image parity for that exact distributed file.

Both URL and public-file checksum are intentionally null today. The source checkpoint hashes allow the authors to test audited local weights. Other users can install and operate the editor manually, but cannot obtain inference from a missing model. No fabricated links or random-weight inference are used.

The citation records software metadata and the confirmed manuscript title. Add final author-approved publication metadata when available; no DOI or acceptance is invented. Docker configuration is supplied but untested on the preparation host. See the validation record for executed checks and limits.
