# Review studio

The browser displays your uploaded image at original resolution. The inference server receives its pixels and returns real model predictions. The default server is localhost; if deployed remotely images are sent to that deployment. There is no telemetry, external font/CDN, image database or automatic disk persistence. Completed in-memory inference jobs expire; save sessions to preserve work.

Presence, class and position queues are independent. Top5/10/15 means nuclei, not percent. Custom count or score threshold is available. Queue excludes reviewed/deleted/manual nuclei and sorts descending score,then original stable ID. A visually correct prediction may be uncertain. Do not label review candidates as FP without GT or adjudication.

Drag background to pan; wheel/buttons zoom; Fit resets view. Drag a nucleus to move it, or use numeric x/y fields. Add creates a manual nucleus; class selection, removal and reviewed status are editable. Undo/redo includes class-schema edits. Class markers use shape and colour. Original predictions can be displayed as white crosses separately from annotations. Covariance ellipses are1-standard-deviation geometry at the original model centre, never nuclear contours or calibrated confidence regions.

Original model probabilities,position,covariance and scores are never rewritten by annotation edits. Added nuclei have no original ID,confidence or uncertainty. New annotation classes do not extend the trained classifier. Delete is a reversible annotation flag. Sessions retain deleted records and immutable originals.

Session JSON schema:`speedycell-session`,version1,images including original encoded image bytes,SHA256,dimensions,model,result metadata,classes,original predictions and edited cells. Import checks dimensions, checksum, bounds, IDs and class mapping. Original scores are validated by the shared Python backend against probabilities/covariances; this requires the local server connection. Annotation fields are allow-listed and original predictions are frozen. Imported provenance is not cryptographically attested. Do not share sessions containing identifiable data without authorization.

Point JSON schema:`speedycell-points`,version1,original-pixel x/y,per-image class schema and provenance. CSV has image,width,height,id,x,y,category_id,class,reviewed,source,model,provenance_status. COCO exports centre keypoints with explicit model-prefixed class names; it does not invent bounding boxes or instance masks. All non-deleted points are exported, including unreviewed ones; reviewed status is retained. The complete session is the lossless import/export format.

Keyboard:A add,R mark reviewed,Delete remove,Ctrl/Cmd Z undo,Ctrl/Cmd Shift Z redo. Numeric centre fields and class controls support keyboard-only editing. Upload browser formats:PNG,JPEG,WebP. CLI/API also accept TIFF. Maximum image side4096pixels; larger inputs need externally prepared tiles. Cancellation is checked between native tiles and after the current forward pass; it cannot interrupt a PyTorch kernel midway. Existing annotations remain intact when a job is cancelled.

## Simple local launch

After installation, run `python run_app.py --weights-config local-weights.json` from the repository. This is equivalent to `speedycell serve`. On Windows, activate the virtual environment with `.venv\Scripts\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`. On Apple Silicon macOS install with `python -m pip install -e .` using the platform's PyTorch wheels. The validated platform is Linux CPU. Visit http://127.0.0.1:8765 and keep the terminal open. Stop with Ctrl+C. Images stay on the computer running this process; inference requires no cloud API.

Use Python3.10–3.12. Intel macOS is not a supported target for the pinned PyTorch2.7 build; do not silently downgrade dependencies and assume parity. Linux CPU is the verified platform.

Point JSON also offers **Copy JSON** for browsers that restrict automatic downloads. Download controls leave an explicit download link so the export can be retried.
