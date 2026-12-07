# Contract QA Annotation Platform

This folder is a standalone static annotation site.

## Share with experts

1. Open Netlify Drop: https://app.netlify.com/drop
2. Drag and drop this entire `annotation_platform` folder.
3. Copy the generated public URL and send it to the expert.

The site loads `expert_annotation_sample.csv` from this same folder. Experts can annotate in the browser and submit their completed scores with the `Submit` button.

Scores, flags, notes, and elapsed active annotation time are saved automatically in the expert's browser. The expert can close the page and return later using the same browser and device.

`Submit` first tries to upload a score CSV and a metadata JSON file to the endpoint configured in `config.js`. With the Google Apps Script backend, submissions are saved in receiving order, for example:

- `expert001_<annotator_name>_<time>_expert_annotation.csv`
- `expert001_<annotator_name>_<time>_expert_metadata.json`

The metadata file includes internal annotator name, start time, submission time, elapsed active annotation time, item counts, page URL, and browser user agent. This timing information is not shown to the expert. If no backend endpoint is available, the platform automatically downloads both files to the expert's computer.

To enable Google Drive/Sheets collection, paste the Apps Script Web App URL into `config.js`:

```js
window.ANNOTATION_SUBMIT_ENDPOINT = "PASTE_YOUR_WEB_APP_URL_HERE";
window.ANNOTATION_SUBMIT_MODE = "google_apps_script";
```

Only blinded annotation data is included in this folder. Model names, experimental settings, LLM scores, and LLM rationales are not included.
