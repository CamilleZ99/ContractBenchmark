# Google Apps Script Submission Backend

This backend receives anonymous annotation submissions from the static annotation platform.

It saves two files per submission in Google Drive:

- `expert001_<annotator_name>_<time>_expert_annotation.csv`
- `expert001_<annotator_name>_<time>_expert_metadata.json`

It also appends a row to a Google Sheet with the anonymous expert ID, internal annotator name, submission time, elapsed annotation time, item counts, and file links.

## Setup

1. Go to https://script.google.com/.
2. Create a new Apps Script project.
3. Paste `Code.gs` into the editor.
4. Optional: set `FOLDER_ID` and/or `SPREADSHEET_ID` in `CONFIG`.
   - If left blank, the script creates a Drive folder and a log spreadsheet automatically on first submission.
5. Click `Deploy` -> `New deployment`.
6. Choose type: `Web app`.
7. Set:
   - Execute as: `Me`
   - Who has access: `Anyone`
8. Deploy and copy the Web app URL.

## Connect the Annotation Platform

Edit `config.js` in the platform folder:

```js
window.ANNOTATION_SUBMIT_ENDPOINT = "PASTE_YOUR_WEB_APP_URL_HERE";
window.ANNOTATION_SUBMIT_MODE = "google_apps_script";
```

Then upload the whole platform folder to Netlify Drop again.

## Notes

- The annotator name is used only internally by the research team to distinguish submissions.
- Submission IDs are assigned by the backend in receiving order: `expert001`, `expert002`, etc.
- Elapsed annotation time is recorded in the metadata file and log sheet but is not shown to experts.
- Because browser uploads to Apps Script use `no-cors`, the platform cannot read the server response, but the request is still sent to the Apps Script endpoint.
