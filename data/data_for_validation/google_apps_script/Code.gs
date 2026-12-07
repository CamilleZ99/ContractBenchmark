var CONFIG = {
  FOLDER_ID: "",
  SPREADSHEET_ID: "",
  FOLDER_NAME: "contract_qa_annotation_submissions",
  SPREADSHEET_NAME: "contract_qa_annotation_submission_log",
  SHEET_NAME: "submissions"
};

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    var payload = JSON.parse((e && e.postData && e.postData.contents) || "{}");
    if (!payload.csv_content || !payload.metadata_content) {
      throw new Error("Missing csv_content or metadata_content.");
    }

    var submittedAt = payload.submitted_at || new Date().toISOString();
    var expertLabel = nextExpertLabel_();
    var annotatorName = payload.annotator_name || "anonymous";
    var safeAnnotatorName = safeName_(annotatorName);
    var safeTime = safeTimestamp_(submittedAt);
    var baseName = expertLabel + "_" + safeAnnotatorName + "_" + safeTime;
    var metadata = parseMetadata_(payload.metadata_content);

    var folder = getFolder_();
    var csvFile = folder.createFile(baseName + "_expert_annotation.csv", payload.csv_content, MimeType.CSV);
    var metadataFile = folder.createFile(baseName + "_expert_metadata.json", payload.metadata_content, MimeType.PLAIN_TEXT);

    getLogSheet_().appendRow([
      expertLabel,
      annotatorName,
      submittedAt,
      new Date(),
      metadataValue_(metadata, "duration_minutes"),
      metadataValue_(metadata, "completed_items"),
      metadataValue_(metadata, "total_items"),
      metadataValue_(metadata, "flagged_items"),
      csvFile.getName(),
      csvFile.getUrl(),
      metadataFile.getName(),
      metadataFile.getUrl()
    ]);

    return json_({
      ok: true,
      expert_label: expertLabel,
      csv_file_url: csvFile.getUrl(),
      metadata_file_url: metadataFile.getUrl()
    });
  } catch (err) {
    return json_({ ok: false, error: String(err && err.message ? err.message : err) });
  } finally {
    lock.releaseLock();
  }
}

function nextExpertLabel_() {
  var props = PropertiesService.getScriptProperties();
  var current = Number(props.getProperty("submission_counter") || "0") + 1;
  props.setProperty("submission_counter", String(current));
  return "expert" + String(current).padStart(3, "0");
}

function getFolder_() {
  var props = PropertiesService.getScriptProperties();
  var folderId = CONFIG.FOLDER_ID || props.getProperty("folder_id");
  if (folderId) {
    return DriveApp.getFolderById(folderId);
  }
  var folder = DriveApp.createFolder(CONFIG.FOLDER_NAME);
  props.setProperty("folder_id", folder.getId());
  return folder;
}

function getLogSheet_() {
  var props = PropertiesService.getScriptProperties();
  var spreadsheetId = CONFIG.SPREADSHEET_ID || props.getProperty("spreadsheet_id");
  var spreadsheet = spreadsheetId
    ? SpreadsheetApp.openById(spreadsheetId)
    : SpreadsheetApp.create(CONFIG.SPREADSHEET_NAME);
  if (!spreadsheetId) props.setProperty("spreadsheet_id", spreadsheet.getId());

  var sheet = spreadsheet.getSheetByName(CONFIG.SHEET_NAME) || spreadsheet.insertSheet(CONFIG.SHEET_NAME);
  var headers = [
    "anonymous_expert_id", "annotator_name_internal", "submitted_at_client", "received_at_server",
    "duration_minutes", "completed_items", "total_items", "flagged_items",
    "csv_file_name", "csv_file_url", "metadata_file_name", "metadata_file_url"
  ];
  if (sheet.getLastRow() === 0) {
    sheet.appendRow(headers);
  } else {
    sheet.getRange(1, 1, 1, headers.length).setValues([headers]);
  }
  return sheet;
}

function safeTimestamp_(value) {
  return String(value || "no_time")
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 80) || "no_time";
}

function safeName_(value) {
  return String(value || "anonymous")
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 80) || "anonymous";
}

function parseMetadata_(metadataContent) {
  try {
    return JSON.parse(metadataContent) || {};
  } catch (err) {
    return {};
  }
}

function metadataValue_(metadata, key) {
  return metadata[key] === undefined || metadata[key] === null ? "" : metadata[key];
}

function json_(payload) {
  return ContentService.createTextOutput(JSON.stringify(payload))
    .setMimeType(ContentService.MimeType.JSON);
}
