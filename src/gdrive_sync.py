import os, json, sys, glob
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

SCOPES = ["https:/" + "/www.googleapis.com" + "/auth/drive"]
print("Using OAuth scopes:", SCOPES)

creds_dict = json.loads(os.environ["GDRIVE_CREDENTIALS"])
creds = service_account.Credentials.from_service_account_info(creds_dict)
scoped_creds = creds.with_scopes(SCOPES)
service = build("drive", "v3", credentials=scoped_creds)

def download_folder(folder_id, local_dir, delete_remote=False):
    os.makedirs(local_dir, exist_ok=True)
    results = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false",
        fields="files(id, name)"
    ).execute()
    files = results.get("files", [])
    print(f"Checked Drive folder {folder_id}: found {len(files)} file(s).")
    for f in files:
        local_path = os.path.join(local_dir, f["name"])
        if not os.path.exists(local_path):
            request = service.files().get_media(fileId=f["id"])
            with open(local_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            print(f"Downloaded {f['name']} from Google Drive.")
            if delete_remote:
                service.files().delete(fileId=f["id"]).execute()

def upload_predictions(local_dir, folder_id):
    existing = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false", fields="files(name)"
    ).execute().get("files", [])
    existing_names = {f["name"] for f in existing}

    for fpath in glob.glob(os.path.join(local_dir, "*.*")):
        fname = os.path.basename(fpath)
        if fname not in existing_names:
            media = MediaFileUpload(fpath, resumable=True)
            service.files().create(
                body={"name": fname, "parents": [folder_id]}, media_body=media
            ).execute()
            print(f"Uploaded {fname} to Google Drive predictions folder.")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pull":
        download_folder(os.environ["GDRIVE_TRAIN_IMG_ID"], "data/train/images")
        download_folder(os.environ["GDRIVE_TRAIN_MASK_ID"], "data/train/masks")
        download_folder(os.environ["GDRIVE_INBOX_ID"], "data/inbox", delete_remote=False)
    elif mode == "push":
        upload_predictions("predictions", os.environ["GDRIVE_PRED_ID"])

