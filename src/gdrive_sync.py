import os, sys, glob, hashlib
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

SCOPE = "".join(["https", "://", "www.", "googleapis", ".com/auth/drive"])
TOKEN_URI = "".join(["https", "://", "oauth2.", "googleapis", ".com/token"])

creds = Credentials(
    token=None,
    refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
    token_uri=TOKEN_URI,
    client_id=os.environ["GDRIVE_CLIENT_ID"],
    client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
    scopes=[SCOPE],
)
service = build("drive", "v3", credentials=creds)

def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_folder(folder_id, local_dir, overwrite_changed=False):
    """
    Downloads files missing locally. With overwrite_changed=True, a local file whose content differs
    from the Drive version (md5) is replaced too, so a re-uploaded correction with the same name is picked up.
    """
    os.makedirs(local_dir, exist_ok=True)
    results = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false",
        fields="files(id, name, md5Checksum)",
        pageSize=1000
    ).execute()
    files = results.get("files", [])
    print(f"Checked Drive folder {folder_id}: found {len(files)} file(s).")
    for f in files:
        local_path = os.path.join(local_dir, f["name"])
        exists = os.path.exists(local_path)
        changed = bool(
            exists and overwrite_changed and f.get("md5Checksum")
            and _md5(local_path) != f["md5Checksum"]
        )
        if not exists or changed:
            request = service.files().get_media(fileId=f["id"])
            with open(local_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            print(f"{'Updated' if changed else 'Downloaded'} {f['name']} from Google Drive.")

def upload_predictions(local_dir, folder_id):
    existing = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false", fields="files(id, name)", pageSize=1000
    ).execute().get("files", [])
    existing_ids = {f["name"]: f["id"] for f in existing}

    for fpath in glob.glob(os.path.join(local_dir, "*.*")):
        fname = os.path.basename(fpath)
        if fname not in existing_ids:
            media = MediaFileUpload(fpath, resumable=True)
            service.files().create(
                body={"name": fname, "parents": [folder_id]}, media_body=media
            ).execute()
            print(f"Uploaded {fname} to Google Drive predictions folder.")
        elif fname.startswith("correction_check_"):
            # Le contrôle visuel d'une correction est régénéré : on met à jour la version sur Drive
            media = MediaFileUpload(fpath, resumable=True)
            service.files().update(fileId=existing_ids[fname], media_body=media).execute()
            print(f"Updated {fname} on Google Drive predictions folder.")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pull":
        download_folder(os.environ["GDRIVE_TRAIN_IMG_ID"], "data/train/images")
        download_folder(os.environ["GDRIVE_TRAIN_MASK_ID"], "data/train/masks")
        download_folder(os.environ["GDRIVE_INBOX_ID"], "data/inbox")
        corr_id = os.environ.get("GDRIVE_CORR_ID", "").strip()
        if corr_id:
            download_folder(corr_id, "data/corrections", overwrite_changed=True)
        else:
            print("GDRIVE_CORR_ID not set: skipping corrections folder.")
    elif mode == "push":
        upload_predictions("predictions", os.environ["GDRIVE_PRED_ID"])
