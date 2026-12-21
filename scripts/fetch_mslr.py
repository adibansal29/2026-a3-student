"""Retrieve only MSLR-WEB10K Fold1 TRAIN/DEV using checked HTTP byte ranges.

The official OneDrive link is currently blocked from this network. A public
mirror on Google Cloud Storage reports the MD5 on Microsoft's release page.
Only ZIP metadata and the two allowed compressed members are transferred.
No whole archive, test split, or other fold is downloaded or extracted.
"""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile
import zlib


OFFICIAL_MD5 = "97c5d4e7c171e475c91d7031e4fd8e79"
SOURCE_URL = "https://storage.googleapis.com/personalization-takehome/MSLR-WEB10K.zip"
OFFICIAL_PAGE = "https://www.microsoft.com/en-us/research/project/mslr/"
ALLOWED_FILES = {"Fold1/train.txt": "train/train.txt", "Fold1/vali.txt": "dev/vali.txt"}
CHUNK_SIZE = 4 * 1024 * 1024


class RemoteZip(io.RawIOBase):
    """Seekable HTTP ranges, requiring matching source metadata and revision."""
    def __init__(self):
        super().__init__()
        request = urllib.request.Request(SOURCE_URL, method="HEAD", headers={"Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=60) as response:
            hashes = ",".join(response.headers.get_all("x-goog-hash", []))
            fields = dict(item.strip().split("=", 1) for item in hashes.split(",") if "=" in item)
            if "md5" not in fields or base64.b64decode(fields["md5"]).hex() != OFFICIAL_MD5:
                raise ValueError("archive stored checksum does not match Microsoft's published MD5")
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
            if self.size < 22 or not self.etag:
                raise ValueError("missing archive size or immutable revision")
        self.position = 0
        self.ranges = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("unsupported seek mode")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size=-1):
        if self.closed:
            raise ValueError("read of closed stream")
        count = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if count <= 0:
            return b""
        start, stop = self.position, self.position + count - 1
        request = urllib.request.Request(SOURCE_URL, headers={
            "Range": f"bytes={start}-{stop}", "If-Match": self.etag, "Accept-Encoding": "identity",
        })
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{stop}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("server did not honor the exact requested byte range; refusing full download")
            data = response.read(count)
        if len(data) != count:
            raise OSError("incomplete HTTP range response")
        self.ranges.append([start, stop])
        self.position += count
        return data


def _file_checksums(path):
    sha, crc, size = hashlib.sha256(), 0, 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
            size += len(chunk)
    return sha.hexdigest(), crc, size


def _fetch_member(archive, member, target):
    info = archive.getinfo(member)
    if target.exists():
        sha, crc, size = _file_checksums(target)
        if size != info.file_size or crc != info.CRC:
            raise FileExistsError(f"existing file differs from the archive; refusing to overwrite {target}")
        return {"member": member, "path": str(target), "size_bytes": size,
                "sha256": sha, "crc32": f"{crc:08x}", "reused": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    print(f"Retrieving {member}: {info.file_size / 1048576:.1f} MiB uncompressed", flush=True)
    try:
        sha, written, next_report = hashlib.sha256(), 0, 64 * 1024 * 1024
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".partial", delete=False) as output:
            partial = Path(output.name)
            with archive.open(info) as source:
                while chunk := source.read(CHUNK_SIZE):
                    output.write(chunk)
                    sha.update(chunk)
                    written += len(chunk)
                    if written >= next_report:
                        print(f"  {member}: {written / 1048576:.0f} / {info.file_size / 1048576:.0f} MiB", flush=True)
                        next_report += 64 * 1024 * 1024
        # ZipExtFile checks CRC at EOF. Promote only complete, verified bytes.
        if written != info.file_size:
            raise OSError(f"incomplete extraction of {member}")
        if target.exists():
            raise FileExistsError(f"destination appeared during download: {target}")
        os.replace(partial, target)
        return {"member": member, "path": str(target), "size_bytes": written,
                "sha256": sha.hexdigest(), "crc32": f"{info.CRC:08x}", "reused": False}
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def fetch_fold1(out_dir, manifest_path):
    out_dir, manifest_path = Path(out_dir).resolve(), Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "in_progress", "official_page": OFFICIAL_PAGE, "source_url": SOURCE_URL,
              "official_archive_md5": OFFICIAL_MD5, "checksum_verification": "Google Storage stored MD5 metadata matches Microsoft; full archive not fetched",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "files": []}
    try:
        with RemoteZip() as remote:
            report.update({"archive_bytes": remote.size, "etag": remote.etag})
            # A comment-free footer lets zipfile read only central-directory
            # metadata. Refuse a footer requiring a broad backward payload scan.
            remote.seek(-22, io.SEEK_END)
            footer = remote.read(22)
            if footer[:4] != b"PK\x05\x06" or footer[-2:] != b"\x00\x00":
                raise ValueError("unsupported ZIP footer; refusing to scan unrelated payloads")
            with zipfile.ZipFile(remote) as archive:
                for member, relative in ALLOWED_FILES.items():
                    report["files"].append(_fetch_member(archive, member, out_dir / relative))
                    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report.update({"http_ranges": remote.ranges,
                           "bytes_transferred": sum(end - start + 1 for start, end in remote.ranges)})
        report["status"] = "complete"
        return report
    except Exception as exc:
        report.update({"status": "failed", "error": str(exc)})
        raise
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    parser.add_argument("--manifest", default="runs/mslr-download.json")
    args = parser.parse_args()
    result = fetch_fold1(args.out, args.manifest)
    print(f"Verified TRAIN and DEV; transferred {result['bytes_transferred'] / 1048576:.1f} MiB, not the full archive.")


if __name__ == "__main__":
    main()
