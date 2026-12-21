"""Offline tests of selective range retrieval; all fixture data is invented."""
import base64
from email.message import Message
import io
import json
import struct
from unittest.mock import patch
import zipfile

import pytest

from scripts import fetch_mslr


class Response(io.BytesIO):
    def __init__(self, body=b"", status=206, **headers):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key] = str(value)


def _fixture():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("Fold1/train.txt", b"2 qid:1 1:0.5 136:1\n")
        archive.writestr("Fold1/test.txt", b"SYNTHETIC FORBIDDEN PAYLOAD\n" * 100)
        archive.writestr("Fold2/train.txt", b"SYNTHETIC OTHER FOLD\n" * 100)
        archive.writestr("Fold1/vali.txt", b"1 qid:2 1:0.1 136:0\n")
    return buffer.getvalue()


def _server(payload, requests, *, digest=None, status=206, bad_range=False):
    def open_request(request, timeout):
        if request.get_method() == "HEAD":
            md5 = bytes.fromhex(digest or fetch_mslr.OFFICIAL_MD5)
            return Response(status=200, **{
                "Content-Length": len(payload), "ETag": '"fixed-revision"',
                "x-goog-hash": "md5=" + base64.b64encode(md5).decode(),
            })
        start, stop = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        requests.append((start, stop))
        assert request.get_header("If-match") == '"fixed-revision"'
        content_range = f"bytes {start}-{stop}/{len(payload)}"
        return Response(payload[start:stop + 1], status=status, **{
            "Content-Range": "invalid" if bad_range else content_range,
        })
    return open_request


def test_remote_seek_and_read_return_only_the_requested_bytes():
    payload, requests = _fixture(), []
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests)):
        with fetch_mslr.RemoteZip() as stream:
            assert stream.seek(-8, io.SEEK_END) == len(payload) - 8
            assert stream.read(3) == payload[-8:-5]
            assert stream.tell() == len(payload) - 5
            assert stream.seek(2, io.SEEK_CUR) == len(payload) - 3
            assert stream.read() == payload[-3:]
            assert stream.read(1) == b""
            with pytest.raises(ValueError):
                stream.seek(-1)
    assert requests == [(len(payload) - 8, len(payload) - 6), (len(payload) - 3, len(payload) - 1)]


@pytest.mark.parametrize("status,bad_range", [(200, False), (206, True)])
def test_remote_reader_refuses_full_response_or_wrong_range(status, bad_range):
    payload, requests = _fixture(), []
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests, status=status, bad_range=bad_range)):
        with fetch_mslr.RemoteZip() as stream, pytest.raises(ValueError):
            stream.read(4)


def test_archive_checksum_mismatch_stops_before_any_payload_request():
    payload, requests = _fixture(), []
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests, digest="00" * 16)):
        with pytest.raises(ValueError, match="checksum"):
            fetch_mslr.RemoteZip()
    assert requests == []


def test_fetch_retains_only_allowed_files_and_never_reads_excluded_payloads(tmp_path):
    payload, requests = _fixture(), []
    manifest = tmp_path / "download.json"
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests)):
        result = fetch_mslr.fetch_fold1(tmp_path / "data", manifest)
    assert (tmp_path / "data/train/train.txt").read_bytes() == b"2 qid:1 1:0.5 136:1\n"
    assert (tmp_path / "data/dev/vali.txt").read_bytes() == b"1 qid:2 1:0.1 136:0\n"
    assert sorted(p.relative_to(tmp_path / "data").as_posix() for p in (tmp_path / "data").rglob("*") if p.is_file()) == ["dev/vali.txt", "train/train.txt"]
    assert result["status"] == "complete" and json.loads(manifest.read_text())["status"] == "complete"
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in ["Fold1/test.txt", "Fold2/train.txt"]:
            info = archive.getinfo(member)
            name_size, extra_size = struct.unpack_from("<HH", payload, info.header_offset + 26)
            start = info.header_offset + 30 + name_size + extra_size
            stop = start + info.compress_size - 1
            assert all(end < start or begin > stop for begin, end in requests)


def test_rerun_reuses_valid_files_and_preserves_their_timestamps(tmp_path):
    payload, requests = _fixture(), []
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests)):
        fetch_mslr.fetch_fold1(tmp_path / "data", tmp_path / "first.json")
        paths = [tmp_path / "data/train/train.txt", tmp_path / "data/dev/vali.txt"]
        times = [p.stat().st_mtime_ns for p in paths]
        result = fetch_mslr.fetch_fold1(tmp_path / "data", tmp_path / "second.json")
    assert [p.stat().st_mtime_ns for p in paths] == times
    assert all(record["reused"] for record in result["files"])


def test_existing_unexpected_data_is_not_overwritten(tmp_path):
    target = tmp_path / "data/train/train.txt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"preserve this existing file")
    payload, requests = _fixture(), []
    with patch.object(fetch_mslr.urllib.request, "urlopen", _server(payload, requests)):
        with pytest.raises(FileExistsError):
            fetch_mslr.fetch_fold1(tmp_path / "data", tmp_path / "download.json")
    assert target.read_bytes() == b"preserve this existing file"
