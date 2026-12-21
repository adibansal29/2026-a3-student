"""Packaging must preserve code/artifacts without leaking data or local state."""
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.build_submission import build_submission, verify_archive


ARTIFACTS=['submission/model.txt','submission/pointwise_model.pt','submission/pairwise_model.pt']


def _project(tmp_path):
    root=tmp_path/'project'; root.mkdir()
    files={'README.md':'project\n','requirements.txt':'numpy>=1.24\n',
           'harness/__init__.py':'','submission/ranking.py':'# entry\n',
           'submission/fusion.py':'# fusion\n','submission/pointwise_pairwise.py':'# neural\n',
           'submission/recipe.py':'# recipe\n','data/README.md':'regenerate fixtures\n',
           'scripts/smoke_test.sh':'#!/usr/bin/env bash\r\nset -eu\r\n',
           'tests/test_original.py':'def test_original(): pass\n'}
    for name,text in files.items():
        path=root/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(text.encode())
    layout={'required_files':list(files),'required_directories':['data/toy','data/train','data/dev',
             'data/toy_transfer/a_40_features_labels0-4','submission','harness','scripts','tests']}
    (root/'configs').mkdir(); (root/'configs/submission_layout.json').write_text(json.dumps(layout))
    models={}
    for name in ARTIFACTS:
        path=tmp_path/('real-'+Path(name).name); path.write_bytes(('real '+name).encode());models[name]=path
        (root/name).write_bytes(b'old toy model')
    for name in ['data/train/train.txt','data/toy/train.txt','.venv/private.py','runs/snapshot.py',
                 '.env','.git/config','.cache/private.py','dist/previous.zip']:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'private data')
    return root,models


def test_package_keeps_root_layout_replaces_artifacts_and_excludes_every_data_payload(tmp_path):
    root,models=_project(tmp_path)
    target=tmp_path/'first.zip'
    report=build_submission(root,target,models)
    with zipfile.ZipFile(target) as archive:
        names=set(archive.namelist())
        assert 'README.md' in names and 'tests/test_original.py' in names
        assert 'data/toy/' in names and 'data/toy_transfer/a_40_features_labels0-4/' in names
        assert all(name.endswith('/') or name=='data/README.md' for name in names if name.startswith('data/'))
        assert not any(name.startswith(('.git/','.venv/','.cache/','runs/','dist/')) or name=='.env' for name in names)
        for name in ARTIFACTS:
            assert archive.read(name)==('real '+name).encode()
            assert (root/name).read_bytes()==b'old toy model'
        assert archive.read('scripts/smoke_test.sh')==b'#!/usr/bin/env bash\nset -eu\n'
        assert archive.getinfo('scripts/smoke_test.sh').external_attr>>16 & 0o111
        manifest=json.loads(archive.read('package_manifest.json'))
        assert manifest['files']['submission/model.txt']['sha256']==hashlib.sha256(b'real submission/model.txt').hexdigest()
    assert report['zip_sha256']==hashlib.sha256(target.read_bytes()).hexdigest()
    assert verify_archive(target)['verified'] is True


def test_identical_payloads_produce_identical_zip_bytes(tmp_path):
    root,models=_project(tmp_path)
    build_submission(root,tmp_path/'one.zip',models)
    build_submission(root,tmp_path/'two.zip',models)
    assert (tmp_path/'one.zip').read_bytes()==(tmp_path/'two.zip').read_bytes()


@pytest.mark.parametrize('missing',['submission/recipe.py','tests/test_original.py','README.md'])
def test_missing_required_repository_file_stops_before_publishing_zip(tmp_path,missing):
    root,models=_project(tmp_path);(root/missing).unlink()
    with pytest.raises(FileNotFoundError):
        build_submission(root,tmp_path/'bad.zip',models)
    assert not (tmp_path/'bad.zip').exists()


def test_missing_model_stops_before_publishing_zip(tmp_path):
    root,models=_project(tmp_path);models['submission/pairwise_model.pt']=tmp_path/'absent.pt'
    with pytest.raises(FileNotFoundError):
        build_submission(root,tmp_path/'bad.zip',models)
    assert not (tmp_path/'bad.zip').exists()


def test_existing_archive_is_never_overwritten(tmp_path):
    root,models=_project(tmp_path); target=tmp_path/'existing.zip';target.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        build_submission(root,target,models)
    assert target.read_bytes()==b'keep'


@pytest.mark.parametrize('foreign',['../outside.py','data/dev/vali.txt','.env'])
def test_archive_verifier_rejects_extra_unsafe_or_data_members(tmp_path,foreign):
    root,models=_project(tmp_path);target=tmp_path/'bad.zip';build_submission(root,target,models)
    with zipfile.ZipFile(target,'a') as archive:
        archive.writestr(foreign,b'forbidden')
    with pytest.raises(ValueError):
        verify_archive(target)


def test_archive_verifier_detects_modified_payload_even_with_valid_zip_crc(tmp_path):
    root,models=_project(tmp_path);target=tmp_path/'original.zip';build_submission(root,target,models)
    altered=tmp_path/'altered.zip'
    with zipfile.ZipFile(target) as source,zipfile.ZipFile(altered,'w') as output:
        for info in source.infolist():
            output.writestr(info,b'changed' if info.filename=='submission/model.txt' else source.read(info))
    with pytest.raises(ValueError,match='checksum'):
        verify_archive(altered)


def test_artifact_destination_cannot_escape_submission_directory(tmp_path):
    root,models=_project(tmp_path);models['../outside.pt']=models.pop('submission/pairwise_model.pt')
    with pytest.raises(ValueError):
        build_submission(root,tmp_path/'bad.zip',models)
