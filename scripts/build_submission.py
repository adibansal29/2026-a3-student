"""Build and verify a data-free first-submission ZIP with explicit model sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile


ARTIFACTS = {'submission/model.txt', 'submission/pointwise_model.pt', 'submission/pairwise_model.pt'}
ROOT_FILES = {'README.md','requirements.txt','requirements-dev.txt','requirements-local-windows.lock.txt',
              'conftest.py','pytest.ini','.gitignore','.python-version','a3-rankfusion-LTR.pdf','a3-rankfusion-LTR.tex'}


def _safe_name(name):
    value = name[:-1] if name.endswith('/') else name
    path = PurePosixPath(value)
    if not value or '\\' in value or ':' in value or path.is_absolute() or str(path) != value or '..' in path.parts:
        raise ValueError(f'unsafe archive path: {name}')
    return path


def _allowed_file(name):
    path = _safe_name(name)
    if name in ARTIFACTS or name in ROOT_FILES or name in ['data/README.md','package_manifest.json']:
        return True
    if len(path.parts) != 2:
        return False
    folder, basename = path.parts
    if basename.startswith('.'):
        return False
    return ((folder in ['submission','harness','tests'] and path.suffix == '.py') or
            (folder == 'scripts' and path.suffix in ['.py','.sh']) or
            (folder == 'docs' and path.suffix == '.md') or
            (folder == 'configs' and path.suffix == '.json'))


def _digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _zip_info(name):
    info = zipfile.ZipInfo(name, date_time=(2000,1,1,0,0,0))
    info.create_system = 3
    directory = name.endswith('/')
    mode = 0o755 if directory or name.endswith('.sh') else 0o644
    info.external_attr = ((stat.S_IFDIR if directory else stat.S_IFREG) | mode) << 16
    if directory:
        info.external_attr |= 0x10
    info.compress_type = zipfile.ZIP_DEFLATED
    return info

def build_submission(root, archive_path, model_sources):
    """Package source plus explicit trained artifacts; never alter checkout models.

    Data payloads are omitted in accordance with the specification. All original
    code/docs and repository directories are retained through a portable layout
    manifest. The public fixture generator recreates the omitted synthetic data.
    """
    root, archive_path = Path(root).resolve(), Path(archive_path).resolve()
    if archive_path.exists():
        raise FileExistsError(archive_path)
    if set(model_sources) != ARTIFACTS:
        raise ValueError('exactly the three required artifact destinations must be supplied')
    layout = json.loads((root/'configs/submission_layout.json').read_text(encoding='utf-8'))
    required = set(layout['required_files'])
    sources = {}
    for name in required:
        if not _allowed_file(name) or name in ARTIFACTS:
            raise ValueError(f'invalid required source path: {name}')
        source = root/name
        if not source.is_file():
            raise FileNotFoundError(source)
        sources[name] = source
    for name in ROOT_FILES:
        if (root/name).is_file():
            sources[name] = root/name
    for folder in ['submission','harness','scripts','tests','docs','configs']:
        for source in (root/folder).glob('*'):
            name = source.relative_to(root).as_posix()
            if source.is_file() and name not in ARTIFACTS and _allowed_file(name):
                sources[name] = source
    for name,source in sources.items():
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError(f'nonlocal or symbolic source file: {name}')
    for name, source in model_sources.items():
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        if not source.stat().st_size or source.is_symlink():
            raise ValueError(f'empty or symbolic artifact: {source}')
        sources[name] = source
    if len({name.casefold() for name in sources}) != len(sources):
        raise ValueError('case-colliding package paths')
    directories = set()
    for name in layout['required_directories']:
        path = _safe_name(name.rstrip('/'))
        directories.add(path.as_posix()+'/')
    for name in [*sources,'package_manifest.json']:
        for parent in PurePosixPath(name).parents:
            if str(parent) != '.':
                directories.add(parent.as_posix()+'/')
    manifest = {'format_version':1,'required_files':sorted(required | ARTIFACTS),
                'required_directories':sorted(directories),'files':{},
                'data_policy':'No dataset payloads; regenerate public synthetic fixtures using scripts/make_toy_data.py.',
                'shell_policy':'POSIX executable permissions and LF line endings for .sh files.'}
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        with tempfile.NamedTemporaryFile(dir=archive_path.parent,prefix=archive_path.name+'.',suffix='.partial',delete=False) as temporary:
            partial = Path(temporary.name)
        with zipfile.ZipFile(partial,'w') as archive:
            for directory in sorted(directories):
                archive.writestr(_zip_info(directory),b'')
            for name, source in sorted(sources.items()):
                payload = source.read_bytes()
                if name.endswith('.sh'):
                    payload = payload.replace(b'\r\n',b'\n')
                manifest['files'][name] = {'size_bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
                archive.writestr(_zip_info(name),payload)
            archive.writestr(_zip_info('package_manifest.json'),json.dumps(manifest,indent=2,sort_keys=True).encode()+b'\n')
        verify_archive(partial)
        if archive_path.exists():
            raise FileExistsError(archive_path)
        os.replace(partial,archive_path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return {'zip_path':str(archive_path),'zip_sha256':_digest_file(archive_path),
            'zip_size_bytes':archive_path.stat().st_size,'payload_file_count':len(sources),
            'manifest':manifest}

def verify_archive(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != len({name.casefold() for name in names}):
            raise ValueError('duplicate or case-colliding archive members')
        for name in names:
            _safe_name(name)
            if not name.endswith('/') and not _allowed_file(name):
                raise ValueError(f'forbidden package member: {name}')
        manifest = json.loads(archive.read('package_manifest.json'))
        expected = set(manifest['files'])
        actual = {name for name in names if not name.endswith('/')} - {'package_manifest.json'}
        if actual != expected or not set(manifest['required_files']).issubset(actual) or not ARTIFACTS.issubset(actual):
            raise ValueError('missing or unlisted package files')
        if not set(manifest['required_directories']).issubset(names):
            raise ValueError('required repository directory is missing')
        for name, record in manifest['files'].items():
            payload = archive.read(name)  # zipfile also verifies each member CRC.
            if len(payload) != record['size_bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
                raise ValueError(f'package checksum mismatch: {name}')
    return {'verified':True,'payload_file_count':len(expected),'zip_sha256':_digest_file(archive_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--out',required=True)
    parser.add_argument('--lambdamart',required=True)
    parser.add_argument('--pointwise',required=True)
    parser.add_argument('--pairwise',required=True)
    args = parser.parse_args()
    report = build_submission(args.root,args.out,{'submission/model.txt':args.lambdamart,
                              'submission/pointwise_model.pt':args.pointwise,'submission/pairwise_model.pt':args.pairwise})
    Path(args.out).with_suffix('.manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key!='manifest'},indent=2))


if __name__ == '__main__':
    main()
