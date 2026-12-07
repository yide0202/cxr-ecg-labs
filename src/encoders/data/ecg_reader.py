"""Topic_02_02 step 41: original WFDB ECG reader, never normalized NPY.

Decoding and ADC physical-unit conversion are delegated to official WFDB:
https://github.com/MIT-LCP/wfdb-python/blob/v4.3.0/wfdb/io/record.py
Extraction copies only the frozen-cohort .hea/.dat members without modifying them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
VERSION = 'v1'
SEED = 20260904
COHORT_HASH = '76d9bbb664eebdb077c9155f72fd2ad6c64b4c3ce330ab1cd1e514bfff9ce954'
COHORT_COUNT = 6088
MANIFEST_HASH = 'ddbdc695521efad45e410d4f09356a1396d93c770d87328084b32c81a280e0bd'
WFDB_CODE_HASH = '1c2d76f99d51707771bada584b21a03e59a622b3e6012b79cd8f21420b80e82b'
OUT = ROOT / '03_processed/ecg' / VERSION


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_csv(path, frame):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_cohort(root=ROOT):
    path = Path(root) / '02_cohort/cohort_index_v1.parquet'
    expected = path.with_suffix('.sha256').read_text().split()[0]
    if expected != COHORT_HASH or digest(path) != expected:
        raise ValueError('Frozen cohort hash differs from the accepted input')
    frame = pd.read_parquet(path)
    required = ['sample_id', 'subject_id', 'hadm_id', 'ecg_study_id', 'ecg_path', 'split', 'admittime', 'ecg_time']
    if frame[required].isna().any().any() or not frame.split.isin(['train', 'validation', 'test']).all():
        raise ValueError('Null or unknown cohort keys/splits')
    if not frame.ecg_path.is_unique or not frame.ecg_study_id.is_unique:
        raise ValueError('Pinned cohort ECG records are not unique')
    if not frame.sample_id.eq('SMIMIC-' + frame.hadm_id.astype(str)).all():
        raise ValueError('Sample ID does not encode admission')
    hours = (pd.to_datetime(frame.ecg_time) - pd.to_datetime(frame.admittime)).dt.total_seconds() / 3600
    if not hours.between(0, 24, inclusive='both').all():
        raise ValueError('ECG outside the frozen 0-24h window')
    if len(frame) != COHORT_COUNT or frame.hadm_id.duplicated().any() or frame.sample_id.duplicated().any():
        raise ValueError('Frozen cohort rows or unique sample keys changed')
    for r in frame.itertuples(index=False):
        text = str(r.ecg_path)
        match = re.fullmatch(r'files/p\d{4}/p(\d{8})/s(\d{8})/(\d{8})', text)
        if not match or int(match[1]) != int(r.subject_id) or int(match[2]) != int(r.ecg_study_id) or match[2] != match[3]:
            raise ValueError(f'ECG path does not encode the frozen patient/record: {r.sample_id}')
    if frame.groupby('subject_id').split.nunique().max() != 1:
        raise ValueError('Patient appears across splits')
    return frame


class HashingInput:
    def __init__(self, handle):
        self.handle = handle
        self.sha = hashlib.sha256()
        self.count = 0

    def read(self, n=-1):
        b = self.handle.read(n)
        self.sha.update(b)
        self.count += len(b)
        return b


def prepare_sources(root=ROOT):
    root = Path(root)
    out = root / '03_processed/ecg' / VERSION
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'source_wfdb'
    cache.mkdir(exist_ok=True)
    frame = load_cohort(root)
    archive = root / '00_raw_readonly/mimic-iv-ecg-1.0.tar.gz'
    with (root / '01_inventory/raw_hashes.csv').open(encoding='utf-8-sig', newline='') as f:
        expected = next(r['sha256'] for r in csv.DictReader(f) if r['relative_path'] == archive.name)
    manifest_path = out / 'ecg_source_manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['cohort_sha256'] != COHORT_HASH or old['archive_sha256'] != expected:
            raise ValueError('Existing ECG source manifest belongs to another input')
        for r in old['files']:
            if digest(cache / r['path']) != r['sha256']:
                raise ValueError('Existing ECG cache bytes do not match manifest')
        print(f'SOURCE_CACHE_VERIFIED files={len(old["files"])}', flush=True)
        return old

    desired = {p + ext for p in frame.ecg_path.unique() for ext in ('.hea', '.dat')}
    seen = set()
    file_rows = []
    start = last = time.perf_counter()
    before_stat = archive.stat()
    member_count = 0
    log_path = out / 'ecg_source_extract.log'
    with archive.open('rb') as raw, log_path.open('a', encoding='utf-8') as log:
        source = HashingInput(raw)
        def progress(final=False):
            nonlocal last
            now = time.perf_counter()
            if final or now - last >= 10:
                value = {'members_scanned': member_count, 'files_copied': len(seen), 'files_required': len(desired), 'compressed_gib_read': round(source.count / 1024**3, 3), 'elapsed_seconds': round(now-start, 2)}
                message = json.dumps(value)
                print(message, flush=True)
                log.write(message + '\n')
                log.flush()
                last = now
        with tarfile.open(fileobj=source, mode='r|gz', bufsize=64 * 1024) as tar:
            for member in tar:
                member_count += 1
                # Python 3.12 retains TarInfo objects even in stream mode.
                if member_count % 512 == 0:
                    tar.members.clear()
                name = member.name
                prefix = 'mimic-iv-ecg-1.0/'
                rel = name[len(prefix):] if name.startswith(prefix) else ''
                if rel not in desired:
                    progress()
                    continue
                if rel in seen or not member.isfile() or member.size <= 0:
                    raise ValueError(f'Duplicate/non-regular/empty target member: {name}')
                destination = cache.joinpath(*PurePosixPath(rel).parts)
                if not destination.resolve().is_relative_to(cache.resolve()):
                    raise ValueError('Unsafe archive target')
                if member.size > 64 * 1024 * 1024:
                    raise ValueError('Unexpected ECG record size')
                if shutil.disk_usage(cache).free - member.size < 30 * 1024**3:
                    raise RuntimeError('Disk headroom would fall below 30 GiB')
                payload = tar.extractfile(member).read()
                if len(payload) != member.size:
                    raise ValueError('Truncated archive member')
                sha = hashlib.sha256(payload).hexdigest()
                if destination.exists():
                    if digest(destination) != sha:
                        raise ValueError(f'Existing target has different bytes: {rel}')
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open('xb') as f:
                        f.write(payload)
                file_rows.append({'path': rel, 'archive_member': name, 'bytes': member.size, 'sha256': sha})
                seen.add(rel)
                progress()
        # Include any buffered compressed trailer in the full archive digest.
        while source.read(8 * 1024 * 1024):
            pass
        progress(final=True)
        actual = source.sha.hexdigest()
    if actual != expected:
        raise ValueError('Raw ECG archive SHA256 does not match frozen U02 hash')
    after_stat = archive.stat()
    if (before_stat.st_size, before_stat.st_mtime_ns) != (after_stat.st_size, after_stat.st_mtime_ns):
        raise ValueError('Raw archive changed during extraction')
    missing = sorted(desired - seen)
    if missing:
        save_json(out / 'step41_source_problem.json', {'missing_files': missing, 'status': 'BLOCKED'})
        raise FileNotFoundError(f'{len(missing)} frozen-cohort WFDB members not found')
    manifest = {'version': VERSION, 'cohort_sha256': COHORT_HASH, 'archive_path': str(archive), 'archive_sha256': actual, 'archive_bytes': source.count, 'members_scanned': member_count, 'admissions': len(frame), 'unique_records': frame.ecg_path.nunique(), 'status': 'PASS', 'files': sorted(file_rows, key=lambda r:r['path'])}
    save_json(manifest_path, manifest)
    print(f'SOURCE_PREPARATION_PASS unique_records={frame.ecg_path.nunique()} files={len(seen)} archive_hash_matched=True', flush=True)
    return manifest


class ECGReader:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.out = self.root / '03_processed/ecg' / VERSION
        self.cache = self.out / 'source_wfdb'
        self.cohort = load_cohort(root)
        self.rows = self.cohort.to_dict('records')
        if wfdb.__version__ != '4.3.0' or digest(inspect.getfile(wfdb.rdrecord)) != WFDB_CODE_HASH:
            raise ValueError('Installed official WFDB decoder differs from pinned version')
        self.manifest_path = self.out / 'ecg_source_manifest.json'
        if digest(self.manifest_path) != MANIFEST_HASH:
            raise ValueError('Source manifest differs from verified frozen snapshot')
        manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        if manifest['cohort_sha256'] != COHORT_HASH or manifest['status'] != 'PASS':
            raise ValueError('Source manifest is not accepted for this cohort')
        self.file_index = {r['path']: r for r in manifest['files']}
        desired = {row['ecg_path'] + ext for row in self.rows for ext in ('.hea', '.dat')}
        if len(self.file_index) != len(manifest['files']) or set(self.file_index) != desired:
            raise ValueError('Source manifest file set does not match frozen cohort')
        for row in self.rows:
            for ext in ('.hea', '.dat'):
                rel = row['ecg_path'] + ext
                if rel not in self.file_index or not (self.cache / rel).is_file():
                    raise FileNotFoundError(f'Frozen ECG source absent: {rel}')

    def __len__(self):
        return len(self.rows)

    def record_path(self, index):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError('ECG index must be an integer, not coerced')
        if not 0 <= index < len(self.rows):
            raise IndexError('ECG index out of bounds')
        return self.cache / self.rows[index]['ecg_path']

    def verify_record_files(self, index):
        base = self.record_path(index)
        for ext in ('.hea', '.dat'):
            path = Path(str(base) + ext)
            expected = self.file_index[self.rows[index]['ecg_path'] + ext]
            if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
                raise ValueError('ECG cache bytes differ from authenticated source: ' + str(path))

    def validate_header(self, record, index):
        row = self.rows[index]
        if not np.isfinite(record.fs) or record.fs <= 0 or record.sig_len <= 0 or record.n_sig <= 0:
            raise ValueError('Invalid ECG structural metadata')
        if len(record.sig_name) != record.n_sig or len(record.units) != record.n_sig:
            raise ValueError('Incomplete lead/unit metadata')
        if record.record_name != str(int(row['ecg_study_id'])):
            raise ValueError('Header record identity differs from frozen cohort')
        if len(record.file_name) != record.n_sig or set(record.file_name) != {str(int(row['ecg_study_id'])) + '.dat'}:
            raise ValueError('Header references a different waveform file')
        subjects = [int(m.group(1)) for comment in record.comments
                    if (m := re.fullmatch(r'<subject_id>:\s*(\d+)', comment.strip()))]
        if subjects != [int(row['subject_id'])]:
            raise ValueError('Header patient identity differs from frozen cohort')
        if record.base_datetime is None or pd.Timestamp(record.base_datetime) != pd.Timestamp(row['ecg_time']):
            raise ValueError('Header acquisition time differs from frozen cohort')

    def read_header(self, index):
        self.verify_record_files(index)
        record = wfdb.rdheader(str(self.record_path(index)))
        self.validate_header(record, index)
        self.verify_record_files(index)
        return record

    def read(self, index, digital=False):
        self.read_header(index)
        row = self.rows[int(index)]
        record = wfdb.rdrecord(str(self.record_path(index)), physical=not digital, return_res=64 if digital else 32)
        self.verify_record_files(index)
        self.validate_header(record, index)
        signal = record.d_signal if digital else record.p_signal
        if signal is None or signal.ndim != 2 or signal.shape != (record.sig_len, record.n_sig):
            raise ValueError(f'Unexplained WFDB shape for {row["sample_id"]}')
        if record.fs <= 0 or record.sig_len <= 0 or len(record.sig_name) != record.n_sig or len(record.units) != record.n_sig:
            raise ValueError(f'Incomplete WFDB metadata for {row["sample_id"]}')
        if record.record_name != str(int(row['ecg_study_id'])):
            raise ValueError('Header record identity differs from frozen cohort')
        header_subjects = [int(m.group(1)) for comment in record.comments
                           if (m := re.fullmatch(r'<subject_id>:\s*(\d+)', comment.strip()))]
        if header_subjects != [int(row['subject_id'])]:
            raise ValueError('Header patient identity differs from frozen cohort')
        if record.base_datetime is None or pd.Timestamp(record.base_datetime) != pd.Timestamp(row['ecg_time']):
            raise ValueError('Header acquisition time differs from frozen cohort')
        return record


def run_reader_test(root=ROOT):
    out = Path(root) / '03_processed/ecg' / VERSION
    run_id = uuid.uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    save_json(out / 'step41_acceptance.json', {'step': 41, 'run_id': run_id, 'started_at': started_at,
              'status': 'RUNNING', 'advance_allowed': False})
    reader = ECGReader(root)
    indices = np.random.default_rng(SEED).choice(len(reader), 100, replace=False)
    output = []
    failures = []
    for i in indices:
        row = reader.rows[int(i)]
        try:
            r = reader.read(i)
            a = r.p_signal
            finite = a[np.isfinite(a)]
            output.append({'cohort_row': int(i), 'sample_id': row['sample_id'], 'hadm_id': int(row['hadm_id']), 'split': row['split'], 'ecg_path': row['ecg_path'], 'source_shape': json.dumps(list(a.shape)), 'sampling_rate_hz': float(r.fs), 'duration_seconds': float(r.sig_len/r.fs), 'lead_names': json.dumps(r.sig_name), 'units': json.dumps(r.units), 'min_finite': float(finite.min()) if finite.size else None, 'max_finite': float(finite.max()) if finite.size else None, 'nan_count': int(np.isnan(a).sum()), 'inf_count': int(np.isinf(a).sum()), 'read_success': True})
        except Exception as error:
            failures.append({'cohort_row': int(i), 'sample_id': row['sample_id'], 'error': str(error)})
    save_csv(reader.out / 'ecg_reader_test.csv', pd.DataFrame(output))
    result = {'step': 41, 'seed': SEED, 'random_samples': 100, 'successful': len(output), 'failures': failures, 'cohort_count': len(reader), 'source_format': 'original WFDB .hea/.dat', 'cohort_sha256': COHORT_HASH, 'wfdb_version': wfdb.__version__, 'wfdb_record_code_sha256': digest(inspect.getfile(wfdb.rdrecord)), 'official_source': 'https://github.com/MIT-LCP/wfdb-python/blob/v4.3.0/wfdb/io/record.py', 'shapes': sorted({r['source_shape'] for r in output}), 'sampling_rates_hz': sorted({r['sampling_rate_hz'] for r in output}), 'durations_seconds': sorted({r['duration_seconds'] for r in output}), 'lead_name_orders': sorted({r['lead_names'] for r in output}), 'units': sorted({r['units'] for r in output}), 'nonfinite_sample_count': sum(r['nan_count']+r['inf_count']>0 for r in output), 'signal_quality_scope': 'raw nonfinite counts recorded; full signal-quality decision belongs to step44', 'status': 'PASS' if len(output)==100 and not failures else 'FAIL'}
    result['read_acceptance'] = result['status']
    result['advance_allowed'] = result['status'] == 'PASS'
    result['advance_scope'] = 'User approved quality revision; recheck steps42-44 on revised cohort before step45'
    result['run_id'] = run_id
    result['started_at'] = started_at
    result['completed_at'] = datetime.now(timezone.utc).isoformat()
    result['bound_sha256'] = {'source_manifest': digest(reader.manifest_path),
        'reader_source': digest(Path(__file__)),
        'reader_tests': digest(Path(root) / 'tests/test_ecg_reader.py'),
        'reader_test_csv': digest(reader.out / 'ecg_reader_test.csv')}
    result['quality_state'] = 'QUALITY_RESELECTION_APPLIED_PENDING_STEP44_RECHECK'
    save_json(reader.out / 'step41_acceptance.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result['advance_allowed']:
        raise RuntimeError('Step41 readability acceptance failed; do not advance')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare_sources()
    else:
        run_reader_test()
