#!/usr/bin/env python3
"""Create exact compact copies of arrays used by revision_physics_audit.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'CASE10' / 'results' / 'six_vacuum'
OUTPUT = ROOT / 'results' / 'audit_refs'
NAMES = ['reference_6V_s4_120x120x128.npz',
         'reference_6V_s4_240x240x256.npz',
         'reference_6V_s4_480x480x512.npz']
KEYS = ['phi', 'x', 'y', 'z', 'k_eff',
        'bc_left', 'bc_right', 'bc_bottom', 'bc_top', 'bc_front', 'bc_back']


def array_hash(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name in NAMES:
        source = SOURCE / name
        target = OUTPUT / name
        arrays = {}
        provenance = {}
        with zipfile.ZipFile(source) as archive:
            members = {item.filename: item for item in archive.infolist()}
            for key in KEYS:
                member = members[f'{key}.npy']
                provenance[key] = {'crc32': f'{member.CRC:08x}', 'uncompressed_npy_bytes': member.file_size}
        with np.load(source, allow_pickle=False) as data:
            for key in KEYS:
                arrays[key] = np.asarray(data[key]).copy()
        with target.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        checks = {}
        with np.load(target, allow_pickle=False) as data:
            for key in KEYS:
                original_hash = array_hash(arrays[key])
                copied_hash = array_hash(data[key])
                if original_hash != copied_hash or arrays[key].dtype != data[key].dtype:
                    raise RuntimeError(f'Array mismatch after compaction: {name}: {key}')
                if key.startswith('bc_') and str(data[key].item()).strip().upper() != 'V':
                    raise RuntimeError(f'Non-vacuum boundary: {name}: {key}')
                checks[key] = {'sha256': original_hash, 'dtype': str(arrays[key].dtype),
                               'shape': list(arrays[key].shape)}
        records.append({'source': str(source), 'compact_copy': str(target),
                        'source_bytes': source.stat().st_size, 'compact_bytes': target.stat().st_size,
                        'compact_sha256': file_hash(target), 'source_member_provenance': provenance,
                        'arrays': checks, 'note': 'Exact array copies; no interpolation or numerical modification.'})
        print(f'[compact-reference-verified] {name}: {source.stat().st_size} -> {target.stat().st_size} bytes', flush=True)
        del arrays
    manifest = {'status': 'pass', 'purpose': 'remote physics audit without unused angular arrays',
                'required_arrays': KEYS, 'references': records}
    temporary = OUTPUT / 'manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(OUTPUT / 'manifest.json')


if __name__ == '__main__':
    main()
