"""Separate, immutable P4 development-evaluator lock. No clinical approval is inferred."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from p4.protocol_lock import EVALUATION_SPEC, _canonical_hash, load_protocol_manifest, require_approved_protocol_manifest

EVAL_LOCK_VERSION = 'p4-evaluation-lock-v1'
REFERENCE_RECIPES = {
    'frozen_mlp_v2': {'lr': 3e-4, 'batch_size': 128, 'epochs': 30, 'patience': 6,
                      'weight_decay': 1e-4, 'hidden_dim': 256, 'fusion_dim': 128,
                      'dropout': 0.2, 'loss': 'fit_weighted_bce'},
    'safe_trcg_v2': {'lr': 3e-5, 'batch_size': 128, 'epochs': 30, 'patience': 6,
                     'weight_decay': 1e-4, 'loss': 'fit_weighted_bce_plus_predeclared_safe_age_penalty'},
}


def eval_code_hash() -> str:
    base = Path(__file__).resolve().parent
    files = [base / n for n in ('evaluation_lock.py','evaluation_statistics.py',
              'reference_pipeline.py','evaluate_stage_c.py')]
    # The reference architecture definition is part of the locked evaluation source.
    files.append(base.parent / 'p3' / 'models.py')
    files.append(base.parent / 'src' / 'models' / 'trcg_fusion.py')
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda x: str(x.relative_to(base.parent))):
        if not path.is_file():
            raise FileNotFoundError(f'evaluation lock requires source file: {path}')
        digest.update(str(path.relative_to(base.parent)).encode('utf-8'))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _seal(data: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(dict(data), sort_keys=True))
    result.pop('seal_sha256',None)
    result['seal_sha256'] = _canonical_hash(result)
    return result


def verify_seal(record: Mapping[str, Any]) -> str:
    plain = dict(record)
    digest = plain.pop('seal_sha256',None)
    if not isinstance(digest,str) or digest != _canonical_hash(plain):
        raise ValueError('evaluation lock seal mismatch')
    return digest


def create_draft(stage_c_lock: Mapping[str, Any]) -> dict[str, Any]:
    stage_c_hash = require_approved_protocol_manifest(stage_c_lock)
    if stage_c_lock['evaluation'] != EVALUATION_SPEC:
        raise ValueError('Stage C prespecified evaluation differs')
    return _seal({'version': EVAL_LOCK_VERSION,
                  'stage_c_protocol_lock_sha256': stage_c_hash,
                  'evaluator_code_sha256': eval_code_hash(),
                  'evaluation_spec': EVALUATION_SPEC,
                  'reference_recipes': REFERENCE_RECIPES,
                  'required_model_names': ['ehr_only_v2','frozen_mlp_v2','safe_trcg_v2',
                    'p4_null','p4_a','p4_c','p4_q','p4_ac','p4_aq','p4_cq','p4_acq'],
                  'approval': {'status':'PENDING','approved_by':None,
                               'approval_reference':None,'approved_at':None}})


def approve_draft(draft: Mapping[str, Any], *, approved_by: str,
                  approval_reference: str, approved_at: str) -> dict[str, Any]:
    verify_seal(draft)
    if draft['approval']['status'] != 'PENDING':
        raise ValueError('evaluation draft must be pending')
    if any(not str(v).strip() for v in (approved_by,approval_reference,approved_at)):
        raise ValueError('real evaluation approval record is required')
    doc = dict(draft)
    doc['approval'] = {'status':'APPROVED','approved_by':str(approved_by).strip(),
                       'approval_reference':str(approval_reference).strip(),
                       'approved_at':str(approved_at).strip()}
    return _seal(doc)


def assert_approved_eval_lock(record: Mapping[str, Any], stage_c_lock: Mapping[str, Any]) -> str:
    digest = verify_seal(record)
    approval = record.get('approval', {})
    if record.get('version') != EVAL_LOCK_VERSION or approval.get('status') != 'APPROVED':
        raise ValueError('evaluation lock is pending or incompatible')
    if any(not isinstance(approval.get(name), str) or not approval[name].strip()
           for name in ('approved_by', 'approval_reference', 'approved_at')):
        raise ValueError('evaluation approval provenance is incomplete')
    if record.get('stage_c_protocol_lock_sha256') != require_approved_protocol_manifest(stage_c_lock):
        raise ValueError('evaluation lock refers to different Stage C protocol')
    if record.get('evaluator_code_sha256') != eval_code_hash():
        raise ValueError('evaluation implementation changed after approval')
    if record.get('evaluation_spec') != EVALUATION_SPEC or record.get('reference_recipes') != REFERENCE_RECIPES:
        raise ValueError('evaluation definition/recipes differ from approved record')
    return digest


def load_eval_lock(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text('utf-8'))
    verify_seal(document)
    return document


def write_new_lock(document: Mapping[str, Any], path: str | Path) -> Path:
    verify_seal(document)
    out = Path(path).resolve()
    if out.exists():
        raise FileExistsError(f'cannot overwrite evaluation lock: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    temp = out.with_name(out.name + '.tmp')
    temp.write_text(json.dumps(document,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    os.replace(temp,out)
    return out
