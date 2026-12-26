"""T9 synthetic-only audit of structurally active fusion parameter slots."""
import ast, copy, hashlib, json, math, os, sys, tempfile
from pathlib import Path
PINS={
'src/models/trcg_fusion.py':'9cfa039bb49049a93f30fee13a5fee51ed6b1c710198222379e28723c0345d8e',
'p3/models.py':'0deda727bb8d791417c0fcba5a4614d7d1bcf8c76436e29fa5ee6a1822393463',
'p5/modeling.py':'e5111ebc80b952ae440a1df64edcfc72ecdf5915d5acb64690f4695388323705',
'p4/reliability_models.py':'d63d6bc02335e3c806147ddcf447eb416c5ec54fab86a1f4e495aaa69caaa7d7',
'p3/clean_pipeline.py':'55c753e230ffd24a52832ffda3f8339432280ba5c3e68cf6a904f914f9cee4c7'}
T8='5e5791381f3431724944b0c6f6cad94ef736153304c912c0f18917aeed58d8bd'
EXPECTED={'frozen_mlp':(197889,197889,197889,197889),
          'safe_trcg':(628502,578324,529300,529171),
          'p4_null_w':(357523,240913,347778,231169),
          'p4_a_w':(357523,240913,349858,233249)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def inactive(model,n):
    import torch
    mask={k:torch.zeros_like(p,dtype=torch.bool) for k,p in model.named_parameters()}
    if n=='safe_trcg':
        prefix=('change.','cxr_head.')
        for k in mask:
            if k.startswith(prefix) or k=='projections.logit_scale':mask[k].fill_(True)
        mask['residual.0.weight'][:,640:768]=True
        mask['gate.0.weight'][:,512:640]=True
    elif n.startswith('p4_'):
        prefix=('change_encoder.','quality_encoder.')+ (('age_encoder.',) if n=='p4_null_w' else ())
        for k in mask:
            if k.startswith(prefix) or k=='alignment.logit_scale':mask[k].fill_(True)
        mask['gate.0.weight'][:,518 if n=='p4_null_w' else 534:582]=True
    return mask
def run(repo,results):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(42)
    t8=results/'T8_SUBSTITUTION.json';need(sha(t8)==T8,'T8_HASH')
    out=results/'T9_PARAMETER_AUDIT.json';need(not out.exists(),'OUTPUT_EXISTS')
    with tempfile.TemporaryDirectory(prefix='trcg_t9_') as temp:
        root=Path(temp)
        for rel,h in PINS.items():
            p=repo/rel;need(sha(p)==h,'SOURCE_HASH_'+p.name)
            q=root/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
            need(sha(q)==h,'COPY_HASH')
        for rel in ('src','src/models','p3','p4','p5'):(root/rel/'__init__.py').touch()
        sys.path.insert(0,str(root));sys.dont_write_bytecode=True
        from p5.modeling import build_primary_model
        tree=ast.parse((root/'p3/clean_pipeline.py').read_text(encoding='utf-8-sig'))
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AlignmentProjectors']
        need(len(nodes)==1,'ALIGNMENT_CLASS')
        ns={'nn':nn,'torch':torch,'F':F,'math':math}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'alignment','exec'),ns)
        e=nn.Linear(128,1);c=nn.Linear(512,1);a=ns['AlignmentProjectors']()
        dep={'ehr_head':e,'cxr_head_state':c.state_dict(),'ehr_head_state':e.state_dict(),
             'alignment':a,'alignment_state':a.state_dict(),'clinical_dim':10,'quality_dim':10}
        batch={'ehr_at_48':torch.randn(16,128),'ehr_at_cxr':torch.randn(16,128),
               'cxr':torch.randn(16,512),'cxr_age':torch.linspace(0,48,16),
               'anchor_valid':torch.ones(16),'ehr_quality':torch.rand(16,5),'cxr_entropy':torch.rand(16)}
        rows=[]
        for name,expected in EXPECTED.items():
            m=build_primary_model(name,seed=42,dependencies=copy.deepcopy(dep)).eval()
            # Break identity initialization only in the temporary random model so
            # branch-invariance testing is not vacuous. No optimizer or training.
            if name!='frozen_mlp':
                with torch.no_grad():
                    [l for l in m.residual.modules() if isinstance(l,nn.Linear)][-1].weight.normal_(0,.01)
            ps=dict(m.named_parameters());mask=inactive(m,name)
            allocation=sum(p.numel() for p in ps.values())
            nominal=sum(p.numel() for p in ps.values() if p.requires_grad)
            disabled={k:int(v.sum()) for k,v in mask.items() if v.any()}
            active=allocation-sum(disabled.values())
            active_train=nominal-sum(v for k,v in disabled.items() if ps[k].requires_grad)
            need((allocation,nominal,active,active_train)==expected,'COUNTS_'+name)
            with torch.no_grad():
                before=m(batch)['logits'].clone()
                for k,v in mask.items():
                    if v.any():ps[k][v]+=torch.randn_like(ps[k][v])*3
                after=m(batch)['logits']
                err=float((after-before).abs().max())
                need(torch.isfinite(before).all() and torch.isfinite(after).all() and err<=1e-7,'INACTIVE_INVARIANCE_'+name)
                # Positive control: perturb final prediction path, which must change logits.
                if name=='frozen_mlp':m.fusion.output.bias.add_(1)
                else:m.ehr_head.bias.add_(1)
                pos=float((m(batch)['logits']-after).abs().max())
                need(pos>.5,'POSITIVE_CONTROL_'+name)
            rows.append({'model':name,'allocated_fusion_slots':allocation,
                         'nominal_requires_grad_slots':nominal,'structurally_active_prediction_slots':active,
                         'structurally_active_trainable_prediction_slots':active_train,
                         'inactive_slots_by_tensor':disabled,'synthetic_inactive_perturbation_max_abs_error':err,
                         'positive_control_max_abs_change':pos})
            print('PASS',name,allocation,nominal,active,active_train,flush=True)
        for rel,h in PINS.items():need(sha(repo/rel)==h,'SOURCE_CHANGED')
    report={'status':'PASS','aggregate_only':True,'runner_sha256':sha(__file__),'T8_sha256':T8,
            'source_pins':PINS,'torch':str(torch.__version__),'rows':rows,
            'scope':'fusion module, structurally possible valid-anchor prediction dependency; not measured trained gradients or FLOPs',
            'note':'Logit scale is used in alignment training but not fusion prediction; SafeTRCG copied CXR head not called inside fusion (external entropy remains used). Constant-zero input columns are excluded; active frozen weights included. No claim that all remaining slots have nonzero gradient for every example.',
            'clinical_data_read':False,'checkpoints_loaded':False,'training':False}
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('UPLOAD:',out)
if __name__=='__main__':
    try:run(Path(sys.argv[1]),Path(sys.argv[2]))
    except Exception as e:print('STOPPED',type(e).__name__,str(e),file=sys.stderr);raise
