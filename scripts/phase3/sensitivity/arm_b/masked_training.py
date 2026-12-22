"""Derived only from pinned original stage1 train_alignment, 4 exact substitutions."""
def train_alignment(api,core,j,fit,monitor,device,seed,recipe,root,contract,interrupt_after=None):
    need(not set(fit['subject_id'])&set(monitor['subject_id']) and contract['recipe']==recipe,'alignment_scope')
    api.configure_reproducibility(seed,device=device)
    e,c=core.valid_alignment_pairs(fit,torch.device('cpu'));me,mc=core.valid_alignment_pairs(monitor,device)
    effective,drop=api.alignment_batch_plan(valid_anchor_count=len(e),requested_batch_size=recipe['requested_batch_size'])
    codes=subject_codes(fit); monitor_codes=subject_codes(monitor).to(device); need(len(codes)==len(e) and len(monitor_codes)==len(me),"subject_pair_length"); ds=TensorDataset(e,c,codes);sampler=api.EpochRandomSampler(ds,seed=seed);loader=DataLoader(ds,batch_size=effective,sampler=sampler,drop_last=drop,num_workers=0)
    model=api.AlignmentProjectors().to(device);existing=finished(root,contract,model)
    if existing is not None:return model,existing
    opt=torch.optim.AdamW(model.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'])
    history,best,bad=journal_start(j,root,contract,model,opt,None)
    for epoch in range(len(history)+1,recipe['epoch_limit']+1):
        if bad>=recipe['patience']:break
        sampler.set_epoch(epoch);model.train();losses=[]
        for a,b,ids in loader:
            opt.zero_grad(set_to_none=True);loss=masked_loss(model,a.to(device),b.to(device),ids.to(device));need(torch.isfinite(loss).item() and loss.item()>=0,'alignment_loss');loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(float(loss.detach().cpu()))
        need(bool(losses),'alignment_empty_epoch');model.eval()
        with torch.inference_mode():ml=float(masked_loss(model,me,mc,monitor_codes).cpu())
        need(math.isfinite(ml) and ml>=0,'alignment_monitor_loss')
        if best is None or ml<best['loss']-1e-6:best={'epoch':epoch,'loss':ml,'state':state_cpu(model)};bad=0
        else:bad+=1
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'monitor_loss':ml,'best_epoch':best['epoch'],'bad_epochs':bad})
        journal_epoch(j,root,contract,epoch,model,opt,None,best,history)
        print(f'ALIGNMENT_EPOCH {epoch} best={best["epoch"]}',file=sys.stderr,flush=True)
        if interrupt_after==epoch:return None,None
    return model,finalize(root,contract,model,best,history)
