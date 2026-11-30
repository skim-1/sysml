from pathlib import Path
from collections import Counter
import json,sys,numpy as np
P=Path(sys.argv[1]);VOCAB=151936;PAD=153600;REF=[151667,198,32313]
def bf(path):return (np.fromfile(path,np.uint16).astype(np.uint32)<<16).view(np.float32)
def rounded(a):
 bits=np.asarray(a,np.float32).view(np.uint32);b=((bits+np.uint32(0x7fff)+((bits>>16)&1))>>16).astype(np.uint16)
 return (b.astype(np.uint32)<<16).view(np.float32)
def sum4(rows):
 x=np.zeros_like(rows[0],dtype=np.float32)
 for v in rows:x=np.add(x,v,dtype=np.float32)
 return rounded(x)
def paths(folder,t):return {k:Path(v) if Path(v).exists() else folder/'snapshots'/Path(v).name for k,v in t['snapshots'].items()}
registry={}
for f in P.glob('*/compiled/kernel_metadata_rank0.json'):
 m=json.loads(f.read_text());registry[m['runtime_policy'],m['num_workers'],m['num_local_schedulers']//4,m.get('communication_buffers',1)]=f.parent
base={};basefolder=P/'compile-reference'
if (basefolder/'output.json').exists():
 for rank in range(4):
  trials=json.loads((basefolder/f'rank{rank}.trials.json').read_text())['trials'];f=paths(basefolder,trials[0])
  base[rank]={k:bf(f[k]).reshape(8,-1)[0].copy() for k in ['argmax_in','rmsnorm_out','mlp_final','attn_allreduce_out']}
rows=[];graphs={};witnesses=[]
for folder in sorted(P.iterdir()):
 if not folder.is_dir() or not (folder/'output.json').exists():continue
 meta=json.loads((folder/'output.json').read_text());W=meta['num_workers'];H=meta.get('lm_head_partitions',W);S=meta['num_scheduler_blocks'];B=meta['communication_buffers'];policy=meta['runtime_policy'];key=policy,W,S,B
 G=[json.loads((registry[key]/f'task_graph_rank{r}.json').read_text()) for r in range(4)];graphs[folder.name]={'task_counts':[len(g['all_tasks']) for g in G],'event_counts':[len(g['all_events']) for g in G]}
 expected=[]
 for rank in range(4):
  ex=np.zeros(len(G[rank]['all_events']),np.uint64)
  for g in G:
   for t in g['all_tasks'][1:]:
    e=t['trigger_event']
    if e!=0x7ffffffffffffffe and ((e>>32)&0xffff)==rank:ex[e&0xffffffff]+=1
  expected.append(ex)
 trials=[json.loads((folder/f'rank{rank}.trials.json').read_text())['trials'] for rank in range(4)];assert len({len(t) for t in trials})==1
 for i in range(len(trials[0])):
  fs=[paths(folder,t[i]) for t in trials];counters=[np.fromfile(f['__event_counters'],np.uint64) for f in fs];passes=[int(c[G[r]['all_tasks'][1]['trigger_event']&0xffffffff]) for r,c in enumerate(counters)];assert len(set(passes))==1
  last=0 if passes[0]>15 else max(0,min(8,115-8*(passes[0]-1))-1)
  attn=[bf(f['attn_proj_out']).reshape(8,4096)[last] for f in fs];mlp=[bf(f['mlp_out']).reshape(8,4096)[last] for f in fs];exp_attn=sum4(attn);exp_mlp=sum4(mlp)
  for rank in range(4):
   t=trials[rank][i];f=fs[rank];tokens=t['token_ids_by_request'][0];logits=bf(f['argmax_in']).reshape(8,PAD)[last];pv=bf(f['argmax_part_value']).reshape(8,H)[last];pi=np.fromfile(f['argmax_part_index'],np.int64).reshape(8,H)[last];outs=np.fromfile(f['__output_tokens'],np.int64);inputs=np.fromfile(f['__input_tokens'],np.int64);selected=int(outs[last]);mx=float(np.nanmax(logits[:VOCAB]));width=PAD//H;badpartials=[]
   for k in range(H):
    values=logits[k*width:min((k+1)*width,VOCAB)];ev=float(np.nanmax(values)) if len(values) else -49920.
    if pv[k]!=ev or (len(values) and not(0<=pi[k]<len(values) and values[pi[k]]==pv[k])):badpartials.append(k)
   ar=bf(f['attn_allreduce_out']).reshape(8,4096)[last];mr=bf(f['mlp_final']).reshape(8,4096)[last];am=ar!=exp_attn;mm=mr!=exp_mlp
   incoming=bf(f['all_reduce_buf_alt'] if B==2 else f['all_reduce_buf']).reshape(4,8,4096)[:,last];remote_bad=sum(int((incoming[r]!=mlp[r]).sum()) for r in range(4) if r!=rank)
   mixed=np.zeros(4096,bool);mix_counts={}
   if B==1 and am.any():
    other=[r for r in range(4) if r!=rank]
    for bits in range(1,8):
     terms=[a for a in attn]
     for j,r in enumerate(other):
      if bits&(1<<j):terms[r]=mlp[r]
     mixture=sum4(terms);matches=am&(mixture==ar);mix_counts[str(bits)]=int(matches.sum());mixed|=matches
     if matches.any() and len(witnesses)<10:
      col=int(np.flatnonzero(matches)[0]);witnesses.append({'case':folder.name,'rank':rank,'trial':i,'column':col,'expected_attention_sum':float(exp_attn[col]),'actual_attention_reduction':float(ar[col]),'remote_ranks':other,'ranks_substituted_with_later_mlp':[r for j,r in enumerate(other) if bits&(1<<j)],'attention_contributions':[float(v[col]) for v in attn],'later_mlp_contributions':[float(v[col]) for v in mlp]})
   row={'case':folder.name,'rank':rank,'trial':i,'workers':W,'head_partitions':H,'buffers':B,'tokens':tokens,'matches_fifo':tokens==REF,'passes':passes[rank],'committed_matches_selected':bool(tokens and selected==tokens[-1]),'selected_is_max_of_logits':bool(0<=selected<VOCAB and logits[selected]==mx),'bad_partial_count':len(badpartials),'bad_partial_chunks':badpartials,'counter_mismatch_count':int((counters[rank]!=expected[rank]*passes[rank]).sum()),'attention_reduction_mismatching_elements':int(am.sum()),'attention_reduction_max_abs_error':float(np.max(abs(ar-exp_attn))),'mlp_reduction_mismatching_elements':int(mm.sum()),'mlp_reduction_max_abs_error':float(np.max(abs(mr-exp_mlp))),'final_remote_mlp_buffer_mismatches':remote_bad,'attention_mismatches_matching_later_mlp_mixtures':int(mixed.sum()),'mixture_patterns':mix_counts}
   if rank in base and tokens[:2]==REF[:2] and passes[rank]==17:
    row['same_prefix_comparison']={k:{'mismatching_elements':int((v!=base[rank][k]).sum()),'max_abs_error':float(np.nanmax(abs(v-base[rank][k])))} for k,v in [('argmax_in',logits),('rmsnorm_out',bf(f['rmsnorm_out']).reshape(8,4096)[last]),('mlp_final',mr),('attn_allreduce_out',ar)]}
   rows.append(row)
summary={}
for name in sorted({r['case'] for r in rows}):
 rr=[r for r in rows if r['case']==name];summary[name]={'rank_trials':len(rr),'token_mismatches':sum(not r['matches_fifo'] for r in rr),'trials_with_bad_partials':sum(r['bad_partial_count']>0 for r in rr),'trials_with_counter_mismatches':sum(r['counter_mismatch_count']>0 for r in rr),'trials_with_bad_attention_reductions':sum(r['attention_reduction_mismatching_elements']>0 for r in rr),'trials_with_bad_mlp_reductions':sum(r['mlp_reduction_mismatching_elements']>0 for r in rr),'attention_elements_matching_later_mlp_mixtures':sum(r['attention_mismatches_matching_later_mlp_mixtures'] for r in rr),'same_prefix_rmsnorm_different_from_reference':sum(r.get('same_prefix_comparison',{}).get('rmsnorm_out',{}).get('mismatching_elements',0)>0 for r in rr)}
(P/'correctness-analysis.json').write_text(json.dumps({'reference_tokens':REF,'summary':summary,'graphs':graphs,'overwrite_witnesses':witnesses,'rank_trials':rows},indent=2)+'\n');print(json.dumps(summary,indent=2))
