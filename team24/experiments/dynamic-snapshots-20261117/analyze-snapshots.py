from pathlib import Path
from collections import Counter
import json,sys,hashlib,numpy as np
P=Path(sys.argv[1]);reference=[151667,198,32313];VOCAB=151936;PAD=153600
compiled={('fifo',96):P/'1-fifo-w96/compiled',('dynamic_sync',96):P/'2-dynamic_sync-w96/compiled',('dynamic_sync',100):P/'3-dynamic_sync-w100/compiled'}
def bf16(path):return (np.fromfile(path,dtype=np.uint16).astype(np.uint32)<<16).view(np.float32)
def paths(folder,t):return {k:Path(v) if Path(v).exists() else folder/'snapshots'/Path(v).name for k,v in t['snapshots'].items()}
base={};rows=[]
for folder in sorted(P.iterdir()):
 if not folder.is_dir() or not (folder/'output.json').exists():continue
 meta=json.loads((folder/'output.json').read_text());W=meta['num_workers'];policy=meta['runtime_policy'];G=[json.loads((compiled[policy,W]/f'task_graph_rank{r}.json').read_text()) for r in range(4)]
 expected=[]
 for rank in range(4):
  arr=np.zeros(len(G[rank]['all_events']),dtype=np.uint64)
  for g in G:
   for task in g['all_tasks'][1:]:
    e=task['trigger_event']
    if e!=0x7ffffffffffffffe and (e>>32)&0xffff==rank:arr[e&0xffffffff]+=1
  expected.append(arr)
 for rank in range(4):
  trials=json.loads((folder/f'rank{rank}.trials.json').read_text())['trials']
  for t in trials:
   f=paths(folder,t);tokens=t['token_ids_by_request'][0];counters=np.fromfile(f['__event_counters'],np.uint64);begin=G[rank]['all_tasks'][1]['trigger_event']&0xffffffff;passes=int(counters[begin]);lastrow=0 if passes>15 else max(0,min(8,115-8*(passes-1))-1)
   logits=bf16(f['argmax_in']).reshape(-1,PAD)[lastrow];pv=bf16(f['argmax_part_value']).reshape(-1,W)[lastrow];pi=np.fromfile(f['argmax_part_index'],np.int64).reshape(-1,W)[lastrow];outs=np.fromfile(f['__output_tokens'],np.int64);inputs=np.fromfile(f['__input_tokens'],np.int64);selected=int(outs[lastrow]);mx=float(np.nanmax(logits[:VOCAB]));badvalues=[];badindices=[];width=PAD//W
   for k in range(W):
    lo=k*width;hi=min(lo+width,VOCAB);values=logits[lo:hi];ev=float(np.nanmax(values)) if len(values) else float(np.float32(-49920))
    if pv[k]!=ev:badvalues.append(k)
    if len(values) and not (0<=pi[k]<len(values) and values[pi[k]]==pv[k]):badindices.append(k)
   wrongcounter=np.flatnonzero(counters!=expected[rank]*passes)
   row={'case':folder.name,'rank':rank,'trial':t['trial'],'tokens':tokens,'matches_fifo':tokens==reference,'passes':passes,'valid_last_row':lastrow,'selected_output_token':selected,'committed_token_matches_selection':bool(tokens and tokens[-1]==selected),'selected_is_max_of_captured_logits':bool(0<=selected<VOCAB and logits[selected]==mx),'captured_logit_max':mx,'selected_logit':float(logits[selected]) if 0<=selected<PAD else None,'nan_logits':int(np.isnan(logits[:VOCAB]).sum()),'bad_partial_values':badvalues,'bad_partial_indices':badindices,'counter_mismatch_count':len(wrongcounter),'counter_examples':[{'event':int(e),'actual':int(counters[e]),'expected':int(expected[rank][e]*passes)} for e in wrongcounter[:10]],'top_tokens':[int(x) for x in np.argsort(np.nan_to_num(logits[:VOCAB],nan=-np.inf))[-5:][::-1]],'final_input_tokens':inputs[:lastrow+1].tolist()}
   arrays={'logits':logits,'rmsnorm_out':bf16(f['rmsnorm_out']).reshape(8,-1)[lastrow],'mlp_final':bf16(f['mlp_final']).reshape(8,-1)[lastrow],'attn_allreduce_out':bf16(f['attn_allreduce_out']).reshape(8,-1)[lastrow]}
   if policy=='fifo' and tokens==reference and rank not in base:base[rank]={k:v.copy() for k,v in arrays.items()}
   if rank in base and tokens[:2]==reference[:2] and passes==17:
    row['same_input_prefix_comparison']={k:{'equal_elements':int((v==base[rank][k]).sum()),'elements':len(v),'max_abs_difference':float(np.nanmax(np.abs(v-base[rank][k])))} for k,v in arrays.items()}
   rows.append(row)
summary={}
for name in sorted({r['case'] for r in rows}):
 rr=[r for r in rows if r['case']==name];summary[name]={'rank_trials':len(rr),'token_mismatches':sum(not r['matches_fifo'] for r in rr),'selection_not_max_of_logits':sum(not r['selected_is_max_of_captured_logits'] for r in rr),'committed_token_differs_from_selection':sum(not r['committed_token_matches_selection'] for r in rr),'trials_with_bad_partial_values':sum(bool(r['bad_partial_values']) for r in rr),'trials_with_bad_partial_indices':sum(bool(r['bad_partial_indices']) for r in rr),'trials_with_counter_mismatches':sum(bool(r['counter_mismatch_count']) for r in rr)}
(P/'snapshot-analysis.json').write_text(json.dumps({'reference_tokens':reference,'summary':summary,'rank_trials':rows},indent=2)+'\n');print(json.dumps(summary,indent=2))
