from pathlib import Path
import json,collections,numpy as np,ast,copy
P=Path(__file__).resolve().parent;S=P.parent/'trace-attribution-20261109';R=json.loads((P/'producer-chain-analysis.json').read_text())
G=[json.loads((S/'graphs'/f'four-long-task_graph_{r}.json').read_text()) for r in range(4)]
# Validate actual exported paths against the explicit global dependency graph.
for trial in range(1,6):
 data=json.loads((P/f'trial-{trial}-relaxed-chain.json').read_text());path=data['path'];total=0
 for x in path:
  t=G[x['rank']]['all_tasks'][x['task']];assert t['task_type']==x['type'];total+=round(x['duration_us']*1000)
 for parent,child in zip(path,path[1:]):
  p=G[parent['rank']]['all_tasks'][parent['task']];c=G[child['rank']]['all_tasks'][child['task']]
  if parent['iteration']==child['iteration']:assert p['trigger_event']==c['dependent_event']
  else:
   assert child['iteration']==parent['iteration']+1 and child['rank']==parent['rank'] and child['task']==2
   assert G[parent['rank']]['all_events'][p['trigger_event']&0xffffffff]['event_type']==910
 assert abs(total/1e6-data['length_ms'])<1e-8
 t=R['trials'][trial-1]
 for stage,s in t['sensitivity'].items():
  delta=s['model_chain_reduction_ms'];assert delta>=0
  assert delta<=0.1*t['selected_chain_by_stage_ms'].get(stage,0)+0.01
print('PASS: five paths have real dependency edges, valid per-rank iteration edges, and exact weight sums')
# Independently test the model against a small explicit predecessor DAG.
source=ast.parse((P/'analyze-producer-chains.py').read_text())
fn=next(x for x in source.body if isinstance(x,ast.FunctionDef) and x.name=='chain_model')
N=6;I=2;dep=np.full((4,N),-1,np.int32);sig=dep.copy();typ=dep.copy();stage=dep.copy();ends=[]
for r in range(4):
 sig[r,2]=r*4;dep[r,3]=r*4;sig[r,3]=((r+1)%4)*4+1
 dep[r,4]=r*4+1;sig[r,4]=r*4+2;dep[r,5]=r*4+2;sig[r,5]=r*4+3
 typ[r,2:]=[101,301,107,111];stage[r,2:]=[0,1,2,3];ends.append([r*4+3])
D=np.random.default_rng(24).integers(1,100,size=(I,4,N),dtype=np.int64);D[:,:,:2]=0
ns={'np':np,'collections':collections,'N':N,'dep':dep,'sig':sig,'typ':typ,'stage':stage,'ends':ends,'event_ids':dict.fromkeys(range(16)),'STAGES':['root','send','reduce','end'],'layer':np.zeros_like(stage)}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'<chain model>','exec'),ns)
length,slack,path,parts=ns['chain_model'](D,keep=True)
values={}
for it in range(I):
 for t in range(2,N):
  for r in range(4):
   if t==2:parents=[] if it==0 else [(it-1,r,5)]
   elif t==3:parents=[(it,r,2)]
   elif t==4:parents=[(it,(r-1)%4,3)]
   else:parents=[(it,r,4)]
   weight=0 if t==3 else int(D[it,r,t])
   values[it,r,t]=max((values[x] for x in parents),default=0)+weight
assert length==max(values.values())
assert all(slack[x['iteration']-1,x['rank'],x['task']]==0 for x in path)
print('PASS: synthetic cross-rank/two-iteration predecessor DAG and backward zero slack')
selected=[]
for wanted in ['attention','mlp_down','qkv']:
 candidates=[x for x in R['examples'] if x['producer_stage']==wanted and x['relaxed_model_slack_us']<=2]
 if not candidates:continue
 x=copy.deepcopy(max(candidates,key=lambda x:x['consumer_wait_during_this_producer_execution_us']))
 selected.append(x)
# The LM head can matter even when no consumer is already polling during it.
trial=5;chain=json.loads((P/f'trial-{trial}-relaxed-chain.json').read_text())['path']
x=max((x for x in chain if x['stage']=='lm_head'),key=lambda x:x['duration_us'])
r,t,it=x['rank'],x['task'],x['iteration']-1;a=np.load(S/f'4g-long-r{r}-t{trial}-mapped.npz')['tasks'];row=a[it,t]
e=G[r]['all_tasks'][t]['trigger_event'];cc=[j for j,y in enumerate(G[r]['all_tasks']) if y['dependent_event']==e]
assert cc
c=min(cc,key=lambda j:a[it,j,2]);cr=a[it,c]
selected.append({'trial':trial,'rank':r,'iteration':it+1,'producer_task':t,'producer_stage':'lm_head','producer_type':120,'producer_layer':-1,'producer_worker':int(row[8]),'consumer_task':c,'consumer_stage':'sampling','consumer_worker':int(cr[8]),'consumer_count_in_group':len(cc),'consumer_wait_during_this_producer_execution_us':max(0,min(int(cr[3]),int(row[1]))-max(int(cr[2]),int(row[0])))/1e3,'producer_duration_us':int(row[1]-row[0])/1e3,'relaxed_model_slack_us':0.0})
for x in selected:
 r,t,c,it=x['rank'],x['producer_task'],x['consumer_task'],x['iteration']-1
 a=np.load(S/f"4g-long-r{r}-t{x['trial']}-mapped.npz")['tasks']
 x['producer_record']=a[it,t].tolist();x['consumer_record']=a[it,c].tolist()
(P/'selected-examples.json').write_text(json.dumps(selected,indent=2)+'\n')
(P/'validation.json').write_text(json.dumps({'actual_paths_checked':5,'synthetic_global_dag':'passed','backward_zero_slack':'passed','duration_sensitivity_monotonicity':'passed','selected_examples':len(selected),'timestamp_subtraction_across_gpus':False},indent=2)+'\n')
for x in selected:print('EXAMPLE',x['producer_stage'],x['trial'],x['rank'],x['iteration'],x['producer_task'],x['consumer_task'],'compute_us',x['producer_duration_us'],'consumer_overlap_us',x['consumer_wait_during_this_producer_execution_us'],'model_slack_us',x['relaxed_model_slack_us'])
