// Fixed-duration FIFO/data-edge model, stage-local AOT schedule hill climb.
// Bounds relax all dispatch, transport, signaling, and role-change costs.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using I = int64_t;
template<class T> void read(std::ifstream &f, std::vector<T> &v, size_t n) {
  v.resize(n); f.read(reinterpret_cast<char*>(v.data()), n*sizeof(T));
  if (!f) throw std::runtime_error("short model input");
}
struct Stage { int rank, lo, hi; };
struct Guide { I gap; int rank, tid, stage, epoch; };
struct Model {
  int n,e,d,w,k,s,magic;
  std::vector<int> needed, roots, ends, task, stage_index;
  std::vector<int16_t> owner;
  std::vector<I> duration;
  std::vector<Stage> stages;
  std::vector<I> finish, data_ready;
  std::vector<int> pred;
  std::vector<uint8_t> cause;
  int last_best_node=-1;
  explicit Model(std::string path) {
    std::ifstream f(path,std::ios::binary); int h[7]; f.read((char*)h,sizeof(h));
    n=h[0];e=h[1];d=h[2];w=h[3];k=h[4];s=h[5];magic=h[6];
    if(magic!=0x2435470)throw std::runtime_error("bad magic");
    read(f,needed,k);read(f,roots,4);read(f,ends,4);read(f,task,4*n*3);
    read(f,owner,size_t(d)*4*e*n);read(f,duration,size_t(d)*4*e*n);
    stages.resize(s);f.read((char*)stages.data(),s*sizeof(Stage));
    if(!f)throw std::runtime_error("short stages");
    stage_index.assign(4*n,-1);
    for(int i=0;i<s;i++)for(int t=stages[i].lo;t<stages[i].hi;t++)stage_index[stages[i].rank*n+t]=i;
    size_t count=size_t(e)*4*n;finish.resize(count);data_ready.resize(count);pred.resize(count);cause.resize(count);
  }
  size_t timing_index(int ds,int r,int ep,int t) const { return ((size_t(ds)*4+r)*e+ep)*n+t; }
  size_t node(int r,int ep,int t) const { return (size_t(ep)*4+r)*n+t; }
  I evaluate(const std::vector<int>& map,int ds,bool detail=false,std::vector<Guide>* guides=nullptr) {
    std::vector<I> ready(k), maximum(k), we(4*w,0);
    std::vector<int> count(k), en(k), wn(4*w,-1);
    I pe[4]={0,0,0,0};int pn[4]={-1,-1,-1,-1};
    I best=-1;int bn=-1;
    for(int ep=0;ep<e;ep++) {
      std::fill(ready.begin(),ready.end(),-1);std::fill(maximum.begin(),maximum.end(),-1);
      std::fill(count.begin(),count.end(),0);std::fill(en.begin(),en.end(),-1);
      for(int r=0;r<4;r++){ready[roots[r]]=pe[r];en[roots[r]]=pn[r];}
      for(int pos=2;pos<n;pos++)for(int r=0;r<4;r++) {
        int t=map[r*n+pos];const int *ts=&task[(r*n+t)*3];
        I when=pe[r];int parent=pn[r];uint8_t why=0;
        for(int j=0;j<2;j++)if(ts[j]>=0) {
          if(ready[ts[j]]<0)throw std::runtime_error("non-topological permutation");
          if(ready[ts[j]]>when){when=ready[ts[j]];parent=en[ts[j]];why=j+1;}
        }
        size_t ix=timing_index(ds,r,ep,t),slot=timing_index(ds,r,ep,pos);
        int worker=r*w+owner[slot];int nd=int(node(r,ep,t));
        if(detail)data_ready[nd]=when;
        if(we[worker]>when){when=we[worker];parent=wn[worker];why=3;}
        I end=when+duration[ix];we[worker]=end;wn[worker]=nd;
        if(detail){finish[nd]=end;pred[nd]=parent;cause[nd]=why;}
        if(end>best){best=end;bn=nd;}
        int sig=ts[2];
        if(sig>=0){
          if(end>maximum[sig]){maximum[sig]=end;en[sig]=nd;}
          if(++count[sig]>needed[sig])throw std::runtime_error("event overtrigger");
          if(count[sig]==needed[sig])ready[sig]=maximum[sig];
        }
      }
      for(int r=0;r<4;r++){
        if(ready[ends[r]]<0)throw std::runtime_error("unfinished END");
        pe[r]=ready[ends[r]];pn[r]=en[ends[r]];
      }
    }
    last_best_node=bn;
    if(guides){
      guides->clear();
      for(int nd=bn;nd>=0;nd=pred[nd]){
        int t=nd%n,r=(nd/n)%4,ep=nd/(4*n),st=stage_index[r*n+t];
        if(cause[nd]==3 && st>=0)guides->push_back({finish[pred[nd]]-data_ready[nd],r,t,st,ep});
      }
      std::sort(guides->begin(),guides->end(),[](const Guide&a,const Guide&b){return a.gap>b.gap;});
    }
    return best;
  }
};

std::pair<double,double> quality(const std::vector<I>& v,const std::vector<I>& base) {
  double worst=0,sum=0;for(size_t i=0;i<v.size();i++){double r=double(v[i])/base[i];worst=std::max(worst,r);sum+=r;}
  return {worst,sum/v.size()};
}
bool better(std::pair<double,double>a,std::pair<double,double>b){
  return a.first < b.first-1e-12 || (std::abs(a.first-b.first)<1e-12 && a.second<b.second-1e-12);
}
void json_values(std::ostream &f,const std::vector<I>&v) {
  f<<'[';for(size_t i=0;i<v.size();i++){if(i)f<<',';f<<v[i];}f<<']';
}
void save_maps(std::string p,const std::vector<int>&map,int n){
  std::ofstream f(p);f<<'[';for(int r=0;r<4;r++){if(r)f<<',';f<<'[';
    for(int t=0;t<n;t++){if(t)f<<',';f<<map[r*n+t];}f<<']';}f<<"]\n";
}
int main(int argc,char**argv){
  if(argc<3)throw std::runtime_error("usage: search model.bin output-dir [iterations] [seed]");
  Model m(argv[1]);std::string out=argv[2];int iterations=argc>3?std::stoi(argv[3]):2000;
  uint64_t seed=argc>4?std::stoull(argv[4]):20261123;std::mt19937_64 rng(seed);
  std::vector<int> best(4*m.n),candidate,inverse(4*m.n);
  for(int r=0;r<4;r++)std::iota(best.begin()+r*m.n,best.begin()+(r+1)*m.n,0);
  std::vector<I> baseline(m.d),values(m.d),best_values;
  for(int ds=0;ds<m.d;ds++)baseline[ds]=m.evaluate(best,ds);
  if(argc>5){std::ifstream f(argv[5],std::ios::binary);f.read((char*)best.data(),best.size()*sizeof(int));if(!f)throw std::runtime_error("short initial maps");}
  best_values.resize(m.d);for(int ds=0;ds<m.d;ds++)best_values[ds]=m.evaluate(best,ds);
  auto initial_values=best_values;auto q=quality(best_values,baseline);
  std::ofstream baseline_file(out+"/native-baseline.json");json_values(baseline_file,baseline);baseline_file<<'\n';baseline_file.close();
  std::ofstream log(out+"/search-history.jsonl");int accepts=0,evaluated=0;size_t moved=0;
  std::cout<<"BASELINE ";json_values(std::cout,baseline);std::cout<<std::endl;
  std::vector<Guide> guides;
  int guide_ds=0;
  auto refresh=[&](){
    guide_ds=int(std::max_element(best_values.begin(),best_values.end(),[&](I a,I b){return a<b;})-best_values.begin());
    // Cycle capture selection independently of absolute duration scale.
    guide_ds=accepts%m.d;
    m.evaluate(best,guide_ds,true,&guides);
    for(int r=0;r<4;r++)for(int p=0;p<m.n;p++)inverse[r*m.n+best[r*m.n+p]]=p;
  };
  refresh();
  for(int step=0;step<iterations;step++){
    candidate=best;int st,rank,a,b,op=step%8;I gap=0;
    if(!guides.empty() && op<6){
      const auto &g=guides[rng()%std::min<size_t>(64,guides.size())];
      st=g.stage;rank=g.rank;a=inverse[rank*m.n+g.tid];gap=g.gap;
      const auto &s=m.stages[st];
      if(op<3){b=s.lo+int(rng()%(s.hi-s.lo));}
      else {int reach=std::max(1,a-s.lo);b=s.lo+int(rng()%reach);}
    }else{
      st=int(rng()%m.s);const auto&s=m.stages[st];rank=s.rank;
      a=s.lo+int(rng()%(s.hi-s.lo));b=s.lo+int(rng()%(s.hi-s.lo));
    }
    if(a==b)continue;
    auto start=candidate.begin()+rank*m.n;
    if(op==4 || op==5){
      if(b<a)std::rotate(start+b,start+a,start+a+1);
      else std::rotate(start+a,start+a+1,start+b+1);
    }else if(op==7 && step<800){
      const auto&s=m.stages[st];
      // A short cyclic rotation changes placement without scanning at runtime.
      int shift=1+int(rng()%(s.hi-s.lo-1));std::rotate(start+s.lo,start+s.lo+shift,start+s.hi);
    }else std::swap(start[a],start[b]);
    bool equal=candidate==best;if(equal)continue;
    for(int ds=0;ds<m.d;ds++)values[ds]=m.evaluate(candidate,ds);
    auto next=quality(values,baseline);bool accept=better(next,q);evaluated++;
    log<<"{\"step\":"<<step<<",\"op\":"<<op<<",\"rank\":"<<rank<<",\"stage\":"<<st
       <<",\"positions\":["<<a<<','<<b<<"],\"guide_gap_ns\":"<<gap<<",\"bounds_ns\":";
    json_values(log,values);log<<",\"accepted\":"<<(accept?"true":"false")<<"}\n";
    if(accept){
      best.swap(candidate);best_values=values;q=next;accepts++;refresh();
      save_maps(out+"/best-maps.json",best,m.n);log.flush();
      std::cout<<"ACCEPT step="<<step<<" count="<<accepts<<" bounds_ns=";json_values(std::cout,values);std::cout<<std::endl;
    }
    if(step%100==0){std::cout<<"PROGRESS "<<step<<'/'<<iterations<<" evaluated="<<evaluated<<std::endl;log.flush();}
  }
  // Validate permutation and exact stage membership, including all pinned slots.
  for(int r=0;r<4;r++){
    std::vector<int> v(best.begin()+r*m.n,best.begin()+(r+1)*m.n);std::sort(v.begin(),v.end());
    for(int t=0;t<m.n;t++){
      if(v[t]!=t)throw std::runtime_error("not permutation");
      if(m.stage_index[r*m.n+t]!=m.stage_index[r*m.n+best[r*m.n+t]])throw std::runtime_error("stage crossed");
      if(m.stage_index[r*m.n+t]<0 &&best[r*m.n+t]!=t)throw std::runtime_error("pinned task moved");
      if(best[r*m.n+t]!=t)moved++;
    }
  }
  save_maps(out+"/best-maps.json",best,m.n);
  std::ofstream result(out+"/result.json");
  result<<"{\"iterations\":"<<iterations<<",\"evaluated\":"<<evaluated<<",\"accepted\":"<<accepts
        <<",\"moved_slots\":"<<moved<<",\"seed\":"<<seed<<",\"baseline_ns\":";json_values(result,baseline);
  result<<",\"candidate_ns\":";json_values(result,best_values);result<<"}\n";
  for(int ds=0;ds<m.d;ds++){
    m.evaluate(best,ds,true);
    std::ofstream chain(out+"/candidate-chain-"+std::to_string(ds)+".csv");
    chain<<"epoch,rank,original_task,cause,finish_ns,data_ready_ns,parent\n";
    for(int nd=m.last_best_node;nd>=0;nd=m.pred[nd])
      chain<<nd/(4*m.n)<<','<<(nd/m.n)%4<<','<<nd%m.n<<','<<int(m.cause[nd])<<','<<m.finish[nd]<<','<<m.data_ready[nd]<<','<<m.pred[nd]<<'\n';
  }
  std::cout<<"DONE evaluated="<<evaluated<<" accepted="<<accepts<<" moved="<<moved<<std::endl;
}
