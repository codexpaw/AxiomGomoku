#include <array>
#include <bit>
#include <numeric>
#include <random>
#include <iostream>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include "gomoku_tactics.h"
using U=uint64_t;
struct Key{U a,d;int rem;bool t;bool operator==(const Key&)const=default;};
struct Hash{size_t operator()(const Key& k)const {return k.a*0x9e3779b97f4a7c15ULL^(k.d*0x517cc1b727220a95ULL)^((k.rem*71+k.t)*0x1f8e675d7fb76583ULL);}};
struct Board{
int n; U all; std::vector<U> wins;std::array<std::vector<U>,64> through;std::unordered_map<Key,bool,Hash> cp;
Board(int n):n(n),all(n==8?~U{}:((U{1}<<(n*n))-1)){
for(int r=0;r<n;r++)for(int c=0;c<n;c++)for(auto [dr,dc]: {std::pair{0,1},{1,0},{1,1},{1,-1}}){
 if(r+4*dr>=n||c+4*dc<0||c+4*dc>=n)continue;
 U w=0;for(int x=0;x<5;x++)w|=U{1}<<((r+x*dr)*n+c+x*dc);
 wins.push_back(w);for(U b=w;b;b&=b-1)through[std::countr_zero(b)].push_back(w);
}}
bool line(U mask,int m){for(U w:through[m])if((mask&w)==w)return true;return false;}
U immediate(U m,U o)const{U v=0;for(U w:wins)if(!(w&o)&&std::has_single_bit(w&~m))v|=w&~m;return v;}
bool mm(U a,U d,bool t,int rem){
 if(rem<=0||((a|d)==all))return false;
 Key key{a,d,rem,t};
 if(auto it=cp.find(key);it!=cp.end())return it->second;
 for (U moves=all&~(a|d);moves;moves&=moves-1) {
   const int q=std::countr_zero(moves); const U v=U{1}<<q;
   const bool win=t ? (line(a|v,q)||mm(a|v,d,false,rem-1))
                    : (!line(d|v,q)&&mm(a,d|v,true,rem-1));
   if(win==t) return cp.emplace(key,win).first->second;
 }
 return cp.emplace(key,!t).first->second;
}
};
uint64_t replies=0;
bool audit(Board& b,const std::shared_ptr<gomoku::ProofNode>& p,U a,U d,int max,std::vector<std::pair<int,int>>& swaps){
 if(!p || p->depth<=0 || p->depth>max)return false;
 auto map=[&](int m){for(auto i=swaps.rbegin();i!=swaps.rend();i++)if(m==i->first)m=i->second;else if(m==i->second)m=i->first;return m;};
 int m=map(p->my_move);if(m<0||m>=b.n*b.n||((a|d)>>m&1))return false;
 a|=1ULL<<m;
 if(b.line(a,m))return true;
 U rest=b.all&~(a|d);if(!rest)return false;
 while(rest){int q=std::countr_zero(rest);rest&=rest-1;const U def=d|1ULL<<q;++replies;
  if(b.line(def,q))return false;
  bool found=false;
  for(auto& [r,ch]:p->responses)if(map(r)==q){found=true;if(!audit(b,ch,a,def,p->depth-2,swaps))return false;break;}
  if(found)continue;
  for(auto& alias:p->aliases)if(map(alias.move)==q){
   found=true;if(alias.response_index>=p->responses.size())return false;
   auto& [r,ch]=p->responses[alias.response_index];swaps.emplace_back(r,alias.move);
   bool ok=audit(b,ch,a,def,p->depth-2,swaps);swaps.pop_back();if(!ok)return false;break;}
  if(found)continue;
  int w=map(p->default_killer_move);if(w<0||w>=b.n*b.n||((a|def)>>w&1)||!b.line(a|(1ULL<<w),w))return false;
 }
 return true;
}

static bool has_win(const Board& b, U a) {
 for (auto w:b.wins) if ((w&a)==w) return true;
 return false;
}
int main(int argc,char**argv){
 const int shape=argc>1?std::stoi(argv[1]):0;
 const int n=5+shape%3, nv=8+(shape%2);
 const int T=n*n;
 std::mt19937_64 rng(0xd1f980ull+shape*9783ull);
 Board b(n);
 std::vector<int> order(T);std::iota(order.begin(),order.end(),0);
 U fixed_a=0,fixed_d=0;
 bool fixed_ok=false;
 for(int attempt=0;attempt<100&&!fixed_ok;++attempt){
  if(attempt)std::iota(order.begin(),order.end(),0);
  std::shuffle(order.begin(),order.end(),rng);
  fixed_a=0;fixed_d=0;fixed_ok=true;
  for(int i=nv;i<T;++i){
   const int q=order[i]; const U v=U{1}<<q;
   const int delta=std::popcount(fixed_a)-std::popcount(fixed_d);
   if((delta<0||(delta==0&&(rng()&1u)))&&!b.line(fixed_a|v,q))fixed_a|=v;
   else if(!b.line(fixed_d|v,q))fixed_d|=v;
   else if(!b.line(fixed_a|v,q))fixed_a|=v;
   else {fixed_ok=false;break;}
  }
 }
 if(!fixed_ok)return 6;
 int states=1;for(int i=0;i<nv;++i)states*=3;
 gomoku::GeniusPastimeSolver solver(n);
 solver.node_budget=1000000;
 uint64_t positions=0,checks=0,wins=0,loss_yes=0,unknown=0,losses_unclassified=0;
 const bool full_all_horizons=shape<3;
 for(int code=0;code<states;++code){
  U a=fixed_a,d=fixed_d;int x=code;
  for(int i=0;i<nv;++i,x/=3){const U v=U{1}<<order[i];if(x%3==1)a|=v;if(x%3==2)d|=v;}
  if(has_win(b,a)||has_win(b,d)||((a|d)==b.all))continue;
  if(std::popcount(a)!=std::popcount(d)&&std::popcount(a)!=1+std::popcount(d))continue;
  ++positions;
  const int player=std::popcount(a)==std::popcount(d)?1:-1;
  const U us=player==1?a:d,them=player==1?d:a;
  int8_t grid[25][25]{};
  for(int q=0;q<T;++q)grid[q/n][q%n]=(a>>q&1)?1:(d>>q&1)?-1:0;
  solver.set_board_fast(grid,n);
  const int horizon=std::popcount(b.all&~(a|d));
  auto verify=[&](const gomoku::TSSResult& r,int cap,const char* entry,bool must_answer)->bool{
   const bool win=b.mm(us,them,true,cap);
   std::vector<std::pair<int,int>> swaps;
   bool ok=true;
   if(r.status==gomoku::TSS_WIN){
    ok=win && audit(b,r.proof,us,them,cap,swaps); ++wins;
   } else if(r.status==gomoku::TSS_NONE){
    ok=!win && solver.telemetry.exhaustive_plies>=cap;
   } else if(r.status==gomoku::TSS_LOSS){
    ok=!must_answer && !win && b.mm(them,us,false,cap);++loss_yes;
   } else {
    ok=!must_answer;++unknown;
   }
   ++checks;
   if(!ok){
    std::cerr<<"MISMATCH shape="<<shape<<" code="<<code<<" size="<<n<<" p="<<player
             <<" entry="<<entry<<" cap="<<cap<<" oracle="<<win<<" status="<<int(r.status)
             <<" depth="<<r.depth<<" proved_horizon="<<solver.telemetry.exhaustive_plies<<"\n";
    for(int q=0;q<T;++q)std::cerr<<int(grid[q/n][q%n])<<' ';std::cerr<<'\n';
   }
   return ok;
  };
  const auto t=solver.get_parallel_candidate_threats(player,true);
  if(t.auxiliary_planes.size()!=4u*T || t.feature_planes.size()!=11u*T) return 7;
  if(t.is_immediate_win) {
    const int m=t.immediate_win_move;
    const U v=m>=0&&m<T?U{1}<<m:0;
    if(!v||((us|them)&v)||(!b.line(us|v,m)&&!b.mm(us|v,them,false,t.immediate_win_depth-1))){
       std::cerr<<"MISMATCH invalid feature WIN layout "<<shape<<' '<<code<<'\n';return 8;
    }
  }
  if(t.is_immediate_loss&&!b.mm(them,us,false,t.immediate_loss_depth)){
    std::cerr<<"MISMATCH invalid feature LOSS layout "<<shape<<' '<<code<<'\n';return 9;
  }
  for(int q=0;q<T;++q) {
    if(((us|them)>>q&1) && (t.auxiliary_planes[q]||t.auxiliary_planes[T+q])) return 10;
    if((t.auxiliary_planes[q]&&!t.feature_planes[8*T+q])||
       (t.auxiliary_planes[T+q]&&!t.feature_planes[9*T+q]))return 11;
  }
  for(int h=full_all_horizons?1:horizon;h<=horizon;++h){
   if(!verify(solver.solve_bounded(player,h,1000),h,"bounded",true))return 1;
   if(!verify(solver.solve_dfpn(player,h,1000,-1),h,"dfpn",true))return 2;
  }
  if(!verify(solver.solve_play(player,1000),horizon,"play",false))return 3;
  if(!verify(solver.solve(player,1000),horizon,"solve",false))return 4;
 }
 std::cout<<"shape "<<shape<<" assigned "<<states<<" legal "<<positions<<" entry_checks "<<checks
          <<" certified_wins "<<wins<<" verified_losses "<<loss_yes<<" unknown "<<unknown
          <<" proof_replies "<<replies<<"\n";
}
