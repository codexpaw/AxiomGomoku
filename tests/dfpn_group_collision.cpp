#include <bits/stdc++.h>
#define private public
#include "tactics_impl.h"
#undef private
using namespace gomoku;
int main(){
 GeniusPastimeSolver s(9);
 try {s.set_dfpn_tt_capacity(12345); return 1;} catch(const std::invalid_argument&){}
 if(s.dfpn_tt_capacity()!=131072)return 2;
 s.set_dfpn_tt_capacity(4096);
 auto &b=*s.impl;
 b.ensure_dfpn_table();
 b.next_dfpn_epoch();
 auto context=std::make_unique<ParallelDfpn>(b.dfpn_table,b.dfpn_identities,1000,4096);
 b.parallel_dfpn=context.get();
 const auto ma=b.dfpn_meta(AttackMode::Full,true,0,false);
 const auto mb=b.dfpn_meta(AttackMode::Hidden,true,0,false);
 const uint64_t a=(1ull<<50)|445;
 const uint64_t p=(2ull<<50)|445;
 const uint64_t q=(3ull<<50)|444;
 if(&context->lock(a)!=&context->lock(q) || &context->lock(a)==&context->lock(a^2u)) return 3;
 int8_t g[25][25]{};
 g[1][1]=1; s.set_board_fast(g,9);
 DfpnEntry e;
 b.dfpn_store(a,18,ma,9,0,INF_PN,5,false,false,5);
 b.dfpn_store(p,20,ma,9,4,7,9,false);
 if(!context->possibly_cached(a,true)||!context->possibly_cached(p,false)||context->possibly_cached(p,true))return 4;
 if(!b.dfpn_lookup(a,18,ma,5,e)||e.pn!=0||
    b.dfpn_lookup(a,18,ma,4,e)||b.dfpn_lookup(a,18,mb,9,e)||
    !b.dfpn_lookup(p,20,ma,9,e)||e.pn!=4||b.dfpn_lookup(p,20,ma,8,e))return 5;
 b.dfpn_store(q,24,ma,9,INF_PN,0,-1,true,false,0,true);
 if(!b.dfpn_lookup(a,18,ma,9,e)||e.pn!=0||b.dfpn_lookup(p,20,ma,9,e)||
    !b.dfpn_lookup(q,24,ma,9,e)||e.dn!=0||b.dfpn_lookup(q,24,ma,10,e)||
    !context->possibly_cached(a,true)||!context->possibly_cached(q,true)||context->possibly_cached(p,false))return 6;
 g[0][0]=-1; s.set_board_fast(g,9);
 if(b.dfpn_lookup(a,18,ma,9,e)||b.dfpn_lookup(q,24,ma,9,e))return 7;
 // Same-group concurrent stores with different exact identities. A miss
 // is allowed after eviction, but a hit must belong to the caller's board.
 SolverTelemetry tl, tr;
 auto l=b.parallel_clone(tl,*context), r=b.parallel_clone(tr,*context);
 int8_t left[25][25]{}, right[25][25]{};
 left[2][2]=1;right[3][3]=-1;
 l->load(left);r->load(right);
 std::barrier start(2);
 std::atomic<bool> valid=true;
 auto stress=[&](auto& w,int parity) {
  start.arrive_and_wait();
  for(uint64_t i=4;i<12000;++i){
   uint64_t k=((2*i+parity)<<49)|445;
   // Exact wins can be evicted but never read under another board.
   w.dfpn_store(k,31,ma,9,0,INF_PN,8+parity,false,false,3);
   DfpnEntry got;
   if(w.dfpn_lookup(k,31,ma,9,got) && (got.best_move != 8+parity||got.pn!=0))
    valid.store(false);
   const uint64_t other=((2*i+1-parity)<<49)|445;
   if(w.dfpn_lookup(other,31,ma,9,got))valid.store(false);
  }
 };
 std::jthread x([&]{stress(*l,0);}),y([&]{stress(*r,1);});
 x.join();y.join();
 if(!valid.load())return 9;
 b.parallel_dfpn=nullptr;
 s.set_dfpn_tt_capacity(8192);
 b.ensure_dfpn_table();
 if(b.dfpn_table.size()!=8192||b.dfpn_identities.size()!=8192*b.identity_stride()||
    s.dfpn_tt_capacity()!=8192||b.dfpn_lookup(a,18,ma,9,e))return 8;
 std::cout<<"two-way coexistence, same-lock two lanes, independent hints, eviction priority, terminal identity/depth/domain, resize validated\n";
}
