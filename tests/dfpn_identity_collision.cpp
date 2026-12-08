// Test-only access: deliberately force an equal hash without any production knob.
#include <bits/stdc++.h>
#define private public
#include "tactics_impl.h"
#undef private
int main(){
 using namespace gomoku;
 GeniusPastimeSolver s(9); auto& b=*s.impl;
 b.ensure_dfpn_table(); b.next_dfpn_epoch();
 int8_t g[25][25]{}; g[4][4]=1; s.set_board_fast(g,9);
 const auto meta=b.dfpn_meta(AttackMode::Full,true,0,false);
 const uint64_t key=123456; const uint32_t crc=3981; DfpnEntry e;
 b.dfpn_store(key,crc,meta,8,INF_PN,0,-1,true,false,0,true);
 if(!b.dfpn_lookup(key,crc,meta,8,e) || e.dn!=0 || b.dfpn_lookup(key,crc,meta,9,e))return 1;
 g[0][0]=-1;s.set_board_fast(g,9);
 if(b.dfpn_lookup(key,crc,meta,8,e))return 2;
 b.dfpn_store(key,crc,meta,8,0,INF_PN,12,false,false,3,true);
 if(!b.dfpn_lookup(key,crc,meta,8,e) || e.pn!=0)return 3;
 g[0][0]=0;s.set_board_fast(g,9);
 if(b.dfpn_lookup(key,crc,meta,8,e)||
    !b.dfpn_lookup(key,crc,meta,8,e,false,0,1)||
    b.dfpn_lookup(key,crc,meta,8,e,false,0,0))return 4;
 std::cout<<"forced equal hashes: rejected another board, verified exact child and horizon\n";
}
