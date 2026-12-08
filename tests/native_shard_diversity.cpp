#include "native_search.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>

using namespace gomoku;
static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
static int visits(const NativeSearchResult& res) {
    return std::accumulate(res.actions.begin(), res.actions.end(),0,[](int n, const auto& a){return n+a.visits;});
}
static void equal(const NativeSearchResult& a, const NativeSearchResult& b) {
    check(a.move==b.move && a.value==b.value && a.visits==b.visits && a.actions.size()==b.actions.size(),
          "root result not deterministic");
    for(size_t i=0;i<a.actions.size();++i){
        const auto& x=a.actions[i]; const auto& y=b.actions[i];
        check(x.move==y.move && x.prior==y.prior && x.visits==y.visits && x.value==y.value,"edge result not deterministic");
    }
}
int main() {
    NativeSearch s("");
    RuleBoard b(9, Rule::Freestyle);
    auto one=s.search(b,1,20000,2,1);
    check(one.visits==2 && visits(one)==1 && one.move==40,"original single-shard opening");
    auto multi=s.search(b,1,20000,16,8);
    check(multi.visits==16 && visits(multi)==8,"multi-shard root and edge budget");
    check(std::count_if(multi.actions.begin(),multi.actions.end(),[](const auto& m){return m.visits==1;})==8,
          "eight shards must explore eight different opening edges");
    equal(multi,s.search(b,1,20000,16,8));
    for (size_t i=0;i<multi.actions.size();++i) {
        const auto &a=multi.actions[i], &o=one.actions[i];
        check(a.move==o.move && a.prior==o.prior && b.judge(a.move,1)==MoveResult::Play,
              "root policy and legality must not change");
    }
    auto exact=s.search(b,1,20000,51,8);
    check(exact.visits==51 && visits(exact)==43 && std::isfinite(exact.value),"odd budget lost visits");
    equal(exact,s.search(b,1,20000,51,8));
    auto tiny=s.search(b,1,20000,8,8);
    check(tiny.visits==8 && visits(tiny)==4,"tiny budgets must do actual work past root expansions");
    int callback_calls=0;
    auto eval=[&](std::span<const float> features) {
        ++callback_calls;
        return std::pair(std::vector<float>(features.size()/10, 1.f),.125f);
    };
    auto eval_one=s.search(b,1,20000,30,1,eval);
    const int eval_count=std::exchange(callback_calls,0);
    auto eval_eight=s.search(b,1,20000,30,8,eval);
    equal(eval_one,eval_eight);
    check(eval_count==callback_calls,"callback evaluator was not kept serial");
    for(int m:{37,38,39,40}) check(b.play(m,1)==MoveResult::Play,"invalid test setup");
    auto won=s.search(b,1,20000,16,8);
    check(won.value==1 && (won.move==36||won.move==41) && won.visits==0,"root win shortcut");
    auto lost=s.search(b,-1,20000,16,8);
    check(lost.value==-1 && lost.visits==0,"root loss shortcut");
    std::cout << "deterministic eight-way root divergence, legal original priors, budget, callback and proof parity passed\n";
}
