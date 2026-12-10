#pragma once
#include <cstdint>
#include <algorithm>
#include <limits>
namespace gomoku::detail {

template<class Moves>
int dfpn_child_move_or_none(const Moves& moves, int index) {
    return index >= 0 && static_cast<unsigned>(index) < moves.size() ? moves[index] : -1;
}


// Low-overhead exact delayed repair: only a worsened old top-two member
// can invalidate the cached pair. Unselected changes otherwise take O(1);
// repair by scan once at the next query, not on every intermediate update.
template<uint32_t Infinity, unsigned TrackAt = 6> class DfpnDelta {
    static constexpr unsigned None=UINT16_MAX;
    uint64_t total=0;
    unsigned caps=0;
    uint16_t first=None,second=None;
    bool tracking=false, valid=false;

    template<class A, class B>
    static bool better(unsigned i,unsigned j,A& a,B& b) {
        if (j==None) return true;
        if (a[i]!=a[j]) return a[i]<a[j];
        if (b[i]!=b[j]) return b[i]>b[j];
        return i<j;
    }
    template<class A,class B>
    void insert(unsigned i,A& a,B& b) {
        if (better(i,first,a,b)) {second=first;first=i;}
        else if (better(i,second,a,b)) second=i;
    }
public:
    struct Summary { int best; uint32_t first,second; uint64_t sum; bool any_cap; };

    template<class A,class B,class C>
    void rebuild(A& a,B& b,C& cap) {
        total = 0; caps = 0; first = second = None; valid = false;
        for (unsigned i = 0; i < a.size(); ++i) {
            total += b[i];
            caps += bool(cap[i]);
        }
    }

    template<class A,class B,class C>
    void sync_append(A& a,B& b,C& cap) {
        const auto i=a.size()-1;
        total+=b[i]; caps+=bool(cap[i]);
        if (valid) insert(i,a,b);
    }
    template<class A,class B,class C>
    void replace(unsigned i,uint32_t x,uint32_t y,bool c,A& a,B& b,C& cap) {
        const auto x0=a[i],y0=b[i];
        total=total-y0+y;
        caps=caps-bool(cap[i])+c;
        a[i]=x; b[i]=y; cap[i]=c;
        if (!valid || (x0==x && y0==y)) return;
        if (i==first) {
            if (second!=None && better(second,i,a,b)) valid=false;
        } else if (i==second) {
            const bool worsened=x>x0 || (x==x0 && y<y0);
            if (worsened) valid=false;
            else if(better(i,first,a,b)) std::swap(first,second);
        } else insert(i,a,b);
    }
    template<class A,class B>
    Summary summary(A& a,B& b) {
        if (a.empty()) return {-1,Infinity,Infinity,total,caps!=0};
        if (a.size()==1) return {0,a[0],Infinity,total,caps!=0};
        if (!valid) {
            first=second=None;
            uint64_t lo=UINT64_MAX,hi=UINT64_MAX;
            for(unsigned i=0;i<a.size();++i) {
                const auto order=(uint64_t(a[i])<<32)|uint32_t(~b[i]);
                if(order<lo){hi=lo; second=first; lo=order; first=i;}
                else if(order<hi){hi=order; second=i;}
            }
            valid=a.size()>=TrackAt;
        }
        return {first,a[first],a[second],total,caps!=0};
    }
    template<class A, class V>
    bool tied(A& a,uint32_t v,V&& visit) const {
        for(unsigned i=0;i<a.size();++i) if(a[i]==v&&!visit(i)) return false;
        return true;
    }
};
}
