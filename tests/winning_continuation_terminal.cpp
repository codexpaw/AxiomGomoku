#include "gomoku_tactics.h"

#include <stdexcept>
#include <iostream>
#include <memory>
using namespace gomoku;

static void require(bool cond, const char* message) { if (!cond) throw std::runtime_error(message); }
static std::shared_ptr<ProofNode> witness(int move, int depth) {
    auto node = std::make_shared<ProofNode>();
    node->my_move=move; node->depth=depth;
    return node;
}
static void require_leaf(TSSResult out,int move) {
    require(out.status==TSS_WIN && out.depth==1 && out.best_move==move,"wrong terminal gain");
    require(out.path==std::vector<int>{move} && out.proof && out.proof->my_move==move &&
            out.proof->depth==1 && out.proof->responses.empty() && out.proof->aliases.empty(),
            "invalid rebuilt terminal witness");
}
int main() {
    constexpr int n=9;
    WinningContinuation c;
    int8_t grid[25][25]{};
    {
        auto wrong=witness(4*n+3,1);
        c.remember(grid,n,1,{TSS_WIN,wrong->my_move,1,{},false,wrong});
        require(c.resume(grid,n,1).status==TSS_NONE,"forged immediate win");
        for (int x=4;x<=7;++x) grid[4][x]=1;
        require(c.resume(grid,n,1).status==TSS_NONE,"bad depth-one witness was not cleared");
    }
    {
        // Six contiguous stones after playing in the gap is a Freestyle win.
        grid[4][2]=1;
        auto win=witness(4*n+3,1);
        c.remember(grid,n,1,{TSS_WIN,win->my_move,1,{},false,win});
        require_leaf(c.resume(grid,n,1),4*n+3);
        require(c.resume(grid,n,1).status==TSS_NONE,"winning root leaf was not cleared");
    }
    auto setup=[&]{
        for(int r=0;r<25;++r) for(int s=0;s<25;++s) grid[r][s]=0;
        grid[4][3]=1;grid[4][4]=1;grid[4][5]=1;
    };
    for (const bool swapped : {false,true}) {
        setup();
        const int branch=4*n+7, alternate=4*n+2, gain=4*n+6;
        auto root=witness(gain,3);
        root->responses.emplace_back(branch,witness(alternate,1));
        root->aliases.push_back({uint16_t(alternate),0});
        c.remember(grid,n,1,{TSS_WIN,gain,3,{},false,root});
        grid[4][6]=1;
        grid[4][swapped?2:7]=-1;
        require_leaf(c.resume(grid,n,1),swapped?branch:alternate);
        require(c.resume(grid,n,1).status==TSS_NONE,"winning child leaf was not cleared");
    }
    {
        // Mapped leaf is forged. The old shallow fallback may recover only
        // a different move that actually achieves five on the current board.
        setup();
        auto root=witness(4*n+6,3);
        root->responses.emplace_back(4*n+7,witness(0,1));
        c.remember(grid,n,1,{TSS_WIN,root->my_move,3,{},false,root});
        grid[4][6]=1;grid[4][7]=-1;
        require_leaf(c.resume(grid,n,1),4*n+2);
    }
    {
        // The opponent's single newly placed reply has already ended
        // the game, even though the stored hypothetical move forms five.
        setup();
        for(int x=1;x<=4;++x) grid[0][x]=-1;
        auto root=witness(4*n+6,3);
        root->responses.emplace_back(5,witness(4*n+7,1));
        c.remember(grid,n,1,{TSS_WIN,root->my_move,3,{},false,root});
        grid[4][6]=1; grid[0][5]=-1;
        require(c.resume(grid,n,1).status==TSS_NONE,"attempted a move in an already ended game");
    }
    std::cout<<"terminal continuation: forged root, direct/aliased mapped child, cleared certificate, alternative fallback, overline and terminal opponent all checked\n";
}
