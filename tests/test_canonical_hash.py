import numpy as np
from engine import gomoku_board as boards

def legacy(b):
    n=b.size
    h=[0]*8
    for r in range(n):
        for c in range(n):
            p=int(b.board[r,c])
            if p:
                rr,cc=n-1-r,n-1-c
                t=boards._ZOBRIST_BLACK if p==1 else boards._ZOBRIST_WHITE
                for k,(i,j) in enumerate(zip((r,c,rr,cc,r,c,rr,cc),(c,rr,cc,r,cc,r,c,rr))):
                    h[k] ^= int(t[i,j])
    if b.current_player==-1:
        h=[k^int(boards._ZOBRIST_TURN) for k in h]
    return (n<<56)|(min(h)&0x00FFFFFFFFFFFFFF)

def test_canonical_legacy_identity_over_games_symmetries_and_edits():
    rng=np.random.default_rng(137)
    for n in (5,7,9,15,19,25):
        for rule in ("freestyle","standard","renju"):
            b=boards.GomokuBoard(n,rule=rule)
            for i in range(min(n*n,30)):
                expected=legacy(b)
                assert b.get_canonical_hash()==expected
                clone=b.copy()
                for k in range(4):
                    d=np.rot90(b.board,k)
                    for g in (d,d[:,::-1]):
                        clone.board=g
                        assert clone.get_canonical_hash()==expected
                clone.board=b.board.astype(np.float64)+.25
                assert clone.get_canonical_hash()==legacy(clone)
                clone.board=b.board.copy()
                clone.board.flat[i]=1
                clone.current_player=-clone.current_player
                assert clone.get_canonical_hash()==legacy(clone)
                legal=b.get_legal_moves()
                if not legal: break
                assert b.step(*legal[int(rng.integers(len(legal)))])
                if i%7==0:
                    b.undo()
                    assert b.get_canonical_hash()==expected
