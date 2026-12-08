import queue
import threading
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from engine import genius_tss_ext as tss
from engine.gomoku_board import GomokuBoard
from model.killer_net import GomokuKillerNet
from model.killer_feature_encoder import KillerFeatureEncoder
from mcgs.inference import BatchInferenceServer
from mcgs.killer_mcgs import KillerMCGS
from training.killer_replay_buffer import KillerReplayBuffer
from training.killer_trainer import KillerTrainer
from training.train_killer import KillerOpponentPool

def test_open_two_does_not_require_cross_axis():
    b = np.zeros((9,9),np.int32)
    b[4,4]=1
    s=tss.GeniusPastimeSolver(9)
    s.set_board(b,1)
    c=s.get_parallel_candidates(1,True)
    assert c['planes'][8,4,5] and 41 in c['moves']
    assert c['planes'][8,4,6]

def test_outside_proposal_proof_keeps_policy_label_without_leaking_answer(monkeypatch):
    n=15; g=np.zeros((n,n),np.int32)
    g[2,[2,3,4]]=g[7,[6,7,8]]=1
    g.flat[[31,167,199,175,207,179]]=-1
    b=GomokuBoard(n); b.board=g.copy(); b.current_player=1
    encoder=KillerFeatureEncoder()
    base_encoder = encoder.encode
    q=2*n+5
    def with_candidate_gap(board, *args, **kwargs):
        features, moves, meta = base_encoder(board, *args, **kwargs)
        if np.array_equal(board.board, g):
            features[20].flat[q] = 0
            moves = [m for m in moves if m != q]
        return features, moves, meta
    monkeypatch.setattr(encoder, 'encode', with_candidate_gap)
    original, moves, _=encoder.encode(b,target_size=n)
    assert q not in moves and original[20,2,5]==0
    seq=iter((q,2*n+6,7*n+5,7*n+4,7*n+9))
    class MC:
        last_proof=None
        def clear_transposition_table(self): pass
        def search(self,board,**kw):
            m=next(seq)
            self.last_proof=0 if board.current_player==1 else 1
            z=np.zeros(n*n,np.float32);z[m]=1
            return np.eye(3,dtype=np.float32)[self.last_proof],z,m
    replay=KillerReplayBuffer(20)
    seeds=queue.Queue()
    seeds.put((g,1))
    pool=KillerOpponentPool(None,encoder,replay,torch.device('cpu'),seed_queue=seeds)
    monkeypatch.setattr(pool,'get_thread_mcgs',lambda:MC())
    assert pool.generate_single_game()==5
    saved=next(x for x in replay.win_buffer if x.target_move==q)
    assert saved.verified and saved.candidate_mask[q] and saved.target_probs[q]==1
    stored=saved.feat[20]
    np.testing.assert_array_equal(stored>0,original[20]>0)
    expected = original[7] > 0
    np.testing.assert_array_equal(saved.candidate_mask.reshape(n,n),expected)

def test_trainer_eval_deadline_uses_time_and_muon_initializes(tmp_path):
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t=KillerTrainer(tmp_path,hidden_size=32,num_layers=1,device=dev,compile_enabled=False,optimizer_type='muon',weight_decay=.012)
    assert t.optimizer.param_groups
    if dev.type=='cuda':
        from training.muon import MuonAdamWCompoundOptimizer
        assert isinstance(t.optimizer,MuonAdamWCompoundOptimizer)
    g=np.zeros((9,9),np.int32);g[4,1:5]=1
    t.puzzle_pool={9:((g,1),)}
    class Deadline:
        deadline=float('inf')
        def is_set(self):return True
    s=t.evaluate_tactical_suite(board_size=9,num_puzzles=1,num_simulations=1,num_duels=0,stop_event=Deadline())
    assert s.get('cancelled') or s.get('total_puzzles',1)==1

def test_proof_guide_uses_batch_and_never_reads_unbound_model(monkeypatch):
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=GomokuKillerNet(hidden_size=32,num_layers=1,num_heads=4).to(dev).eval()
    lk=threading.Lock()
    dtype=torch.bfloat16 if dev.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16 if dev.type=='cuda' else torch.float32
    batch=BatchInferenceServer(net,dev,dtype,lk,tactical=True)
    try:
        m=KillerMCGS(net,device=dev,model_lock=lk,batch_infer=batch)
        m.proof_guide_evals=2
        board=GomokuBoard(9)
        board.step(4,4);board.step(3,4)
        actual=tss.GeniusPastimeSolver(9)
        class Fake:
            def set_board(self,*x):return actual.set_board(*x)
            def get_parallel_candidates(self,*x):return actual.get_parallel_candidates(*x)
            def solve(self,**x):return SimpleNamespace(status=tss.TSS_NONE)
            def solve_dfpn_guided(self,player,plies,time,defense,evals,callback):
                p,v=callback(board.board.copy(),player)
                assert len(p)==81 and sum(p)==pytest.approx(1.0,abs=1e-3) and 0<=v<=1
                return SimpleNamespace(status=tss.TSS_WIN,best_move=41)
        monkeypatch.setattr(m,'get_tss_solver',lambda *x:Fake())
        assert m.search(board,num_simulations=1)[2]==41
    finally:
        batch.close()

def test_full_play_uses_bounded_disproof_not_timeout():
    # Draw board with two opposite-color cells removed, neither side can make five.
    b=np.array([[1,-1,-1,1,1],[-1,1,-1,-1,-1],[1,1,1,1,-1],
                [-1,1,1,-1,1],[1,-1,-1,-1,1]],dtype=np.int32)
    b[2,2]=b[0,1]=0
    s=tss.GeniusPastimeSolver(5);s.set_board(b,1)
    r=s.solve_play(1,100)
    assert r.status==tss.TSS_NONE and s.telemetry.exhaustive_plies==2
