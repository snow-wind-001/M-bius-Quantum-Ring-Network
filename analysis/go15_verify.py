"""Audit Go15 counts, independent bounded minimax labels, seed pairing and game outcomes."""
import json
import sys
import torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mqr.go import GoBoard
from experiments import go14_readability as go
from experiments import go13_algorithm as old
from experiments import go15_online,go15_tactical,go15_controls,go15_memory,go15_native_memory,go15_rehearsal,go15_holdout

OUT=ROOT/"analysis/results"


def load(name,seed):
    return json.loads((OUT/f"go15_{name}_{seed}.json").read_text())


def load_go14(seed):
    return json.loads((OUT/f"go14_prepared_seed{seed}.json").read_text())


def referee(board,point,color,remaining):
    """Independent ternary minimax. All children's horizons consume one real legal move."""
    if board.board[point]!=color:
        return 1
    chain,libs=board._group_and_liberties(board.board,point)
    if len(libs)>=3 or board.game_over:
        return -1
    if remaining==0:
        return 0
    candidates=set(libs)
    attacking=board.to_play!=color
    if not attacking:
        candidates.add(board.pass_action)
        neighbors={n for s in chain for n in board._neighbors(s) if board.board[n]==-color}
        for s in neighbors:
            stones,available=board._group_and_liberties(board.board,s)
            if len(available)==1:
                candidates.update(available)
    values=[]
    for move in candidates:
        if board.is_legal(move):
            next_board=board.copy()
            next_board.play(move)
            values.append(referee(next_board,point,color,remaining-1))
    return (max(values) if attacking else min(values)) if values else -1


def check_problem(row):
    p,col=row["target"],row["victim"]
    board=GoBoard.from_stones(10,black=[i for i,c in enumerate(row["prior"]) if c==1],
        white=[i for i,c in enumerate(row["prior"]) if c==-1],to_play=col)
    assert board.play(p).captures==0
    assert set(row["moves"])==board._group_and_liberties(board.board,p)[1]
    outcomes=[]
    shorter=[]
    for move in row["moves"]:
        nxt=board.copy()
        nxt.play(move)
        outcomes.append(referee(nxt,p,col,row["depth"]-1))
        shorter.append(referee(nxt,p,col,row["depth"]-2))
    assert sorted(outcomes)==[-1,1] and outcomes[row["label"]]==1
    assert sorted(shorter)!=[-1,1]


def run():
    go.check_lock()
    evidence={"seeds":list(go.SEEDS),"complete_games":0,"ordinary_verified":0,"counterfactual_pairs":0,
              "candidate_choices_reproduced":0,"protected_runs":0}
    for seed in go.SEEDS:
        online=load("online",seed)
        repeat=load("rehearsal",seed)
        assert online["source"]==old.sha(Path(go15_online.__file__))
        assert repeat["source"]==old.sha(Path(go15_rehearsal.__file__))
        assert len(set(online["anchor_indices"]))==16 and repeat["anchor_indices"]==online["anchor_indices"]
        diverse=load("diverse",seed)
        assert diverse["source"]==repeat["source"] and diverse["anchor_indices"]==online["anchor_indices"]
        assert diverse["unique_old_rows"]==256 and diverse["buffer_tensor_bytes"]==32256
        from mqr.studies import go_replay
        assert diverse["buffer_source"]==old.sha(Path(go_replay.__file__))
        for layout,info in online["layouts"].items():
            free,guard,mixed=(info["variants"][k] for k in ("free","adaptive","interleaved"))
            for row,n in ((free,64),(guard,64),(mixed,192)):
                assert len(row["steps"])==n and all(w["feedback"]==16 for w in row["steps"])
            assert (torch.tensor(guard["final_margins"],dtype=torch.float32) >= torch.tensor(guard["floors"],dtype=torch.float32)-1e-5).all()
            assert len(guard["floors"])==16 and min(guard["floors"])>0
            for v in ("adaptive","free"):
                replay=repeat["methods"][layout+"_"+v]
                assert len(replay["steps"])==64 and sum(w["feedback"] for w in replay["steps"])==1024+256
            assert repeat["methods"][layout+"_adaptive"]["violations"]==0
            for v in ("free","adaptive"):
                row=diverse["methods"][layout+"_"+v]
                assert len(row["steps"])==64 and row["replay_reads"]==256 and row["feedback"]==1024
                assert row["replay_tensor_bytes"]==32256
                assert v!="adaptive" or row["violations"]==0
            evidence["protected_runs"]+=3
        fresh=load("holdout",seed)
        assert fresh["source"]==old.sha(Path(go15_holdout.__file__))
        prior=load_go14(seed)
        seen={go15_holdout.board_key(row) for records in prior["data"].values() for row in records}
        for task_name,test_rows in fresh["rows"].items():
            assert len(test_rows)==512
            for a,b in zip(test_rows[::2],test_rows[1::2]):
                keys={go15_holdout.board_key(i) for i in (a,b)}
                assert not keys & seen and {a["label"],b["label"]}=={0,1}
                for i in (a,b):
                    assert bool(i["label"])==old.boards(i)[-1].is_legal(i["query"])
                seen.update(keys)
        for v in ("free","adaptive"):
            assert fresh["after"][v]["original"]==diverse["methods"]["spatial_"+v]["after"]
        tactical=load("tactical",seed)
        extra=load("controls",seed)
        assert tactical["source"]==[old.sha(Path(go15_tactical.__file__)),old.sha(Path(go15_tactical.task.__file__))]
        assert extra["source"]==old.sha(Path(go15_controls.__file__))
        for row in tactical["test"]+extra["challenge"]:
            check_problem(row)
        evidence["ordinary_verified"]+=len(tactical["test"])
        challenge=extra["challenge"]
        for a,b in zip(challenge[::2],challenge[1::2]):
            assert all(a[k]==b[k] for k in ("target","victim","moves")) and a["label"]!=b["label"]
            p=a["target"]
            assert all(x==y for i,(x,y) in enumerate(zip(a["prior"],b["prior"]))
                       if abs(i//10-p//10)+abs(i%10-p%10)<=2)
        evidence["counterfactual_pairs"]+=len(challenge)//2
        for model,split,rows in [(m,"ordinary",v["depths"]) for m,v in tactical["models"].items()]+[
                (name.split("_")[0],name.split("_")[1],v) for name,v in extra["results"].items()]:
            labels=[p["label"] for p in (tactical["test"] if split=="ordinary" else challenge)]
            for k,row in rows.items():
                choices=row["choices"]
                correct=[a==b for a,b in zip(choices,labels)]
                assert len(choices)==len(labels) and sum(correct)==row["correct"]
                base=[a==b for a,b in zip(rows["1"]["choices"],labels)]
                assert sum(a and not b for a,b in zip(correct,base))==row["wrong_to_right"]
                assert sum(b and not a for a,b in zip(correct,base))==row["right_to_wrong"]
                if split=="challenge":
                    assert sum(a and b for a,b in zip(correct[::2],correct[1::2]))==row["pairs_both"]
                if model=="shared" and split=="ordinary":
                    assert choices==tactical["models"]["shared"]["depths"][k]["choices"]
                    evidence["candidate_choices_reproduced"]+=len(choices)//2
        games=load("games",seed)["games"]
        assert len(games)==48
        for a,b in zip(games[::2],games[1::2]):
            assert (a["depth"],b["depth"])==(1,8) and a["opening"]==b["opening"] and a["index"]==b["index"]
        for g in games:
            board=GoBoard(10)
            assert g["moves"][:len(g["opening"])]==g["opening"]
            decisions={d[0]:d for d in g["queries"]}
            for ply,move in enumerate(g["moves"]):
                if ply in decisions:
                    _,target,a,b,fallback,chosen=decisions[ply]
                    assert board.to_play==g["student_color"] and board.board[target]==-board.to_play
                    assert set((a,b))==board._group_and_liberties(board.board,target)[1]
                    assert all(board.is_legal(i) for i in (a,b,fallback)) and chosen in (a,b) and chosen==move
                board.play(move)
            assert board.game_over and board.consecutive_passes==2
            assert int(board.winner()==g["student_color"])==g["win"] and board.score()["margin_black"]*g["student_color"]==g["margin"]
            evidence["complete_games"]+=1
        memory=load("memory",seed)
        native=load("native_memory",seed)
        assert memory["source"]==old.sha(Path(go15_memory.__file__)) and native["source"]==old.sha(Path(go15_native_memory.__file__))
        for row in native["rows"]:
            assert row["state_bytes"]==row["rings"]*(row["slots"]*16*row["bits"]//8+(4 if row["bits"]==8 else 0))
        for row in memory["rows"]:
            if row["kind"].startswith("fifo_"):
                cap=int(row["kind"].split("_")[1])
                assert row["accuracy"]==(1. if cap>row["delay"] else .5)
    checks=json.loads((OUT/"go15_checks.json").read_text())
    assert all(c["exit"]==0 for c in checks)
    evidence.update(check_commands=len(checks),fresh_rule_boards=5*2*512,verified=True)
    go.prior.save_json(evidence,OUT/"go15_audit.json")
    print(evidence)


if __name__=="__main__":
    run()
