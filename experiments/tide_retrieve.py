"""Frozen E12 question retrieval. No game, curriculum, answer file, or codeword lexicon."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from experiments.bridge_minicpm import ROOT, RESULTS, last_live, sha256
from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.relay_language import PREFIX, SUFFIX, encode
from mqr.studies.relay_language import lexemes, unit

CACHE = ROOT/'.external/tide_questions.npz'
REPORT = RESULTS/'tide_retrieve.json'
PROTOCOL = ROOT/'analysis/tide_retrieve.md'
SEED = 12457
OPTIONS = 'ABCD'
PROMPT = ('Read the request, then select the question that asks about exactly the rules in effect. '
          'Choose the matching question, without deciding if the game passes. '
          'Reply with one letter only, A, B, C or D.')


def selective(support: list[str]) -> list[tuple[str, ...]]:
    """Keep only terms occurring in fewer than half of the support documents."""
    rows = [set(lexemes(text)) for text in support]
    df = Counter(w for row in rows for w in row)
    kept = [tuple(sorted(w for w in row if 2*df[w] < len(support))) for row in rows]
    if not all(kept):
        raise ValueError('No selective term in at least one support item')
    return kept


def panels(terms: list[tuple[str, ...]]) -> tuple:
    """Evaluator generates paired texts from observed support terms. No hand-coded vocabulary."""
    rng = np.random.default_rng(SEED)
    vocabulary = sorted({w for row in terms for w in row})
    table = {row:i for i, row in enumerate(terms)}
    if len(table) != len(terms) or set(table) != set(combinations(vocabulary, 3)):
        raise ValueError('Support does not enumerate triples')
    long, hard, keys = [], [], []
    for row in terms:
        a, b, c = (w.title() for w in rng.permutation(row))
        long.append(f'The tournament secretary has sent a game for review under {a}. '
                    f'A note from the referee asks us to consider {b} as well. '
                    f'Before filing a decision we must also take {c} into account. '
                    'Would you approve the play on that basis?')
    for group in combinations(vocabulary, 4):
        order = rng.permutation(group).tolist()
        for excluded in order:
            statements = [f'Leave {w.title()} off the checklist.' if w == excluded
                          else f'Keep {w.title()} on the checklist.' for w in order]
            hard.append('A referee is checking a game. Four possible rules have been mentioned. '
                        +' '.join(statements)+' After reviewing the moves against the active rules, '
                        'would you grant a pass?')
            keys.append(table[tuple(w for w in group if w != excluded)])
    if any(len({tuple(sorted(lexemes(x))) for x in hard[i:i+4]}) != 1
           for i in range(0, len(hard), 4)):
        raise ValueError('The four interventions must have identical word counts')
    return long, hard, np.asarray(keys), rng


def grouped(scores: np.ndarray) -> np.ndarray:
    """Pool the best score for each of the given T/P support associations."""
    if scores.ndim != 2 or not scores.shape[1] or scores.shape[1] % 2:
        raise ValueError('Expected two matched blocks of support scores')
    return scores.reshape(len(scores), 2, -1).max(1)


def lexical(terms: list[tuple[str, ...]], queries: list[str]) -> np.ndarray:
    """Exact overlap control. Count selected support words found in each raw text."""
    observed = [set(lexemes(q)) for q in queries]
    return grouped(np.asarray([[len(row.intersection(t)) for t in terms] for row in observed]))


@torch.inference_mode()
def word_features(model, tokenizer, terms: list[str]) -> dict:
    """One frozen embedding per generic lowercase word using the E11 pooling convention."""
    ids = [tokenizer.encode(' '+word, add_special_tokens=False) for word in terms]
    vocab = sorted({idx for row in ids for idx in row})
    weights = model.model.embed_tokens.weight[vocab].cpu().numpy().astype(float)
    lookup = dict(zip(vocab, weights))
    return {w:unit(np.mean([lookup[i] for i in row], axis=0)) for w,row in zip(terms, ids)}


def maxsim(terms: list[tuple[str, ...]], queries: list[str], vectors: dict) -> np.ndarray:
    """Mean of support-to-query maximum word cosines. Every query word is eligible."""
    vocabulary = sorted(vectors)
    index = {w:i for i,w in enumerate(vocabulary)}
    scored = np.stack([vectors[w] for w in vocabulary])
    support = sorted({w for row in terms for w in row})
    by_word = {w:j for j,w in enumerate(support)}
    cos = scored[[index[w] for w in support]] @ scored.T
    weights = np.zeros((len(terms), len(support)))
    for i, row in enumerate(terms):
        weights[i, [by_word[w] for w in row]] = 1/len(row)
    best = np.stack([cos[:, [index[w] for w in lexemes(q)]].max(1) for q in queries])
    return grouped(np.round(best @ weights.T, 12))


def candidates(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stable nearest four, with one independently shuffled option order per matched group."""
    if len(scores) % 4 or scores.shape[1] < 4:
        raise ValueError('Need complete groups of four and at least four choices')
    choices = np.argsort(-scores, axis=1, kind='stable')[:, :4]
    for start in range(0, len(scores), 4):
        if not np.array_equal(choices[start:start+4], np.tile(choices[start], (4,1))):
            raise ValueError('Unexpected dependence of MaxSim on word order')
        choices[start:start+4] = rng.permutation(choices[start])
    return choices


@torch.inference_mode()
def rerank(model, tokenizer, texts: list[str], support: list[str], choices: np.ndarray) -> dict:
    """Single frozen forward pass per question with four original candidate texts."""
    chats = []
    for request, options in zip(texts, choices, strict=True):
        items = '\n'.join(f'{letter}. {support[k]}' for letter,k in zip(OPTIONS, options, strict=True))
        content = PROMPT+'\n\nRequest\n'+request+'\n\nQuestions\n'+items
        chats.append(tokenizer.apply_chat_template([{'role':'user','content':content}], tokenize=False,
                     add_generation_prompt=True, enable_thinking=False))
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in OPTIONS]
    if (any(len(item) != 1 for item in ids) or
            any(tokenizer.encode(chats[0]+c) != tokenizer.encode(chats[0])+idx
                for c,idx in zip(OPTIONS, ids))):
        raise ValueError('Unexpected option boundary')
    ids = [v[0] for v in ids]
    logits, winners = [], []
    for first in range(0, len(chats), 12):
        batch = tokenizer(chats[first:first+12], add_special_tokens=False, padding=True,
                          return_tensors='pt').to('cuda')
        mask = batch['attention_mask']
        batch['position_ids'] = (mask.long().cumsum(1)-1).masked_fill(mask == 0, 0)
        states = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state
        head = model.lm_head(last_live(states, mask))
        if not torch.isfinite(head).all():
            raise ArithmeticError('Nonfinite option score')
        logits.extend(head[:, ids].tolist())
        winners.extend(head.argmax(1).tolist())
    forced = np.asarray(logits).argmax(1)
    matched = choices[np.arange(len(choices)), forced]
    full = np.where(np.asarray(winners) == np.asarray(ids)[forced], matched, -1)
    return dict(token_ids=ids, logits=logits, winners=winners, forced=matched.tolist(),
                full=full.tolist(), prompt=PROMPT, choices=choices.tolist())


def metric(pred: np.ndarray, truth: np.ndarray, matched: bool = False) -> dict:
    """Score after choices are final. A missing free-vocabulary answer counts as a miss."""
    if pred.shape != truth.shape or pred.ndim != 1 or (matched and len(pred) % 4):
        raise ValueError('Unexpected answer or group size')
    success = pred == truth
    out = dict(n=len(truth), hits=int(success.sum()), missing=int((pred < 0).sum()),
               predicted=pred.tolist())
    if matched:
        groups = pred.reshape(-1, 4)
        out.update(groups=len(groups), all_four=int(success.reshape(-1, 4).all(1).sum()),
                   distinct_histogram=np.bincount([len(set(g)-{-1}) for g in groups], minlength=5).tolist(),
                   correct_per_group=np.bincount(success.reshape(-1, 4).sum(1), minlength=5).tolist(),
                   per_position=success.reshape(-1, 4).sum(0).tolist())
    return out


def grade(scores: np.ndarray, target: np.ndarray, matched: bool) -> dict:
    best = scores.argmax(1)
    ties = (scores == scores.max(1, keepdims=True)).sum(1)
    return dict(**metric(best, target, matched), tied=int((ties > 1).sum()),
                strict=int(((ties == 1) & (best == target)).sum()))


def main() -> None:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    with np.load(CACHE, allow_pickle=False) as data:
        texts = [s[len(PREFIX):-len(SUFFIX)] for s in data['text']]
        cue = data['cue']
    n = len(texts)//4
    support = texts[:2*n]
    terms = selective(support)
    if terms[:n] != terms[n:]:
        raise ValueError('Support word frequency rule did not isolate common terms')
    long, hard, gold, rng = panels(terms[:n])
    test = dict(H=texts[2*n:3*n], U=texts[3*n:], V=long, X=hard)
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    vocabulary = sorted({w for s in texts+long+hard for w in lexemes(s)})
    vectors = word_features(model, tokenizer, vocabulary)
    fresh = encode(model, tokenizer, [PREFIX+x+SUFFIX for x in long+hard], 'cuda')['cue']
    hidden = dict(H=cue[2*n:3*n], U=cue[3*n:], V=fresh[:n], X=fresh[n:])
    scores = {}
    for name, query in test.items():
        scores[name] = dict(cue=grouped(hidden[name] @ cue[:2*n].T), overlap=lexical(terms, query),
                            maxsim=maxsim(terms, query, vectors))
    shortlist = candidates(scores['X']['maxsim'], rng)
    reranked = rerank(model, tokenizer, hard, support[:n], shortlist)
    stats = {}
    for name, method in scores.items():
        answers = gold if name == 'X' else np.arange(n)
        stats[name] = {method_name:grade(x, answers, name == 'X') for method_name,x in method.items()}
    for kind in ('forced', 'full'):
        stats['X']['rerank_'+kind] = metric(np.asarray(reranked[kind]), gold, True)
    files = [Path(__file__).resolve(), CACHE, ROOT/'experiments/relay_language.py',
             ROOT/'mqr/studies/relay_language.py', ROOT/'experiments/bridge_qwen.py']
    plan = PROTOCOL.read_text().split('\n## 实测')[0].rstrip()
    import hashlib
    output = dict(seed=SEED, source={str(p.relative_to(ROOT)):sha256(p) for p in files},
                  plan=hashlib.sha256(plan.encode()).hexdigest(), model=sha256(DEFAULT_MODEL/'model.safetensors'),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, support=len(support), terms=terms[:n],
                  text=dict(V=long, X=hard), target=gold.tolist(), rerank=reranked, stats=stats,
                  shortlist_hits=int((shortlist == gold[:, None]).any(1).sum()))
    REPORT.write_text(json.dumps(output, separators=(',', ':'), allow_nan=False)+'\n')
    for name, models in stats.items():
        print(name,{m:(row['hits'],row.get('all_four'),row.get('strict')) for m,row in models.items()})


if __name__ == '__main__':
    main()
