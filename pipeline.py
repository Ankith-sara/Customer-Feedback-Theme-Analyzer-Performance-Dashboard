"""
FeedbackLens — Customer Feedback Theme Analyzer
Fixed & improved pipeline: NMF · LDA · K-Means · Coherence · Sentiment · Benchmark
Usage:
    python pipeline.py
    python pipeline.py --reviews 600 --topics 6
    python pipeline.py --model NMF
    python pipeline.py --no-lda
"""

import argparse, json, math, random, re, time, os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np

# ─── CLI ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="FeedbackLens NLP Pipeline")
    p.add_argument("--reviews", type=int, default=400)
    p.add_argument("--topics",  type=int, default=8)
    p.add_argument("--model",   type=str, default=None, choices=["NMF","LDA","K-Means"])
    p.add_argument("--no-lda",  action="store_true")
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--out",     type=str, default="data/results.json")
    return p.parse_args()

# ─── STOPWORDS ───────────────────────────────────────────────────────────────
STOPWORDS = set("""i me my myself we our ours ourselves you your yours yourself
yourselves he him his himself she her hers herself it its itself they them their
theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or because as
until while of at by for with about against between into through during before after
above below to from up down in out on off over under again further then once here
there when where why how all both each few more most other some such no nor not only
own same so than too very s t can will just don should now d ll m o re ve y ain aren
couldn didn doesn hadn hasn haven isn mightn mustn needn shan shouldn wasn weren won
wouldn also really got get like product one good great would use used using make made
item items ordered order received receive buy bought purchase""".split())

# ─── SYNTHETIC DATA ───────────────────────────────────────────────────────────
TEMPLATES: Dict[str, List[str]] = {
    "delivery": [
        "The package arrived {speed} and the delivery was {quality}. {extra}",
        "Shipping took {time} which was {assessment}. {extra}",
        "The delivery experience was {quality}. Package arrived {speed}. {extra}",
        "I waited {time} for my order. The courier was {courier_quality}. {extra}",
    ],
    "battery": [
        "Battery life is {battery_adj}. It lasts {battery_time} on a single charge. {extra}",
        "The battery performance is {battery_adj}. {battery_time} of usage before recharging. {extra}",
        "I am {sentiment_word} with the battery. It {battery_behavior}. {extra}",
        "Battery drains {drain_speed}. {extra} Overall {battery_adj} battery.",
    ],
    "quality": [
        "Build quality is {quality_adj}. The materials feel {material_feel}. {extra}",
        "Product quality is {quality_adj}. {extra} Very {quality_adj2} construction.",
        "The craftsmanship is {quality_adj}. Materials are {material_feel}. {extra}",
        "Quality exceeded my expectations. {extra} Feels {material_feel} and durable.",
    ],
    "customer_service": [
        "Customer support was {cs_quality}. The agent was {agent_adj}. {extra}",
        "Had an issue and the support team was {cs_quality}. {extra}",
        "The customer service team {cs_action}. {extra} Overall {cs_quality} experience.",
        "Reached out to support and they were {agent_adj}. Issue was {resolution}. {extra}",
    ],
    "price": [
        "Price is {price_adj} for the quality you get. {extra}",
        "At this price point, the value is {value_adj}. {extra}",
        "Found it {price_adj} compared to similar products. {extra}",
        "The cost is {price_adj}. {extra} Worth every penny? {worth}.",
    ],
    "ui_ux": [
        "The app interface is {ui_adj}. Navigation is {nav_adj}. {extra}",
        "User experience is {ui_adj}. The {ui_feature} works {perf_adj}. {extra}",
        "Setup was {setup_adj} and the UI is {ui_adj}. {extra}",
        "The interface {ui_behavior}. Very {ui_adj} to use. {extra}",
    ],
    "performance": [
        "Performance is {perf_adj}. The device handles {task} {task_quality}. {extra}",
        "Speed is {perf_adj}. {extra} Runs {task} without any issues.",
        "The {component} performs {perf_adj}. {task} runs smoothly. {extra}",
        "Processing speed is {perf_adj}. Multitasking is {multi_adj}. {extra}",
    ],
    "packaging": [
        "Packaging was {pack_adj}. Everything arrived {pack_state}. {extra}",
        "The box and packaging felt {pack_adj}. {extra} Product was {pack_state}.",
        "Loved the {pack_adj} packaging. {extra} Very eco-friendly approach.",
        "Packaging could be {pack_improvement}. {extra} But product was fine.",
    ],
}

FILLERS = {
    "speed":["quickly","on time","late","very fast","ahead of schedule","a day early","two days late"],
    "quality":["excellent","poor","acceptable","outstanding","disappointing","great","terrible"],
    "time":["3 days","a week","2 weeks","overnight","5 business days","10 days"],
    "assessment":["acceptable","too long","impressive","disappointing","reasonable","frustrating"],
    "courier_quality":["professional","rude","helpful","careless","efficient","unreliable"],
    "extra":["Would definitely recommend.","Will not buy again.","Exceeded expectations.",
             "Average experience overall.","Great value for money.","Not worth the price.",
             "Will order again.","Disappointed overall.","Highly satisfied.",
             "Mixed feelings about this.","Five stars from me.","One star warning to others."],
    "battery_adj":["impressive","terrible","decent","outstanding","poor","average","exceptional"],
    "battery_time":["8 hours","2 hours","all day","12 hours","just 3 hours","over 24 hours"],
    "sentiment_word":["impressed","disappointed","satisfied","frustrated","happy"],
    "battery_behavior":["lasts all day","dies within hours","charges quickly","drains overnight"],
    "drain_speed":["too fast","slowly","normally","at an alarming rate","impressively slow"],
    "quality_adj":["excellent","poor","premium","cheap-feeling","solid","flimsy","outstanding"],
    "quality_adj2":["sturdy","flimsy","premium","budget","solid","weak"],
    "material_feel":["premium","cheap","solid","flimsy","luxurious","plasticky","high-end"],
    "cs_quality":["exceptional","terrible","helpful","unhelpful","responsive","slow","excellent"],
    "agent_adj":["knowledgeable","rude","patient","dismissive","helpful","clueless"],
    "cs_action":["resolved my issue quickly","kept me waiting","went above and beyond","provided no help"],
    "resolution":["resolved quickly","still pending","fully handled","ignored"],
    "price_adj":["reasonable","expensive","affordable","overpriced","great value","steep","fair"],
    "value_adj":["excellent","poor","outstanding","disappointing","good","terrible"],
    "worth":["Absolutely","Not really","Depends","Yes definitely","No way"],
    "ui_adj":["intuitive","confusing","clean","cluttered","beautiful","ugly","modern"],
    "nav_adj":["smooth","frustrating","easy","complicated","seamless","janky"],
    "ui_feature":["menu","search bar","checkout flow","settings page","dashboard"],
    "perf_adj":["blazing fast","sluggish","smooth","laggy","responsive","snappy","slow"],
    "setup_adj":["easy","complicated","straightforward","confusing","quick","tedious"],
    "ui_behavior":["feels modern","looks dated","works perfectly","crashes sometimes","is intuitive"],
    "task":["multitasking","video editing","gaming","web browsing","photo editing"],
    "task_quality":["effortlessly","poorly","smoothly","with occasional lag","without issues"],
    "component":["processor","GPU","RAM","storage","display"],
    "multi_adj":["seamless","laggy","smooth","choppy","responsive"],
    "pack_adj":["premium","minimal","eco-friendly","excessive","elegant","flimsy"],
    "pack_state":["intact","damaged","perfectly protected","slightly dented","pristine"],
    "pack_improvement":["better","more minimal","more protective","eco-friendlier"],
}

# FIX 1: use full topic key (was topic[:4] before — "customer_service" → "cust" fell through)
SENTIMENT_MAPS: Dict[str, Dict[str, float]] = {
    "delivery":{"quickly":0.7,"late":-0.6,"on time":0.4,"very fast":0.8,"ahead of schedule":0.9,"a day early":0.7,"two days late":-0.8},
    "battery":{"impressive":0.8,"terrible":-0.9,"decent":0.3,"outstanding":0.9,"poor":-0.7,"average":0.0,"exceptional":0.95},
    "quality":{"excellent":0.85,"poor":-0.8,"premium":0.8,"cheap-feeling":-0.7,"solid":0.6,"flimsy":-0.8,"outstanding":0.9},
    "customer_service":{"exceptional":0.9,"terrible":-0.9,"helpful":0.7,"unhelpful":-0.7,"responsive":0.6,"slow":-0.4,"excellent":0.85},
    "price":{"reasonable":0.5,"expensive":-0.5,"affordable":0.7,"overpriced":-0.8,"great value":0.85,"steep":-0.4,"fair":0.4},
    "ui_ux":{"intuitive":0.8,"confusing":-0.7,"clean":0.6,"cluttered":-0.6,"beautiful":0.85,"ugly":-0.8,"modern":0.5},
    "performance":{"blazing fast":0.95,"sluggish":-0.8,"smooth":0.7,"laggy":-0.7,"responsive":0.7,"snappy":0.8,"slow":-0.6},
    "packaging":{"premium":0.7,"minimal":0.3,"eco-friendly":0.6,"excessive":-0.3,"elegant":0.75,"flimsy":-0.6},
}

def generate_review(topic: str, idx: int, rng: random.Random) -> dict:
    text = rng.choice(TEMPLATES[topic])
    for k, vals in FILLERS.items():
        ph = "{" + k + "}"
        if ph in text:
            text = text.replace(ph, rng.choice(vals))
    smap = SENTIMENT_MAPS[topic]
    matched = [s for phrase, s in smap.items() if phrase in text.lower()]
    sentiment = float(np.mean(matched)) if matched else rng.uniform(-0.3, 0.7)
    sentiment = float(np.clip(sentiment + rng.uniform(-0.15, 0.15), -1.0, 1.0))
    return {
        "id": idx, "topic_true": topic, "text": text.strip(),
        "sentiment": round(sentiment, 3),
        "star_rating": int(np.clip(round(3 + sentiment * 2), 1, 5)),
        "date": f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
        "helpful_votes": rng.randint(0, 50),
    }

def generate_dataset(n: int = 400, seed: int = 42) -> List[dict]:
    rng = random.Random(seed)
    topics = list(TEMPLATES.keys())
    reviews, idx = [], 0
    for topic in topics:
        for _ in range(n // len(topics)):
            reviews.append(generate_review(topic, idx, rng))
            idx += 1
    rng.shuffle(reviews)
    for i, r in enumerate(reviews): r["id"] = i
    return reviews

# ─── PREPROCESSING ────────────────────────────────────────────────────────────
def preprocess(text: str) -> List[str]:
    return [t for t in re.sub(r"[^a-z\s]", " ", text.lower()).split()
            if t not in STOPWORDS and len(t) > 2]

def build_vocab(docs: List[List[str]], min_df: int = 2, max_df_ratio: float = 0.8
                ) -> Tuple[List[str], Dict[str, int]]:
    n = len(docs)
    df = Counter()
    for doc in docs: df.update(set(doc))
    vocab = [w for w, c in df.items() if min_df <= c <= n * max_df_ratio]
    return vocab, {w: i for i, w in enumerate(vocab)}

def docs_to_bow(docs: List[List[str]], word2id: Dict[str, int]) -> np.ndarray:
    mat = np.zeros((len(docs), len(word2id)), dtype=np.float64)
    for d, doc in enumerate(docs):
        for w in doc:
            if w in word2id: mat[d, word2id[w]] += 1.0
    return mat

def tfidf_transform(bow: np.ndarray) -> np.ndarray:
    """TF-IDF then L2-normalise rows (makes euclidean ≈ cosine distance)."""
    tf  = bow / (bow.sum(axis=1, keepdims=True) + 1e-8)
    idf = np.log((bow.shape[0] + 1.0) / ((bow > 0).sum(axis=0).astype(float) + 1.0)) + 1.0
    X   = tf * idf
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1.0, norms)

# ─── COHERENCE (UMass) — single consistent implementation ────────────────────
def coherence_umass(top_words_per_topic: List[List[str]],
                    docs_tokens: List[List[str]], top_n: int = 10) -> float:
    """
    UMass coherence (Mimno et al. 2011). Score ≤ 0; higher (closer to 0) is better.
    FIX: same docs_tokens used for every model — no centroid-as-distribution abuse.
    """
    wd: Dict[str, set] = defaultdict(set)
    for d, doc in enumerate(docs_tokens):
        for w in set(doc): wd[w].add(d)
    scores = []
    for tw in top_words_per_topic:
        tw = tw[:top_n]
        s, pairs = 0.0, 0
        for i in range(1, len(tw)):
            for j in range(i):
                D_wi  = len(wd[tw[i]])
                D_wij = len(wd[tw[i]] & wd[tw[j]])
                if D_wi == 0: continue
                s += math.log((D_wij + 1) / D_wi)
                pairs += 1
        if pairs > 0: scores.append(s / pairs)
    return float(np.mean(scores)) if scores else 0.0

def top_words(matrix: np.ndarray, vocab: List[str], n: int = 12) -> List[List[str]]:
    return [[vocab[i] for i in row.argsort()[-n:][::-1]] for row in matrix]

# ─── NMF ─────────────────────────────────────────────────────────────────────
def nmf_fit(X: np.ndarray, n_topics: int, max_iter: int = 300,
            tol: float = 1e-5, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multiplicative-update NMF.
    FIX: L1-normalise H rows each iteration to prevent scale explosion.
    """
    rng = np.random.default_rng(seed)
    scale = np.sqrt(X.mean() / n_topics)
    W = rng.uniform(0, 2*scale, (X.shape[0], n_topics))
    H = rng.uniform(0, 2*scale, (n_topics, X.shape[1]))
    eps = 1e-10
    prev_err = float("inf")
    for _ in range(max_iter):
        # H update
        H = H * ((W.T @ X) / (W.T @ W @ H + eps))
        H = np.maximum(H, eps)
        # W update
        W = W * ((X @ H.T) / (W @ (H @ H.T) + eps))
        W = np.maximum(W, eps)
        # FIX: normalise H rows; absorb scale into W
        rs = H.sum(axis=1, keepdims=True)
        H  = H / np.where(rs == 0, 1.0, rs)
        W  = W * rs.T
        err = np.linalg.norm(X - W @ H, "fro")
        if abs(prev_err - err) < tol: break
        prev_err = err
    return W, H

# ─── LDA (Collapsed Gibbs) ───────────────────────────────────────────────────
def lda_fit(docs_ids: List[List[int]], V: int, n_topics: int,
            n_iter: int = 80, alpha: float = 0.1, beta: float = 0.01,
            seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    FIX: operates on docs_ids aligned with reviews list (no filtered subset mismatch).
    """
    rng = np.random.default_rng(seed)
    n_docs = len(docs_ids)
    dt  = np.zeros((n_docs, n_topics), dtype=np.int32)
    tw  = np.zeros((n_topics, V),      dtype=np.int32)
    tc  = np.zeros(n_topics,           dtype=np.int32)
    Z   = [rng.integers(0, n_topics, len(d)).tolist() for d in docs_ids]
    for d, (doc, zd) in enumerate(zip(docs_ids, Z)):
        for w, t in zip(doc, zd):
            dt[d,t]+=1; tw[t,w]+=1; tc[t]+=1
    Vb = V * beta
    for _ in range(n_iter):
        for d, doc in enumerate(docs_ids):
            for i, w in enumerate(doc):
                t = Z[d][i]
                dt[d,t]-=1; tw[t,w]-=1; tc[t]-=1
                p = (dt[d]+alpha) * (tw[:,w]+beta) / (tc+Vb)
                p = np.maximum(p, 0.0); s = p.sum()
                t = int(rng.integers(n_topics)) if s<=0 else int(rng.choice(n_topics, p=p/s))
                Z[d][i]=t; dt[d,t]+=1; tw[t,w]+=1; tc[t]+=1
    theta = (dt+alpha).astype(float); theta/=theta.sum(axis=1,keepdims=True)
    phi   = (tw+beta).astype(float);  phi  /=phi.sum(axis=1,keepdims=True)
    return theta, phi

# ─── K-MEANS ─────────────────────────────────────────────────────────────────
def kmeans_fit(X: np.ndarray, k: int, max_iter: int = 150,
               seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """K-Means++ init for better convergence."""
    rng = np.random.default_rng(seed)
    n = len(X)
    C = [X[int(rng.integers(n))].copy()]
    for _ in range(1, k):
        d2 = np.array([min(float(np.dot(x-c,x-c)) for c in C) for x in X])
        C.append(X[int(rng.choice(n, p=d2/(d2.sum()+1e-10)))].copy())
    C = np.array(C)
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        dists = ((X[:,None,:] - C[None,:,:])**2).sum(axis=2)
        nl = dists.argmin(axis=1)
        if np.all(nl == labels): break
        labels = nl
        for ki in range(k):
            m = labels==ki
            if m.sum()>0: C[ki]=X[m].mean(axis=0)
    return labels, C

def kmeans_topic_word(labels: np.ndarray, bow: np.ndarray, k: int) -> np.ndarray:
    """
    FIX: build topic-word from summed BoW counts per cluster, NOT TF-IDF centroids.
    Centroids live in TF-IDF space and are NOT valid word probability distributions.
    """
    tw = np.zeros((k, bow.shape[1]), dtype=np.float64)
    for ki in range(k):
        m = labels==ki
        if m.sum()>0: tw[ki] = bow[m].sum(axis=0)
    rs = tw.sum(axis=1, keepdims=True)
    return tw / np.where(rs==0, 1.0, rs)

def silhouette_sample(X: np.ndarray, labels: np.ndarray, C: np.ndarray, n: int=100) -> float:
    idx = np.random.default_rng(0).choice(len(X), min(n,len(X)), replace=False)
    s = []
    for i in idx:
        a = float(np.linalg.norm(X[i]-C[labels[i]]))
        b = min(float(np.linalg.norm(X[i]-C[c])) for c in range(len(C)) if c!=labels[i])
        s.append((b-a)/max(a,b) if max(a,b)>0 else 0.0)
    return round(float(np.mean(s)), 4)

# ─── SENTIMENT ────────────────────────────────────────────────────────────────
POS = set("excellent outstanding great good amazing wonderful fantastic superb perfect love "
          "loved impressive exceptional responsive seamless intuitive premium solid efficient "
          "quick fast helpful professional patient knowledgeable resolved easy smooth elegant "
          "blazing snappy clean beautiful modern".split())
NEG = set("terrible poor bad awful horrible disappointing frustrating slow sluggish laggy "
          "confusing cluttered ugly broken damaged cheap flimsy rude unhelpful clueless "
          "dismissive ignored pending overpriced expensive steep late delay careless "
          "complicated janky choppy".split())

def lexicon_sentiment(text: str) -> float:
    ws = re.findall(r"[a-z]+", text.lower())
    p, n = sum(1 for w in ws if w in POS), sum(1 for w in ws if w in NEG)
    return (p-n)/(p+n) if (p+n)>0 else 0.0

# ─── TOPIC LABELS & RECORDS ───────────────────────────────────────────────────
TOPIC_LABELS = {
    0:"🚚 Delivery & Shipping", 1:"🔋 Battery & Power",
    2:"⭐ Build Quality",       3:"🎧 Customer Service",
    4:"💰 Price & Value",       5:"📱 UI & Design",
    6:"⚡ Performance",         7:"📦 Packaging",
}

def build_records(tw_matrix: np.ndarray, vocab: List[str],
                  doc_topics: np.ndarray, reviews: List[dict],
                  docs_tokens: List[List[str]], n: int) -> List[dict]:
    tw_list = top_words(tw_matrix, vocab, 12)
    recs = []
    for t in range(n):
        docs_in = [i for i,dt in enumerate(doc_topics) if dt==t]
        avg_s = float(np.mean([reviews[i]["sentiment"] for i in docs_in])) if docs_in else 0.0
        recs.append({
            "id": t,
            "label": TOPIC_LABELS.get(t, f"Topic {t}"),
            "top_words": tw_list[t],
            "doc_count": len(docs_in),
            "avg_sentiment": round(avg_s, 3),
            "importance_score": round(len(docs_in)*(1.0+avg_s), 2),
            # FIX: per-topic coherence via same UMass function
            "coherence": round(coherence_umass([tw_list[t]], docs_tokens), 4),
        })
    return recs

# ─── PRETTY PRINT ─────────────────────────────────────────────────────────────
def print_table(title, rows, cols):
    sep = "─" * (sum(w+3 for _,_,w in cols)+1)
    print(f"\n{'━'*len(sep)}\n  {title}\n{sep}")
    print("│ "+" │ ".join(h.ljust(w) for h,_,w in cols)+" │")
    print(sep)
    for r in rows:
        v = [str(r.get(k,"")).ljust(w)[:w] for _,k,w in cols]
        print("│ "+" │ ".join(v)+" │")
    print(sep)

# ─── PIPELINE ─────────────────────────────────────────────────────────────────
def run_pipeline(n_reviews=400, n_topics=8, run_models=None, seed=42):
    if run_models is None: run_models = ["NMF","LDA","K-Means"]
    results = {}

    print("\n📦  Generating synthetic reviews...")
    reviews = generate_dataset(n_reviews, seed)

    print("🔤  Preprocessing text...")
    docs_tokens = [preprocess(r["text"]) for r in reviews]
    vocab, w2id = build_vocab(docs_tokens)
    # FIX: ONE consistent docs_ids aligned with reviews — no mismatch with any model
    docs_ids = [[w2id[w] for w in doc if w in w2id] for doc in docs_tokens]
    bow      = docs_to_bow(docs_tokens, w2id)
    X        = tfidf_transform(bow)
    print(f"   {n_reviews} docs · {len(vocab)} vocab terms")

    benchmarks, all_topics = [], {}
    doc_topics_primary = None

    # ── NMF ───────────────────────────────────────────────────────────────
    if "NMF" in run_models:
        print("\n🔬  Running NMF...")
        try:
            t0 = time.perf_counter()
            W, H = nmf_fit(X, n_topics, seed=seed)
            t_nmf = time.perf_counter()-t0
            dt = W.argmax(axis=1)
            tw_list = top_words(H, vocab)
            coh = coherence_umass(tw_list, docs_tokens)
            recs = build_records(H, vocab, dt, reviews, docs_tokens, n_topics)
            all_topics["NMF"] = recs
            if doc_topics_primary is None: doc_topics_primary = dt
            benchmarks.append({"model":"NMF","runtime_s":round(t_nmf,4),"coherence":round(coh,4),
                                "topics_found":n_topics,"coverage":100.0,"silhouette":None,
                                "description":"NMF on L2-normalised TF-IDF"})
            print(f"   ✓ coherence={coh:.4f}  time={t_nmf:.3f}s")
        except Exception as e: print(f"   ✗ NMF failed: {e}")

    # ── LDA ───────────────────────────────────────────────────────────────
    if "LDA" in run_models:
        print("\n🔬  Running LDA (Gibbs sampler)...")
        try:
            t0 = time.perf_counter()
            theta, phi = lda_fit(docs_ids, len(vocab), n_topics, seed=seed)
            t_lda = time.perf_counter()-t0
            dt = theta.argmax(axis=1)
            tw_list = top_words(phi, vocab)
            coh = coherence_umass(tw_list, docs_tokens)
            recs = build_records(phi, vocab, dt, reviews, docs_tokens, n_topics)
            all_topics["LDA"] = recs
            if doc_topics_primary is None: doc_topics_primary = dt
            benchmarks.append({"model":"LDA","runtime_s":round(t_lda,4),"coherence":round(coh,4),
                                "topics_found":n_topics,"coverage":100.0,"silhouette":None,
                                "description":"LDA via Collapsed Gibbs Sampling"})
            print(f"   ✓ coherence={coh:.4f}  time={t_lda:.3f}s")
        except Exception as e: print(f"   ✗ LDA failed: {e}")

    # ── K-Means ───────────────────────────────────────────────────────────
    if "K-Means" in run_models:
        print("\n🔬  Running K-Means++...")
        try:
            t0 = time.perf_counter()
            labels, C = kmeans_fit(X, n_topics, seed=seed)
            t_km = time.perf_counter()-t0
            # FIX: topic-word from BoW sums, not TF-IDF centroids
            km_tw = kmeans_topic_word(labels, bow, n_topics)
            tw_list = top_words(km_tw, vocab)
            coh = coherence_umass(tw_list, docs_tokens)
            sil = silhouette_sample(X, labels, C)
            recs = build_records(km_tw, vocab, labels, reviews, docs_tokens, n_topics)
            all_topics["K-Means"] = recs
            if doc_topics_primary is None: doc_topics_primary = labels
            benchmarks.append({"model":"K-Means","runtime_s":round(t_km,4),"coherence":round(coh,4),
                                "topics_found":n_topics,"coverage":100.0,"silhouette":sil,
                                "description":"K-Means++ on L2-normalised TF-IDF"})
            print(f"   ✓ coherence={coh:.4f}  silhouette={sil:.4f}  time={t_km:.3f}s")
        except Exception as e: print(f"   ✗ K-Means failed: {e}")

    # ── Per-doc scores ────────────────────────────────────────────────────
    print("\n📊  Scoring reviews...")
    dt_nmf    = all_topics["NMF"]    and [r for r in reviews]  # sentinel
    dt_map    = {"NMF": None, "LDA": None, "K-Means": None}
    if "NMF"     in all_topics: dt_map["NMF"]     = all_topics["NMF"]
    if "LDA"     in all_topics: dt_map["LDA"]     = all_topics["LDA"]
    if "K-Means" in all_topics: dt_map["K-Means"] = all_topics["K-Means"]

    # Re-derive per-doc assignments (stored separately for each model)
    assign: Dict[str, np.ndarray] = {}
    if "NMF" in run_models and "NMF" in all_topics:
        assign["NMF"] = W.argmax(axis=1) if "W" in dir() else np.zeros(len(reviews),int)
    if "LDA" in run_models and "LDA" in all_topics:
        assign["LDA"] = theta.argmax(axis=1) if "theta" in dir() else np.zeros(len(reviews),int)
    if "K-Means" in run_models and "K-Means" in all_topics:
        assign["K-Means"] = labels if "labels" in dir() else np.zeros(len(reviews),int)

    primary_key = next((k for k in ["NMF","LDA","K-Means"] if k in assign), None)
    for i, r in enumerate(reviews):
        reviews[i]["computed_sentiment"] = round(lexicon_sentiment(r["text"]), 3)
        for k, arr in assign.items():
            reviews[i][k.lower().replace("-","_")+"_topic"] = int(arr[i])
        reviews[i]["topic"] = int(assign[primary_key][i]) if primary_key else 0

    # ── Monthly trend ─────────────────────────────────────────────────────
    monthly = defaultdict(list)
    for r in reviews: monthly[r["date"][:7]].append(r["sentiment"])
    monthly_trend = [{"month":m,"avg_sentiment":round(float(np.mean(v)),3),"count":len(v)}
                     for m,v in sorted(monthly.items())]

    # ── Summary ───────────────────────────────────────────────────────────
    primary = next((all_topics[k] for k in ["NMF","LDA","K-Means"] if k in all_topics), [])
    summary = {
        "total_reviews":         len(reviews),
        "avg_sentiment":         round(float(np.mean([r["sentiment"] for r in reviews])),3),
        "avg_rating":            round(float(np.mean([r["star_rating"] for r in reviews])),2),
        "most_discussed_topic":  max(primary,key=lambda t:t["doc_count"])["label"] if primary else "—",
        "best_sentiment_topic":  max(primary,key=lambda t:t["avg_sentiment"])["label"] if primary else "—",
        "worst_sentiment_topic": min(primary,key=lambda t:t["avg_sentiment"])["label"] if primary else "—",
        "fastest_model":         min(benchmarks,key=lambda b:b["runtime_s"])["model"] if benchmarks else "—",
        "best_coherence_model":  max(benchmarks,key=lambda b:b["coherence"])["model"] if benchmarks else "—",
    }

    # ── Pretty output ─────────────────────────────────────────────────────
    print_table("📊 MODEL BENCHMARK", benchmarks,
        [("Model","model",10),("Runtime(s)","runtime_s",10),
         ("Coherence","coherence",10),("Silhouette","silhouette",10),
         ("Description","description",38)])
    if primary:
        print_table(f"🔍 TOP THEMES", sorted(primary,key=lambda t:-t["importance_score"]),
            [("Theme","label",26),("Reviews","doc_count",8),
             ("Sentiment","avg_sentiment",10),("Importance","importance_score",10)])
        worst = min(primary,key=lambda t:t["avg_sentiment"])
        best  = max(primary,key=lambda t:t["importance_score"])
        print(f"\n  💡 INSIGHT: '{worst['label']}' has lowest sentiment ({worst['avg_sentiment']:+.3f}) — prioritise this.")
        print(f"  🎯 ACTION:  '{best['label']}' drives most engagement (importance={best['importance_score']:.1f}) — highlight in marketing.\n")

    results.update({"reviews":reviews,"benchmarks":benchmarks,"topics":all_topics,
                    "monthly_trend":monthly_trend,"summary":summary,
                    "vocab_size":len(vocab),"n_reviews":len(reviews),"n_topics":n_topics})
    return results

# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    np.random.seed(args.seed)
    run_models = ([args.model] if args.model
                  else ["NMF","K-Means"] if args.no_lda
                  else None)
    R = run_pipeline(args.reviews, args.topics, run_models, args.seed)

    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    with open(args.out,"w") as f: json.dump(R, f, indent=2)
    print(f"✅  Full results  → {args.out}")

    dash = os.path.join(os.path.dirname(args.out) or ".", "dashboard_data.json")
    dash_data = {
        "summary":      R["summary"],
        "benchmarks":   R["benchmarks"],
        "monthly_trend":R["monthly_trend"],
        "reviews": [{"id":r["id"],"text":r["text"],"sentiment":r["sentiment"],
                     "stars":r["star_rating"],"date":r["date"],
                     "topic":r.get("topic",0),"topic_true":r["topic_true"]}
                    for r in R["reviews"]],
    }
    for mk,dk in [("NMF","nmf_topics"),("LDA","lda_topics"),("K-Means","kmeans_topics")]:
        dash_data[dk] = R["topics"].get(mk, next(iter(R["topics"].values()),[]))
    with open(dash,"w") as f: json.dump(dash_data, f, indent=2)
    print(f"✅  Dashboard data → {dash}\n")
