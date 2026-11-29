import json

def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    pairs = {}
    for c1, c2 in zip(ids, ids[1:]):
        pairs[(c1, c2)] = pairs.get((c1, c2), 0) + 1
    return pairs
    
def merge(ids : list[int], pair : tuple[int, int], new_id : int) -> list[int]:
    merged = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == (pair):
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged

class BPETokenizer:

    def __init__(self, text : str, vocab_size : int):
        self.base_vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.base_vocab)}
        self.vocab = {i: ch for i, ch in enumerate(self.base_vocab)}

        ids = [self.stoi[ch] for ch in text]
        self.merges = {}
        for _ in range(vocab_size - len(self.base_vocab)):
            pairs = get_pair_counts(ids)
            top = max(pairs, key=pairs.get)
            new_id = len(self.vocab)
            ids = merge(ids, top, new_id)
            self.merges[top] = new_id
            self.vocab[new_id] = self.vocab[top[0]] + self.vocab[top[1]]

        self.vocab_size = len(self.vocab)

        
    def encode(self, text : str) -> list[int]:
        encoded = [self.stoi[ch] for ch in text]
        for merge_pair, new_id in self.merges.items():
            encoded = merge(encoded, merge_pair, new_id)
        return encoded


    def decode(self, ids : list[int]) -> str:
        return ''.join([self.vocab[ix] for ix in ids])


    def save(self, path : str) -> None:
        d = {
            "vocab_size" : self.vocab_size,
            "base_vocab" : self.base_vocab,
            "merges" : [[a, b, new_id] for (a, b), new_id in self.merges.items()]
        }

        with open(path, "w") as f:
            json.dump(d, f)


    @classmethod
    def load(cls, path : str) -> "BPETokenizer":
        with open(path, "r") as f:
            d = json.load(f)

        tok = BPETokenizer("", 0)    # avoids heavy re-training
        tok.vocab_size = d["vocab_size"]
        tok.base_vocab = d["base_vocab"]
        tok.stoi = {ch: i for i, ch in enumerate(tok.base_vocab)}
        tok.vocab = {i: ch for i, ch in enumerate(tok.base_vocab)}
        tok.merges = {}
        for a, b, new_id in d["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok