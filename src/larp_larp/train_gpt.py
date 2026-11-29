import os
from larp_larp.data import load_text, split_data, get_sequence_batch
from larp_larp.tokenizer.BPE import BPETokenizer
from larp_larp.model import GPT
from larp_larp.optim import AdamW
from larp_larp.functional import softmax, cross_entropy

def estimate_loss(
        model : GPT,
        data : list[int],
        block_size : int,
        batch_size : int,
        n_batches : int
) -> float:

    loss = 0
    for batch in range(n_batches):
        xs, ys = get_sequence_batch(data, block_size, batch_size)
        for i in range(batch_size):
            logits = model(xs[i])
            probs = softmax(logits)
            loss = cross_entropy(probs, targets=ys[i]) + loss

    loss = loss * (1 / (n_batches * batch_size))
    return loss.data[0]

    
def train_gpt(
        path : str,
        steps : int,
        block_size : int,
        batch_size : int,
        n_embd : int, 
        n_head : int,
        n_layer : int,
        lr : float,
        vocab_size : int = 256,                              # CHANGED 512 -> 256 (faster steps)
        tok_path : str = "checkpoints/bpe_tok.json"
):

    text = load_text(path)
    if os.path.exists(tok_path):
        tokenizer = BPETokenizer.load(tok_path)
    else:
        tokenizer = BPETokenizer(text, vocab_size)
        tokenizer.save(tok_path)
    ids = tokenizer.encode(text)
    print(f'{len(text)} chars -> {len(ids)} tokens')
    train, val = split_data(ids)
    model = GPT(tokenizer.vocab_size, block_size, n_embd, n_head, n_layer)
    opt = AdamW(model.parameters(), lr=lr, beta_1=0.9, beta_2=0.99, eps=1e-8, weight_decay=0.01)   # CHANGED

    losses = []
    for step in range(steps):

        xs, ys = get_sequence_batch(train, block_size, batch_size)
        loss = 0
        for i in range(batch_size):
            logits = model(xs[i])
            probs = softmax(logits)
            loss = cross_entropy(probs, targets=ys[i]) + loss

        loss = loss * (1 / batch_size)
        losses.append(loss.data[0])
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (step + 1) % 100 == 0:
            print(f'average training loss (last 100 runs) after step {step + 1} is {sum(losses[-100: ]) / min(len(losses[-100:]), 100)}')
            print('--------------------------------------------------------------------------------------------------------------------')
            print('\n')
            if (step + 1) % 1000 == 0:
                val_loss = estimate_loss(model, val, block_size, batch_size, n_batches=5)
                print(f'average validation loss after step {step + 1} is {val_loss}')


    return model, tokenizer



if __name__ == "__main__":
    model, tokenizer = train_gpt("data/input.txt", steps=4000, block_size=32, batch_size=16, n_embd=32, n_head=4, n_layer=2, lr=1e-3)   # CHANGED steps
    model.save("checkpoints/gpt_bpe.json")