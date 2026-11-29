from larp_larp.data import load_text, split_data, get_sequence_batch
from larp_larp.tokenizer.char import CharTokenizer
from larp_larp.model import GPT
from larp_larp.optim import SGD
from larp_larp.functional import softmax, cross_entropy

def train_gpt(
        path : str,
        steps : int,
        block_size : int,
        batch_size : int,
        n_embd : int, 
        n_head : int,
        n_layer : int,
        lr : float
):

    text = load_text(path)
    tokenizer = CharTokenizer(text)
    ids = tokenizer.encode(text)
    train, val = split_data(ids)
    model = GPT(tokenizer.vocab_size, block_size, n_embd, n_head, n_layer)
    opt = SGD(model.parameters(), lr=lr)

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
            print('\n')

    return model, tokenizer


if __name__ == "__main__":
    model, tokenizer = train_gpt("data/input.txt", steps=7000, block_size=32, batch_size=16, n_embd=32, n_head=4, n_layer=2, lr=0.5)
    model.save("checkpoints/gpt.json")
    tokenizer.save("checkpoints/char_tok-gpt.json")
    


