
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from collections import Counter
import re
import numpy as np
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = load_dataset("sh0416/ag_news")
train_data = dataset["train"].shuffle(seed=42).select(range(8000))
test_data = dataset["test"].select(range(2000))

def get_text(ex):
    return f"{ex.get('title', '')} {ex.get('description', '')}"

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

counter = Counter(
    tok for ex in train_data for tok in tokenize(get_text(ex)))

vocab = {"<pad>": 0, "<unk>": 1}

for word, freq in counter.items():
    if freq >= 2:
        vocab[word] = len(vocab)

def encode(text, max_len=64):
    tokens = [vocab.get(t, 1) for t in tokenize(text)[:max_len]]
    return tokens + [0] * (max_len - len(tokens))

def collate_fn(batch):
    x = torch.tensor(
        [encode(get_text(b)) for b in batch],
        dtype=torch.long)

    y = torch.tensor(
        [int(b["label"]) - 1 for b in batch],
        dtype=torch.long)

    return x.to(device), y.to(device)

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True,
    collate_fn=collate_fn)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    collate_fn=collate_fn)

class MeanPoolBaseline(nn.Module):

    def __init__(self, vocab_size, embed_dim=64, num_classes=4):
        super().__init__()

        self.emb = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0)

        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()

        pooled = (
            (self.emb(x) * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1))

        return self.fc(pooled)

class MultiKernelCNN(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        num_filters=64,
        kernels=(2, 3, 4),
        num_classes=4,
        gated=False):
        super().__init__()

        self.gated = gated
        self.emb = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0)

        out_ch = num_filters * 2 if gated else num_filters

        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, out_ch, k)
            for k in kernels])
        self.fc = nn.Linear(
            num_filters * len(kernels),
            num_classes)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):

        x = self.emb(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = conv(x)
            if self.gated:
                # Extension: Gated Linear Unit (GLU)
                a, b = h.chunk(2, dim=1)
                h = a * torch.sigmoid(b)
            else:
                h = F.relu(h)
            feats.append(
                F.max_pool1d(h, h.size(2)).squeeze(2))

        return self.fc(
            self.drop(torch.cat(feats, dim=1)))

def train_eval(model, epochs=5):

    model = model.to(device)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=1e-3)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

acc_base = train_eval(
    MeanPoolBaseline(len(vocab)))
acc_cnn = train_eval(
    MultiKernelCNN(len(vocab), gated=False))

acc_gated = train_eval(
    MultiKernelCNN(len(vocab), gated=True))

print(f"Mean-Pool Baseline Acc: {acc_base:.4f}")
print(f"Multi-Kernel CNN Acc:   {acc_cnn:.4f}")
print(f"Gated CNN (Ablation):   {acc_gated:.4f}")


class BasicRNN:
    def __init__(self, in_dim, hid_dim, out_dim, seed=42):
        rng = np.random.default_rng(seed)
        self.Wxh = rng.normal(0, 0.1, (hid_dim, in_dim))
        self.Whh = rng.normal(0, 0.1, (hid_dim, hid_dim))
        self.Why = rng.normal(0, 0.1, (out_dim, hid_dim))
        self.bh = np.zeros((hid_dim, 1))
        self.by = np.zeros((out_dim, 1))
    def forward(self, inputs):
        h = np.zeros((self.Whh.shape[0], 1))
        hs = {-1: h}
        for t, x in enumerate(inputs):
            h = np.tanh(
                self.Wxh @ x
                + self.Whh @ h
                + self.bh)
            hs[t] = h
        logits = self.Why @ h + self.by
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)
        return probs, hs
    def bptt(self, inputs, target, probs, hs):
        T = len(inputs)
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)
        dy = probs.copy()
        dy[target] -= 1
        dWhy += dy @ hs[T - 1].T
        dby += dy
        dh_next = self.Why.T @ dy

        for t in reversed(range(T)):
            dtanh = (1 - hs[t] ** 2) * dh_next
            dbh += dtanh
            dWxh += dtanh @ inputs[t].T
            dWhh += dtanh @ hs[t - 1].T
            dh_next = self.Whh.T @ dtanh
        grads = [dWxh,dWhh,dWhy,dbh,dby]

        for g in grads:
            np.clip(g, -5, 5, out=g)
        return grads

rnn = BasicRNN(
    in_dim=4,
    hid_dim=5,
    out_dim=3)

sample_x = [
    np.random.randn(4, 1)
    for _ in range(3)]
target = 1
probs, hs = rnn.forward(sample_x)

dWxh, dWhh, dWhy, dbh, dby = rnn.bptt(sample_x,target,probs,hs)

def check_grad(param, grad, name, eps=1e-5):
    it = np.nditer(
        param,flags=["multi_index"],op_flags=["readwrite"])

    max_err = 0.0

    while not it.finished:
        idx = it.multi_index
        orig = param[idx]
        param[idx] = orig + eps
        p_plus, _ = rnn.forward(sample_x)
        loss_plus = -np.log(p_plus[target, 0])
        param[idx] = orig - eps
        p_minus, _ = rnn.forward(sample_x)
        loss_minus = -np.log(p_minus[target, 0])
        param[idx] = orig
        num_grad = (
            loss_plus - loss_minus)/(2 * eps)
        err = abs(num_grad - grad[idx])
        max_err = max(max_err, err)
        it.iternext()
    print(f"{name} max gradient error: {max_err:.2e}")

check_grad(rnn.Wxh, dWxh, "Wxh")
check_grad(rnn.Whh, dWhh, "Whh")
check_grad(rnn.Why, dWhy, "Why")

np.random.seed(0)
N, T, n_mfcc, n_classes = 200, 20, 13, 10
y_data = np.random.randint(0,n_classes,size=N)

X_data = np.array([
    np.random.randn(T, n_mfcc) + (y * 0.5) for y in y_data])

rnn_mfcc = BasicRNN(in_dim=n_mfcc,hid_dim=32,out_dim=n_classes)
lr = 0.01
for epoch in range(15):
    correct = 0
    for i in range(N):
        seq = [
            X_data[i, t].reshape(-1, 1)
            for t in range(T)]
        probs, hs = rnn_mfcc.forward(seq)
        if np.argmax(probs) == y_data[i]:
            correct += 1
        grads = rnn_mfcc.bptt(seq,y_data[i],probs,hs)

        for p, g in zip(
            [
                rnn_mfcc.Wxh,rnn_mfcc.Whh,
                rnn_mfcc.Why,rnn_mfcc.bh,
                rnn_mfcc.by],grads):

            p -= lr * g

    if (epoch + 1) % 5 == 0:

        print(f"Epoch {epoch+1} | Train Acc: {correct / N:.2f}")


seq = [
    X_data[0, t].reshape(-1, 1)
    for t in range(T)]

_, hs = rnn_mfcc.forward(seq)

H_matrix = np.hstack([
    hs[t] for t in range(T)])

plt.figure(figsize=(8, 4))
plt.imshow(H_matrix,aspect="auto",cmap="RdBu",vmin=-1,vmax=1)
plt.colorbar(label="Activation (tanh)")
plt.xlabel("Time Step (MFCC Frame)")
plt.ylabel("Hidden Unit")
plt.title(f"Hidden-State Evolution (Digit {y_data[0]})")
plt.show()